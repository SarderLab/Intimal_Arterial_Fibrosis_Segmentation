import os
import csv
import logging
import pandas as pd
import numpy as np
import cv2
import skimage.morphology as skm
from itseg.config import ARTERIES_FEATURE_FILE, PREDICTIONS_FOLDER_NAME, RESULT_XLSX_FILENAME, INTIMA_XLSX_COLNAMES, PREDICTION_CONFIDENCE_FILENAME
from sklearn.metrics import DistanceMetric
from resources.Dataset import IntimaDataset
from girder_client import GirderClient

logger = logging.getLogger(__name__)


# Function to evaluate the predictions and generate the results csv
def evaluateCSV(gc: GirderClient, item_id: str,csv_path: str, svs_file_path:str , dataset_path: str) -> None:
    """This function is used to generate the results of the Intimal Segmentation with the calculated results based on arteries_Features.xlsx

    Args:
        gc (GirderClient): A girder client object to interact with the Girder API
        item_id (str): The itemId of the svs image we are working with
        csv_path (str): The csv file which contains details about the Original Image Dimensions(BBox values)
        svs_file_path (str): The local path to a copy of the svs image 
        dataset_path (str): The primary local filepath from where we can access several related files required for the computations

    Raises:
        e: Propogate the exception
    """
    idx = 0
    logs = []
    pred_path = os.path.join(dataset_path, PREDICTIONS_FOLDER_NAME)
    item_name = os.path.basename(svs_file_path)
    base_name = os.path.splitext(item_name)[0]
    arteries_feature_file_path = os.path.join(dataset_path, ARTERIES_FEATURE_FILE)
    confidence_scores = load_confidence_scores(pred_path)
    logger.info(f"Starting results evaluation for '{item_name}' using bounding-box CSV '{csv_path}'")
    try:
        with open(csv_path, 'r') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)
            data = list(reader)
            logger.info(f"Loaded {len(data)} bounding-box rows for '{item_name}'")
            for row in data:
                if if_prediction_exists(pred_path, base_name, int(row[1])):
                    pred, cropped_item_name = load_prediction(pred_path, base_name, int(row[1]))
                    try:
                        (x1, y1, x2, y2), compartment_id, match_distance = get_featurefile_info(row, arteries_feature_file_path)
                    except ValueError as e:
                        # No compartment match cleared the distance/uniqueness gates in
                        # get_closest_compartment_id — treat this single row's feature-file
                        # cross-reference as unavailable rather than aborting the whole slide.
                        logger.warning(f"No reliable compartment match for item '{row[0]}': {e}")
                        x1 = y1 = x2 = y2 = "N/A"
                        compartment_id = None
                        match_distance = None
                    intimal_area, luminal_area, is_mask_complete, mask_status = get_intimal_area(pred, row, arteries_feature_file_path, compartment_id, child_radius_threshold = 20, parent_area_threshold = 3000)
                    mean_thickness = calc_thickness(pred) if intimal_area else 0
                    row.append(mean_thickness)
                    luminal_radius = get_luminal_radius(luminal_area)
                    stenosis_ratio = get_stenosis_area(intimal_area, luminal_area)
                    row.append(stenosis_ratio)
                    confidence = confidence_scores.get(cropped_item_name, "N/A")
                    major_axis_length, minor_axis_length = get_axis_lengths_from_feature_file(arteries_feature_file_path, compartment_id)
                    logs.append([idx, item_name, cropped_item_name, int(row[1]), x1, y1, x2, y2, x1, y1, x2, y2, x1, y1, x2, y2, compartment_id, luminal_area if luminal_area is not None else "N/A", luminal_radius, intimal_area if intimal_area else "N/A", mean_thickness, (luminal_radius + mean_thickness), is_mask_complete, stenosis_ratio, confidence, mask_status, round(match_distance, 4) if match_distance is not None else "N/A", major_axis_length, minor_axis_length])
                    idx += 1

        log_df = pd.DataFrame(logs, columns=INTIMA_XLSX_COLNAMES)
        save_path = os.path.join(dataset_path, RESULT_XLSX_FILENAME)
        log_df.to_excel(save_path, index=False)
        logger.info(f"Wrote {len(logs)} result rows to '{save_path}' for '{item_name}'")
        gc.uploadFileToItem(itemId=item_id, filepath=save_path)
        logger.info(f"Uploaded results spreadsheet '{RESULT_XLSX_FILENAME}' to item {item_id}")
    except Exception as e:
        logger.error(f"Failed to evaluate results for '{item_name}' (item {item_id}): {e}", exc_info=True)
        raise e
        
# Function to load per-image model confidence scores written during inference
# (mean predicted probability inside the segmented region, computed before the
# probability map was discarded by binarization).
def load_confidence_scores(pred_path):
    confidence_path = os.path.join(pred_path, PREDICTION_CONFIDENCE_FILENAME)
    if not os.path.exists(confidence_path):
        return {}
    with open(confidence_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        return {name: float(confidence) for name, confidence in reader}

# Function to get the stenosis area
def get_stenosis_area(intimal_area, luminal_area):
    if intimal_area is not None and luminal_area is not None and (intimal_area + luminal_area) > 0:
        return round((intimal_area / (intimal_area + luminal_area)) * 100, 4)
    else:
        return "N/A"

# Function to get the luminal radius
def get_luminal_radius(area):
    return round(np.sqrt(area / np.pi), 4) if area is not None else 0

# Function to get the luminal area from the feature file. Raises ValueError (rather than
# letting a bare pandas IndexError propagate) when compartment_id has no matching row in
# the Morphological Features sheet, so callers can distinguish "no lumen data available"
# from a real crash and avoid fabricating a stenosis reading off missing data.
#
# Note: the "Bounding Boxes" sheet only carries x1/y1/x2/y2/compartment_ids (confirmed
# against real feature files) — it has no independent luminal-area value of its own, so
# there is nothing in this file to cross-check "Luminal Space Area" against. Morphological
# Features is the sole source of truth for luminal area here.
def get_luminal_area_from_feature_file(row, feature_file_path, compartment_id):
    if compartment_id is not None and feature_file_path is not None:
        item = row[0]
        if os.path.exists(feature_file_path):
            df_mf = pd.read_excel(feature_file_path, sheet_name="Morphological Features")
            match = df_mf[df_mf['compartment_ids'] == compartment_id]['Luminal Space Area']
            if match.empty:
                raise ValueError(
                    f"No 'Luminal Space Area' entry found for compartment_id={compartment_id} "
                    f"(item '{item}') in '{feature_file_path}'. The nearest-bbox compartment match "
                    "may be wrong (truncated/tangential crop), or the feature file is stale."
                )
            return match.values[0]
        else:
            logger.warning(f"Arteries feature file '{feature_file_path}' not found; cannot compute luminal area for item '{item}'")
            return 0
    else:
        return 0

# Function to pass through "Major Axis Length"/"Minor Axis Length" from the granular
# feature file's "Morphological Features" sheet onto the summary sheet, keyed by the same
# compartment_id already resolved (and gated) for the luminal/intimal area lookup above.
# Returns ("N/A", "N/A") whenever compartment_id is unresolved/rejected, the feature file is
# missing, or the matched compartment has no recorded axis-length values, so a missing
# value here is always distinguishable from a real 0-length reading.
def get_axis_lengths_from_feature_file(feature_file_path, compartment_id):
    if compartment_id is None or feature_file_path is None or not os.path.exists(feature_file_path):
        return "N/A", "N/A"
    df_mf = pd.read_excel(feature_file_path, sheet_name="Morphological Features")
    match = df_mf[df_mf['compartment_ids'] == compartment_id]
    if match.empty:
        return "N/A", "N/A"
    match_row = match.iloc[0]
    major_axis_length = match_row['Major Axis Length'] if 'Major Axis Length' in df_mf.columns else "N/A"
    minor_axis_length = match_row['Minor Axis Length'] if 'Minor Axis Length' in df_mf.columns else "N/A"
    return major_axis_length, minor_axis_length

# Function to get the feature file info
def get_featurefile_info(row, feature_filepath, distance_type='euclidean'):
    item, xmin, ymin, xmax, ymax = str(row[0]), int(row[2]), int(row[3]), int(row[4]), int(row[5])
    if not os.path.exists(feature_filepath):
        raise FileNotFoundError(
            f"Arteries feature file not found at '{feature_filepath}' while processing item '{item}'. "
            "This file is required to map cropped bounding boxes back to compartment IDs."
        )
    df_bb = pd.read_excel(feature_filepath, sheet_name="Bounding Boxes")
    distance_fn = DistanceMetric.get_metric(distance_type)
    result = get_closest_compartment_id(distance_fn, df_bb, xmin, ymin, xmax, ymax)
    if result is None:
        raise ValueError(
            f"Unable to determine the closest compartment for item '{item}' "
            f"(bbox=[{xmin}, {ymin}, {xmax}, {ymax}]); see preceding error for details."
        )
    (x1, y1, x2, y2), compartment_id, match_distance = result
    return (x1, y1, x2, y2), compartment_id, match_distance

# Function to get the closest compartment id. Also returns the raw match distance so
# callers/consumers can gauge how confident the nearest-bbox match actually is —
# a large distance means the crop's bbox didn't closely match anything in the feature
# file, so the matched compartment (and any luminal area borrowed from it) may be wrong.
#
# Matches are made on bbox CENTER, not on the raw [xmin,ymin,xmax,ymax] corners. The crop's
# bbox (from box_coordinates.csv) is expanded by a symmetric artery_cropping_margin on all
# four sides (itseg/bin/artery_cropping.py) before being written out, while the feature
# file's bbox is not margin-expanded. Comparing raw corners directly biases the distance up
# by ~margin on every axis (e.g. the XML default of 30px alone produces a baseline distance
# of ~sqrt(30^2*4)=60, already exceeding a naive 50px gate for an otherwise-perfect match).
# The bbox center is invariant to a symmetric margin, so matching on it removes that bias
# without needing to know the margin value here at all.
#
# Two sanity gates guard against silently borrowing a *different* artery's data when
# several bounding boxes are clustered close together (the common case in the middle of
# a densely-annotated slide, as opposed to more isolated arteries near the edges):
#   - MAX_MATCH_DISTANCE: reject a match that isn't actually close to any feature-file bbox.
#   - MIN_MATCH_MARGIN_RATIO: reject a match that isn't meaningfully closer than the
#     second-best candidate, since a near-tie means the match is ambiguous rather than wrong
#     outright, and guessing either way risks pulling the wrong artery's area.
def get_closest_compartment_id(distance_fn, df, xmin, ymin, xmax, ymax,
                                max_match_distance=50, min_match_margin_ratio=1.2):
    distances = []
    try:
        crop_center = [(xmin + xmax) / 2, (ymin + ymax) / 2]
        for index, row in df.iterrows():
            x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
            candidate_center = [(x1 + x2) / 2, (y1 + y2) / 2]
            dist = distance_fn.pairwise([crop_center], [candidate_center])[0][0]
            distances.append(dist)
        distances = np.array(distances)
        min_idx = np.argmin(distances)
        min_distance = float(distances[min_idx])

        if min_distance > max_match_distance:
            logger.warning(
                f"Rejecting nearest-bbox compartment match for bbox=[{xmin}, {ymin}, {xmax}, {ymax}]: "
                f"closest distance {min_distance:.4f} exceeds max_match_distance={max_match_distance}."
            )
            return None

        if len(distances) > 1:
            second_min_distance = float(np.partition(distances, 1)[1])
            if second_min_distance < min_distance * min_match_margin_ratio:
                logger.warning(
                    f"Rejecting ambiguous nearest-bbox compartment match for bbox=[{xmin}, {ymin}, {xmax}, {ymax}]: "
                    f"closest distance {min_distance:.4f} is not distinct enough from the next-closest "
                    f"{second_min_distance:.4f} (min_match_margin_ratio={min_match_margin_ratio})."
                )
                return None

        x1, y1, x2, y2 = df.iloc[min_idx]['x1'], df.iloc[min_idx]['y1'], df.iloc[min_idx]['x2'], df.iloc[min_idx]['y2']
        compartment_id = df.iloc[min_idx]['compartment_ids']
        return (x1, y1, x2, y2), compartment_id, min_distance
    except Exception as e:
        logger.error(f"Failed to find closest compartment for bbox=[{xmin}, {ymin}, {xmax}, {ymax}]: {e}", exc_info=True)
        return None

# Function to check if the prediction exists
def if_prediction_exists(pred_path, basename, point_index):
    if os.path.exists(os.path.join(pred_path, basename + f"_point{point_index}_cropped.webp")) or any([basename in item for item in os.listdir(pred_path)]):
        return True
    return False        

# Function to load the prediction
def load_prediction(pred_path, basename, point_index):
    item_png_name = basename + f"_point{point_index}_cropped.webp"
    pred_path = os.path.join(pred_path, item_png_name)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.resize(pred, (IntimaDataset.WIDTH, IntimaDataset.HEIGHT), interpolation = cv2.INTER_AREA)
    pred = pred / 255
    pred = pred.astype(np.uint8)
    return pred, item_png_name

# Function to get the intimal area. Always returns a 4-tuple
# (intimal_area, luminal_area, is_mask_complete, mask_status) — callers must be able to
# rely on that shape unconditionally, since a bare `except: pass` here used to let this
# fall through to an implicit `None`, which crashed the caller's unpacking with
# `TypeError: cannot unpack non-iterable NoneType`.
#
# mask_status distinguishes *why* is_mask_complete is False, since that single boolean
# conflates three different situations that downstream stenosis-grading consumers should
# not treat identically:
#   - "complete": the model's own mask had a clean interior hole (a real, model-derived
#     luminal area) — normal/high-trust case.
#   - "no_lumen_in_mask": the mask had no qualifying interior hole, so luminal_area was
#     borrowed from the pre-existing feature file via nearest-bbox compartment matching.
#     This can mean a genuinely obliterated lumen, a segmentation miss, or a
#     truncated/tangential crop — the code cannot tell these apart, so treat the
#     resulting stenosis reading as lower-confidence.
#   - "no_lumen_data_available": same as above, but even the feature-file fallback
#     lookup failed (e.g. the matched compartment has no recorded luminal area) —
#     luminal_area is None and get_stenosis_area() will correctly report "N/A" rather
#     than fabricating a near-100% reading off missing data.
#   - "no_compartment_match": the nearest-bbox compartment match itself was rejected by
#     get_closest_compartment_id's distance/uniqueness gates (compartment_id is None) —
#     there was no candidate to even attempt a feature-file lookup with. luminal_area is
#     None. Distinct from "no_lumen_data_available" (lookup attempted and failed) so
#     downstream CV-grading filters that key off mask_status can catch this failure mode
#     too, rather than it silently reading as a successful lookup.
#   - "empty_mask": the model predicted nothing at all for this crop.
def get_intimal_area(pred, row, feature_path, compartment_id, child_radius_threshold = 20, parent_area_threshold = 3000) -> tuple:
    contour_img = pred.copy()
    is_mask_complete = True
    try:
        contours, hierarchy = cv2.findContours(contour_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            hierarchy = hierarchy[0]
            areas = np.array([cv2.contourArea(cntr) for cntr in contours])
            threshold_area = np.pi * (child_radius_threshold ** 2)

            largest_area = np.max(areas)
            largest_idx = np.argmax(areas)
            inner_areas = np.array([area for area, hier in zip(areas, hierarchy) if hier[-1] == largest_idx and area > threshold_area])
            if len(inner_areas) > 0:
                luminal_area = np.max(inner_areas)
                intimal_area = largest_area - luminal_area
                return intimal_area, luminal_area, is_mask_complete, "complete"
            else:
                intimal_area = sum([area for area, hier in zip(areas, hierarchy) if hier[-1] == -1 and area > parent_area_threshold])
                is_mask_complete = False
                if compartment_id is None:
                    # The nearest-bbox compartment match was rejected by the distance/uniqueness
                    # gates in get_closest_compartment_id — there is no feature-file lookup to even
                    # attempt, so this must NOT be conflated with "no_lumen_in_mask" (which implies
                    # a lookup succeeded). Otherwise a rejected-match row silently reads as
                    # luminal_area=0 / mask_status="no_lumen_in_mask", i.e. a fabricated "healthy
                    # artery" reading instead of "no reliable area data".
                    luminal_area = None
                    mask_status = "no_compartment_match"
                else:
                    try:
                        luminal_area = get_luminal_area_from_feature_file(row, feature_path, compartment_id)
                        mask_status = "no_lumen_in_mask"
                    except ValueError as e:
                        logger.warning(f"Falling back to 'N/A' luminal area for item '{row[0]}': {e}")
                        luminal_area = None
                        mask_status = "no_lumen_data_available"
                return intimal_area, luminal_area, is_mask_complete, mask_status
        else:
            is_mask_complete = False
            if compartment_id is None:
                luminal_area = None
                mask_status = "no_compartment_match"
            else:
                try:
                    luminal_area = get_luminal_area_from_feature_file(row, feature_path, compartment_id)
                    mask_status = "empty_mask"
                except ValueError as e:
                    logger.warning(f"Falling back to 'N/A' luminal area for item '{row[0]}': {e}")
                    luminal_area = None
                    mask_status = "empty_mask"
            return None, luminal_area, is_mask_complete, mask_status
    except Exception as e:
        logger.error(f"Failed to compute intimal area for item '{row[0]}': {e}", exc_info=True)
        return None, None, False, "error"

# Function to calculate the thickness
def calc_thickness(img):
    distance = img.copy()
    distance = cv2.distanceTransform(img, distanceType=cv2.DIST_L2, maskSize=5).astype(np.float32)
    
    binary = img.copy()
    binary = img.astype(np.float32) / 255
    skeleton = skm.skeletonize(img).astype(np.float32)
    
    non_zero_pix = np.where(skeleton != 0)
    
    thickness_vals = cv2.multiply(distance, skeleton)
    thickness_vals = thickness_vals[skeleton != 0]
    
    return round(2 * np.mean(thickness_vals), 4) if len(thickness_vals) > 0 else 0
