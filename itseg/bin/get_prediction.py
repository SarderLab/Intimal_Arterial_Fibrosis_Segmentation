import os
import time
import csv
import logging
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings("ignore")

from bin.utils import load_checkpoint_from_uid, get_pred, create_dir
from resources.Models import UNETWithAttention
from resources.Dataset import IntimaDataset
from itseg.utils import uploadIntemaAnnotations, uploadImages
from itseg.config import PREDICTION_CONFIDENCE_FILENAME

logger = logging.getLogger(__name__)


# Function to get the device
def get_device(require_gpu: bool = False):
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using GPU for inference: {torch.cuda.get_device_name(device)}")
    else:
        if require_gpu:
            raise RuntimeError(
                "GPU required for inference (require_gpu=True) but torch.cuda.is_available() "
                "returned False. Check that the container was started with GPU access "
                "(nvidia runtime/--gpus) and that the installed torch build has CUDA support."
            )
        device = torch.device('cpu')
        logger.warning("CUDA not available; falling back to CPU for inference (results may run slower and differ slightly from GPU runs)")
    return device

# Function to get the model and optimizer
def get_model(device, learning_rate, file_path):
    model = UNETWithAttention(1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    if torch.cuda.is_available():
        model, optimizer, metrics = load_checkpoint_from_uid(model, optimizer, file_path=file_path)
    else:
        model, optimizer, metrics = load_checkpoint_from_uid(model, optimizer, file_path=file_path, map_location=torch.device('cpu'))

    return model, optimizer

# Function to evaluate a certain dataset of images and masks
def evaluate(gc,item_id, dataset_path, model_file_path, box_coords_dict, save_flag=True, method='basic', require_gpu=False):
    time_taken = []
    eval_count = 0
    confidence_scores = {}
    device = get_device(require_gpu=require_gpu)
    model, optim = get_model(device, learning_rate=1e-4, file_path=model_file_path)
    model.eval()

    dataset = IntimaDataset(os.path.join(dataset_path, 'images'))
    logger.info(f"Evaluation dataset '{dataset.uid}' loaded with {len(dataset)} image(s) from '{dataset_path}'")
    with torch.no_grad():

        for idx, (image, name) in enumerate(dataset):
            image = image.to(device).float().unsqueeze(0)

            st = time.time()
            logit = F.sigmoid(model(image))
            time_taken.append(time.time() - st)
            pred = get_pred(logit, method)

            # Real model confidence: mean predicted probability inside the
            # segmented region, computed from the pre-threshold sigmoid output
            # before it is discarded by binarization.
            mask = pred.bool()
            if mask.any():
                confidence_scores[name] = round(logit[mask].mean().item(), 4)
            else:
                confidence_scores[name] = 0.0

            if save_flag:
                save_path = save_prediction(pred, name, os.path.join(dataset_path, 'predictions'), box_coords_dict)
                eval_count += 1

    logger.info(f"Evaluated {eval_count} image(s) in {np.sum(time_taken):0.4f}s (avg {np.mean(time_taken):0.4f}s/image)")
    logger.info(f"Predictions saved to '{save_path}'")

    # uploadIntemaAnnotations(gc,item_id, dataset_path, box_coords_dict)

    if save_flag:
        upload_folder = 'predictions'
        if confidence_scores:
            save_confidence_scores(confidence_scores, os.path.join(dataset_path, 'predictions'))
        overlay_files = generate_overlays(dataset_path)
        logger.info(f"Generated {len(overlay_files) if overlay_files else 0} overlay(s): {overlay_files}")
        if overlay_files:
            upload_folder = 'overlays'
        uploadIntemaAnnotations(
            client=gc,
            item_id=item_id,
            dataset_path=dataset_path,
            box_coords_dict=box_coords_dict,
            upload_folder=upload_folder
        )
        


def generate_overlays(dataset_path):
    overlays_dir = os.path.join(dataset_path, 'overlays')
    create_dir(overlays_dir)

    # Remove stale overlays from prior runs to keep uploads in strict sync.
    for item in os.listdir(overlays_dir):
        if item.endswith('.webp'):
            os.remove(os.path.join(overlays_dir, item))

    image_list = [f for f in os.listdir(os.path.join(dataset_path, 'images')) if f.endswith('.webp')]
    prediction_list = [f for f in os.listdir(os.path.join(dataset_path, 'predictions')) if f.endswith('.webp')]
    common_files = sorted(set(image_list) & set(prediction_list))
    if not common_files:
        logger.warning("No matching image/prediction pairs found; skipping overlay generation")
        return
    try:
        created_overlays = []
        for file in common_files:
            image = cv2.imread(os.path.join(dataset_path, 'images', file), cv2.IMREAD_COLOR)
            pred = cv2.imread(os.path.join(dataset_path, 'predictions', file), cv2.IMREAD_GRAYSCALE)

            if image is None or pred is None:
                logger.warning(f"Skipping overlay for '{file}': failed to load image or prediction from disk.")
                continue

            # Keep overlays aligned to the same original crop dimensions.
            if pred.shape[:2] != image.shape[:2]:
                pred = cv2.resize(pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            overlay = create_overlay(image, pred)
            is_saved = cv2.imwrite(os.path.join(dataset_path, 'overlays', file), overlay)
            if is_saved:
                created_overlays.append(file)
            else:
                logger.warning(f"Failed to save overlay for '{file}'")
        logger.info(f"Generated {len(created_overlays)}/{len(common_files)} overlay(s): {created_overlays}")
        return created_overlays

    except Exception as e:
        logger.error(f"Error generating overlays: {e}", exc_info=True)
    
def create_overlay(image, mask, alpha=0.5):
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    overlay = image.copy()
    mask_pixels = mask > 0
    if np.any(mask_pixels):
        color_layer = np.full_like(image, (90,200,60))  # Green mask overlay (more visible against pink)
        blended = cv2.addWeighted(image, 1 - alpha, color_layer, alpha, 0)
        overlay[mask_pixels] = blended[mask_pixels]
    return overlay

# Function to save the prediction as image
def save_prediction(logit, name, save_path,box_coords_dict:dict):
    logit = logit.cpu().detach().numpy()
    logit = logit * 255
    logit = logit.astype(np.uint8)
    logit = logit.reshape(logit.shape[2], logit.shape[3])
    bbox = box_coords_dict[name]
    original_width = bbox["xmax"] - bbox["xmin"]
    original_height = bbox["ymax"] - bbox["ymin"]
    resized_logit = cv2.resize(logit, (original_width,original_height), interpolation=cv2.INTER_NEAREST)
    create_dir(save_path)
    try:
        cv2.imwrite(os.path.join(save_path, name), resized_logit)
        return save_path

    except Exception as e:
        logger.error(f"Error saving prediction '{name}' to '{save_path}': {e}", exc_info=True)

# Function to persist per-image model confidence alongside the saved binary masks,
# since the raw probability map is discarded once the mask is thresholded and written to disk.
def save_confidence_scores(confidence_scores: dict, save_path: str):
    create_dir(save_path)
    csv_path = os.path.join(save_path, PREDICTION_CONFIDENCE_FILENAME)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name', 'confidence'])
        for name, confidence in confidence_scores.items():
            writer.writerow([name, confidence])
