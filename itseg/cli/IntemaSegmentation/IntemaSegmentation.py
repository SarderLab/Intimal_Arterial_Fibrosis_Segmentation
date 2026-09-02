import os
import csv
import sys
import logging

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)

from shapely.geometry import Polygon
from itseg.bin.download_files import check_and_download_files
from bin.artery_cropping import get_annotation_elements_by_name, process_point_annotation_elements, process_annotation_elements, find_closest_artery_to_point, save_cropped_artery_image
from bin.get_prediction import evaluate
from bin.evaluate_csv import evaluateCSV
from bin.utils import create_dir
from itseg.storage_client import StorageClient
from itseg.config import INTIMA_ANNOTATION_NAME, ARTERIES_ANNOTATION_NAME,BBOX_INFO_FILE,IMAGES_FOLDER_NAME


def process_csv_and_generate_crops(annotations, svs_file_path: str, item_id: str, dataset_dir:str, annotation_name_intima:str, annotation_name_arteries:str, artery_margin, save_flag=True):
    box_coords = []
    box_coords_dict = {}
    item_name = os.path.basename(svs_file_path)
    try:
        elements_arteries = get_annotation_elements_by_name(annotations, annotation_name_arteries)
        labels_arteries = process_annotation_elements(elements_arteries)
        artery_polygons = [Polygon(poly) for polys in labels_arteries.values() for poly in polys if len(poly) >= 4]

        elements_intima = get_annotation_elements_by_name(annotations, annotation_name_intima)
        points_intima = process_point_annotation_elements(elements_intima)

        for point_index, point in enumerate(points_intima):
            closest_artery_poly = find_closest_artery_to_point(point, artery_polygons)

            if closest_artery_poly:
                base_filename = f"{os.path.splitext(item_name)[0]}_point{point_index}"
                create_dir(os.path.join(dataset_dir, IMAGES_FOLDER_NAME))
                output_cropped_path = os.path.join(dataset_dir, IMAGES_FOLDER_NAME, f"{base_filename}_cropped.webp")

                xmin, ymin, xmax, ymax = save_cropped_artery_image(svs_file_path, closest_artery_poly, output_cropped_path, save_flag, margin=artery_margin)
                box_coords.append([item_name, point_index, xmin, ymin, xmax, ymax])
                box_coords_dict[f"{base_filename}_cropped.webp"] = {
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax":xmax,
                    "ymax":ymax
                }
            else:
                print(f"No artery found close to the point at index {point_index} for item {item_name}.")

    except ValueError as e:
        print(f"Error processing {item_id}: {e}")

    # Write box coordinates to CSV
    output_csv_path = os.path.join(dataset_dir,BBOX_INFO_FILE)
    with open(output_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Slide Name', 'Cropped Artery Index', 'Xmin', 'Ymin', 'Xmax', 'Ymax'])
        writer.writerows(box_coords)
    return output_csv_path, box_coords_dict

if __name__ == '__main__':
    item_id = os.environ['ITEM_ID']
    storage_api_url = os.environ['STORAGE_API_URL']
    job_auth_token = os.environ['JOB_AUTH_TOKEN']
    model_id = os.environ['MODEL_ID']
    artery_margin = int(os.environ.get('ARTERY_CROPPING_MARGIN', '30'))
    require_gpu = os.environ.get('REQUIRE_GPU', 'True').lower() == 'true'

    client = StorageClient(storage_api_url, job_auth_token)

    annotations = client.get_annotations(item_id)
    svs_file_path = check_and_download_files(item_id=item_id, client=client, annotations=annotations)
    dataset_dir = os.path.dirname(svs_file_path)

    model_dir = os.path.join(dataset_dir, 'model')
    client.download_model_dir(model_id, model_dir)
    model_files = os.listdir(model_dir)
    if len(model_files) != 1:
        raise RuntimeError(f'Expected exactly one file in model {model_id}, found: {model_files}')
    model_file_path = os.path.join(model_dir, model_files[0])

    output_csv_path, box_coords_dict = process_csv_and_generate_crops(annotations, svs_file_path=svs_file_path, item_id=item_id, dataset_dir=dataset_dir, annotation_name_intima=INTIMA_ANNOTATION_NAME, annotation_name_arteries=ARTERIES_ANNOTATION_NAME, artery_margin=artery_margin)
    pred_path = evaluate(client, item_id, dataset_dir, model_file_path=model_file_path, box_coords_dict=box_coords_dict, require_gpu=require_gpu)
    evaluateCSV(client, item_id, output_csv_path, svs_file_path, dataset_dir)
