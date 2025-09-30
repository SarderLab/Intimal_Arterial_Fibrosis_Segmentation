import os
import csv
import girder_client
import argparse

from shapely.geometry import Polygon
from bin.get_csv import process_folder_annotations
from bin.download_svs import download_svs_files
from bin.artery_cropping import get_annotation_id, get_annotation_elements, process_point_annotation_elements, process_annotation_elements, find_closest_polygon_to_point, save_cropped_polygon_image
from bin.get_prediction import evaluate
from bin.evaluate_csv import evaluate_csv
from bin.utils import create_dir, download_feature_files

def process_csv_and_generate_crops(gc, csv_path, wsi_dir, dataset_dir, annotation_name_intima, annotation_name_arteries, artery_margin, save_flag):
    box_coords = []

    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for idx, row in enumerate(reader):
            item_name = row['Item Name'].strip()
            item_id = row['Item ID'].strip()

            svs_file_path = os.path.join(wsi_dir, item_name)
            if not os.path.exists(svs_file_path):
                print(f"SVS file not found: {svs_file_path}")
                continue

            try:
                annotation_id_intima = get_annotation_id(gc, item_id, annotation_name_intima)

                artery_polygons = []
                artery_found = False

                for artery_name in annotation_name_arteries:
                    try:
                        annotation_id_arteries = get_annotation_id(gc, item_id, artery_name)
                        elements_arteries = get_annotation_elements(gc, annotation_id_arteries)
                        labels_arteries = process_annotation_elements(elements_arteries)

                        artery_polygons.extend([Polygon(poly) for polys in labels_arteries.values() for poly in polys if len(poly) >= 4])
                        artery_found = True
                    except ValueError as e:
                        print(f"Error processing {item_name}: {e}")
                        continue

                if not artery_found:
                    print(f"No artery annotation found for either name {f' '.join(annotation_name_arteries)} for item {item_name}. Skipping...")
                    continue

                if not artery_polygons:
                    print(f"No artery polygons found for item {item_name}. Skipping...")
                    continue

                elements_intima = get_annotation_elements(gc, annotation_id_intima)
                points_intima = process_point_annotation_elements(elements_intima)

                for point_index, point in enumerate(points_intima):
                    closest_artery_poly = find_closest_polygon_to_point(point, artery_polygons)

                    if closest_artery_poly:
                        base_filename = f"{os.path.splitext(item_name)[0]}_point{point_index}"
                        create_dir(os.path.join(dataset_dir, 'images'))
                        output_cropped_path = os.path.join(dataset_dir, 'images', f"{base_filename}_cropped.png")

                        xmin, ymin, x_max, ymax = save_cropped_polygon_image(svs_file_path, closest_artery_poly, output_cropped_path, margin=artery_margin, save_flag=save_flag)
                        box_coords.append([item_name, point_index, xmin, ymin, x_max, ymax])
                        print(f"{idx + 1}: Processing point at index {point_index} for item {item_name}...")
                    else:
                        print(f"No artery found close to the point at index {point_index} for item {item_name}.")

            except ValueError as e:
                print(f"Error processing {item_name}: {e}")

    # Write box coordinates to CSV
    print(f"Processed and cropped {len(box_coords)} images.")
    output_csv_path = os.path.join("public", f'box_coordinates.csv')
    with open(output_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Slide Name', 'Cropped Artery Index', 'Xmin', 'Ymin', 'Xmax', 'Ymax'])
        writer.writerows(box_coords)
    return output_csv_path

def main(args):
    folder_id = str(args.folder_id)
    artery_margin = int(args.artery_cropping_margin)
    working_dir = str(args.working_dir)


    if args.api_url and args.token:
        gc = girder_client.GirderClient(apiUrl=str(args.api_url))
        gc.setToken(str(args.token))
    else:
        raise ValueError("API URL and Token are required.")

    annotation_name_intima = "Intima_test"
    annotation_name_arteries = ["arteries/arterioles", " arteries/arterioles"]
    create_dir('public')
    folder_name, csv_path = process_folder_annotations(gc, folder_id, [annotation_name_intima] + annotation_name_arteries)

    wsi_dir = os.path.join(working_dir, 'WSI', folder_name)
    create_dir(wsi_dir)
    dataset_dir = os.path.join(working_dir, 'dataset', folder_name)
    create_dir(dataset_dir)
    feature_path = os.path.join(working_dir, 'feature_files', folder_name)
    create_dir(feature_path)

    wsi_count, wsi_dir = download_svs_files(gc, csv_path, wsi_dir)
    print(f"Downloaded {wsi_count} WSI files to {wsi_dir}")

    download_feature_files(gc, folder_id, feature_path, csv_path)
    print(f"Feature files downloaded to {feature_path}")

    checkpoint_params = {
        'val': str(args.model_save_type),
        'path': str(args.model_path),
    }
    save_flag=True

    output_csv_path = process_csv_and_generate_crops(gc, csv_path, wsi_dir, dataset_dir, annotation_name_intima, annotation_name_arteries, artery_margin, save_flag)
    pred_path = evaluate(dataset_dir, checkpoint_params, save_flag)
    print(f"Predictions saved to {pred_path}")

    results_path = evaluate_csv(output_csv_path, feature_path, dataset_dir)
    print(f"Evaluation results saved to {results_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_url", help="API URL", required=False, default="https://athena.rc.ufl.edu/api/v1")
    parser.add_argument("--token", help="API Token (User Specific)", required=False, default="Zs1B7csT05Icu59hlUtcEWLnWNAVIpZ4saQwMxYq8zkjfNuQx7HSWiu7kPlinjSe")
    parser.add_argument("--folder_id", help="Folder ID", required=True)
    parser.add_argument("--artery_cropping_margin", help="Margin for artery cropping", required=False, default=30)
    parser.add_argument("--working_dir", help="Working Directory: Directory to store WSI images, cropped images and predictions", required=True)
    parser.add_argument("--model_path", help="Path to trained and tested model", required=False, default='/orange/pinaki.sarder/anish.tatke/IntimaThickness/model/')
    parser.add_argument("--model_save_type", help="Which checkpoint to use for model: loss/accuracy/adc", required=False, default='loss')
    args = parser.parse_args()

    main(args)

    """
    # python inference.py --folder_id 68d6d8d6df336091a366905a --working_dir /orange/pinaki.sarder/anish.tatke/IntimaThickness
    """