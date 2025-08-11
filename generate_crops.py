import os
import csv
import girder_client
import argparse
import bin.utils as utils

from shapely.geometry import Polygon
from bin.get_csv import process_folder_annotations
from bin.download_svs import download_svs_files, delete_svs_files
from bin.artery_cropping import get_annotation_id, get_annotation_elements, process_point_annotation_elements, process_annotation_elements, find_closest_polygon_to_point, save_cropped_polygon_image_and_mask, find_parent_polygon_to_point
from bin.utils import create_dir


def process_csv_and_generate_crops(gc, csv_path: str, folder_name: str, wsi_dir: str, dataset_dir: str, point_annotation: str, parent_polygon_annot: str, polgon_annotations: list[str], margin: int):
    """
    Process the CSV file and generate cropped artery images.
    Parameters:
    - gc: Girder client instance
    - csv_path: Path to the CSV file containing item names and IDs
    - folder_name: Name of the folder to create for storing cropped images
    - wsi_dir: Directory where the SVS files are stored
    - dataset_dir: Directory where the cropped images will be saved
    - point_annotation: Name of the point annotation
    - parent_polygon: Name of the parent polygon annotation
    - polgon_annotations: List of names for the polygon annotations for segmentation
    - margin: Margin around the entity for cropping
    - save_flag: Flag to save cropped images
    Returns:
    - output_csv_path: Path to the CSV file containing box coordinates
    - folder_name: Name of the folder where cropped images are saved
    """

    box_coords = []
    create_dir(os.path.join(dataset_dir, folder_name))
    total_polygons = 0

    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for idx, row in enumerate(reader):
            item_name = row['Item Name'].strip()
            item_id = row['Item ID'].strip()
            print(f"Processing item {idx + 1}: {item_name} (ID: {item_id})")

            svs_file_path = os.path.join(wsi_dir, folder_name, item_name)
            if not os.path.exists(svs_file_path):
                print(f"SVS file not found: {svs_file_path}")
                continue

            try:
                annotation_id_point = get_annotation_id(gc, item_id, point_annotation)
                
                parent_polygons = []
                parent_polygon_found = False
                annotation_id_parent = get_annotation_id(gc, item_id, parent_polygon_annot)
                elements_parent = get_annotation_elements(gc, annotation_id_parent)
                labels_parent = process_annotation_elements(elements_parent)

                parent_polygons.extend([Polygon(poly) for polys in labels_parent.values() for poly in polys if len(poly) >= 4])
                if parent_polygons:
                    parent_polygon_found = True
                else:
                    print(f"No valid parent polygon found for '{parent_polygon_annot}' for item {item_name}. Skipping...")
                    continue


                if not parent_polygon_found:
                    print(f"No parent polygon annotation found for '{parent_polygon_annot}' for item {item_name}. Skipping...")
                    continue

                polygons = []
                polygon_found = False

                for polygon_annot in polgon_annotations:
                    try:
                        annotation_id_polygon = get_annotation_id(gc, item_id, polygon_annot)
                        elements_polygon = get_annotation_elements(gc, annotation_id_polygon)
                        labels_polygon = process_annotation_elements(elements_polygon)

                        polygons.extend([Polygon(poly) for polys in labels_polygon.values() for poly in polys if len(poly) >= 4])
                        polygon_found = True
                    except ValueError as e:
                        print(f"Error processing {item_name}: {e}")
                        continue
                total_polygons += len(polygons)
                if not polygon_found:
                    print(f"No polygon annotation found for either name '{', '.join(polgon_annotations)}' for item {item_name}. Skipping...")
                    continue
                
                if not polygons:
                    print(f"No polygon found for item {item_name}. Skipping...")
                    continue

                print(f"Found {len(polygons)} polygons for item {item_name}.")

                point_elements = get_annotation_elements(gc, annotation_id_point)
                points = process_point_annotation_elements(point_elements)

                if not points:
                    print(f"No points found in the point annotation for item {item_name}. Skipping...")
                    continue

                for point_index, point in enumerate(points):
                    parent_polygon = find_parent_polygon_to_point(point, parent_polygons)
                    closest_polygon = find_closest_polygon_to_point(point, polygons)

                    if parent_polygon and closest_polygon:
                        base_filename = f"{os.path.splitext(item_name)[0]}_point{point_index}"
                        create_dir(os.path.join(dataset_dir, folder_name, 'images'))
                        output_cropped_path = os.path.join(dataset_dir, folder_name, 'images', f"{base_filename}_cropped.png")
                        create_dir(os.path.join(dataset_dir, folder_name, 'masks'))
                        output_mask_path = os.path.join(dataset_dir, folder_name, 'masks', f"{base_filename}_mask.png")
                        create_dir(os.path.join(dataset_dir, folder_name, 'overlays'))
                        output_overlay_path = os.path.join(dataset_dir, folder_name, 'overlays', f"{base_filename}_overlay.png")

                        xmin, ymin, x_max, ymax = save_cropped_polygon_image_and_mask(svs_file_path, parent_polygon, closest_polygon, output_cropped_path, output_mask_path, output_overlay_path, margin=margin)
                        box_coords.append([item_name, point_index, xmin, ymin, x_max, ymax])
                        print(f"{idx + 1}: Processing point at index {point_index} for item {item_name}...")
                    else:
                        print(f"No artery found close to the point at index {point_index} for item {item_name}.")

            except ValueError as e:
                print(f"Error processing {item_name}: {e}")

    print(f"Total polygons processed: {total_polygons}")

    # Write box coordinates to CSV
    print(f"Processed and cropped {len(box_coords)} images.")
    output_csv_path = os.path.join("public", f'box_coordinates.csv')
    with open(output_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Slide Name', 'Cropped Artery Index', 'Xmin', 'Ymin', 'Xmax', 'Ymax'])
        writer.writerows(box_coords)
    return output_csv_path, folder_name

def main(args):

    utils.print_args(args)

    if args.api_url and args.token:
        gc = girder_client.GirderClient(apiUrl=str(args.api_url))
        gc.setToken(str(args.token))
    else:
        raise ValueError("API URL and Token are required.")

    FOLDER_ID = args.folder_id  # This should be the folder ID in Girder
    WORKING_DIR = args.working_dir  # This should be the working directory for saving WSI and dataset
    MARGIN = args.margin  # This should be the margin around the polygon for cropping
    
    # Ensure the working directory exists
    point_annotation = args.point  # This should be the name of the point annotation
    polgon_annotations = args.polygons  # This should be a list of names for the polygon annotations
    parent_polygon_annot = args.parent_polygon # This should be the name of the parent polygon annotation
    annotation_reqs = [point_annotation] + polgon_annotations + [parent_polygon_annot]
        
    folder_name, csv_path = process_folder_annotations(gc, FOLDER_ID, annotation_reqs)

    wsi_dir = os.path.join(WORKING_DIR, 'WSI')
    create_dir(wsi_dir)
    dataset_dir = os.path.join(WORKING_DIR, 'dataset')
    create_dir(dataset_dir)

    wsi_count, wsi_dir_path = download_svs_files(gc, csv_path, folder_name, wsi_dir)
    print(f"Downloaded {wsi_count} WSI files.")

    output_csv_path, folder_name = process_csv_and_generate_crops(gc, csv_path, folder_name, wsi_dir, dataset_dir, point_annotation, parent_polygon_annot, polgon_annotations, MARGIN)
    print(f"Box coordinates saved to {output_csv_path}")

    # Clean up downloaded SVS files
    delete_svs_files(wsi_dir_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process WSI files and generate cropped artery images.")
    parser.add_argument('--api_url', type=str, default="https://athena.rc.ufl.edu/api/v1/", help="Girder API URL")
    parser.add_argument('--token', type=str, help="Girder API Token", default="EXQLa2Ts6qa6swhKBu5mzTPLeCtyNlN5oijxiGCY46RitGp0IiTEIpQhaeXW5Ydn")
    parser.add_argument('--folder_id', type=str, help="Folder ID in Girder", required=True) 
    parser.add_argument('--working_dir', type=str, default="/orange/pinaki.sarder/anish.tatke/INTIMA/Anish/", help="Working directory for saving WSI and dataset Please specifiy the full path")
    parser.add_argument('--margin', type=int, default=10, help="Margin around the artery for cropping")
    parser.add_argument('--point', type=str, required=True, help="Name of the point annotation")
    parser.add_argument('--polygons', type=str, nargs='+', required=True, help="Names of the polygon annotations for arteries")
    parser.add_argument('--parent_polygon', type=str, required=False, help="Name of the parent polygon annotation for arteries", default="non_globally_sclerotic_glomeruli")

    args = parser.parse_args()
    main(args)

# srun --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8gb --partition=hpg-turin --gpus=1 --time=3:00:00 --pty bash -i

# Anish: python generate_crops.py --folder_id 686d630aee65a10c5ac15dcc --working_dir /orange/pinaki.sarder/anish.tatke/INTIMA/Anish/ --point crescent_pt --polygons CG_crescent --margin 30

# Lylybell: python generate_crops.py --folder_id 685daa87ee65a10c5a310605 --working_dir /orange/pinaki.sarder/anish.tatke/INTIMA/Anish/ --point FSGS_point --polygons FSGS --margin 50

# Connie: python generate_crops.py --folder_id 68655591ee65a10c5a4faed7 --working_dir /orange/pinaki.sarder/anish.tatke/INTIMA/Connie/ --point crescent_pt --polygons CG_crescent --margin 50

# Angitha: python generate_crops.py --folder_id 685d7d90ee65a10c5a040c65 --working_dir /orange/pinaki.sarder/anish.tatke/INTIMA/Angitha/ --point Intima_test --polygons arteries/arterioles --margin 30