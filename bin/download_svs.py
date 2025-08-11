import os
import csv
import girder_client

# Function to download SVS files from given CSV file
def download_svs_files(gc, csv_path: str, folder_name: str, wsi_dir: str):
    """
    Download SVS files based on the provided CSV file.
    Parameters:
    - gc: Girder client instance
    - csv_path: Path to the CSV file containing item names and IDs
    - folder_name: Name of the folder to create for storing SVS files
    - wsi_dir: Directory where the SVS files will be stored
    Returns:
    - count: Number of SVS files downloaded
    """
    
    wsi_dir_path = os.path.join(wsi_dir, folder_name)
    os.makedirs(wsi_dir_path, exist_ok=True)
    
    count = 0
    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            item_name = row['Item Name'].strip()
            item_id = row['Item ID'].strip()

            svs_file_path = os.path.join(wsi_dir_path, item_name)
            if os.path.exists(svs_file_path):
                count += 1
                print(f"SVS file already exists: {svs_file_path}")
                continue

            try:
                item_files = gc.get(f'item/{item_id}/files')
                svs_file_id = None

                for file_info in item_files:
                    if file_info['name'] == item_name:
                        svs_file_id = file_info['_id']
                        break

                if not svs_file_id:
                    print(f"No SVS file found for item {item_id} with name {item_name}")
                    continue

                print(f"Downloading SVS file: {item_name}")
                count += 1
                gc.downloadFile(svs_file_id, svs_file_path)

            except girder_client.HttpError as e:
                print(f"HTTP error occurred while processing item {item_id}: {e}")
            except Exception as e:
                print(f"Error occurred while processing item {item_id}: {e}")
    return count, wsi_dir_path

# Function to delete the downloaded SVS files
def delete_svs_files(wsi_dir: str):
    """
    Delete all downloaded SVS files in the specified directory.

    Parameters:
    - wsi_dir: Path to the directory containing the downloaded SVS files
    """
    for root, dirs, files in os.walk(wsi_dir):
        for file in files:
            if file.endswith(('.svs', '.tiff')):
                file_path = os.path.join(root, file)
                os.remove(file_path)
                print(f"Deleted SVS file: {file_path}")

    # Delete the directory if it is empty
    if not os.listdir(wsi_dir):
        os.rmdir(wsi_dir)
        print(f"Deleted empty directory: {wsi_dir}")
    else:
        print(f"Directory {wsi_dir} is not empty, not deleted.")
