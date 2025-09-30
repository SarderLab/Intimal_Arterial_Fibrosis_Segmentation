import girder_client
import pandas as pd


from bin.utils import create_dir

# Function to check if an item has the required annotations
def check_annotation(gc, item_id: str, item_name: str, annotation_reqs: list[str]):
    """
    Check if the item has the required annotations.
    Parameters:
    - gc: Girder client instance
    - item_id: ID of the item to check
    - item_name: Name of the item
    - annotation_reqs: List of required annotation names
    Returns:
    - bool: True if all required annotations are present, False otherwise
    """
    
    annotations_url = 'annotation'
    
    try:
        response = gc.get(annotations_url, parameters={'itemId': item_id})
        annotations = [annotation['annotation']['name'] for annotation in response]
        print(f"Item {item_name} has annotations: {annotations}")
        for annotation_req in annotation_reqs:
            if annotation_req not in annotations:
                print(f"Item {item_name} does not have required annotation: {annotation_req}")
            
        return any([annotation_req in annotations for annotation_req in annotation_reqs])
    
    except Exception as e:
        print(f'Error retrieving annotations for item {item_id}: {e}')

# Function to process folder annotations and return a DataFrame of items with required annotations
def process_folder_annotations(gc, folder_id: str, annotation_reqs: list[str]):
    """
    Process the annotations in a folder and return a DataFrame of items with required annotations.
    Parameters:
    - gc: Girder client instance
    - folder_id: ID of the folder to process
    - annotation_reqs: List of required annotation names
    Returns:
    - folder_name: Name of the folder
    - folder_path: Path to the CSV file containing items with required annotations
    """

    try:
        files = list(gc.listItem(folder_id))
        folder_name = gc.getFolder(folder_id)['name']
        data = []

        for file in files:
            item_name = file['name']
            item_id = file['_id']
            print(f"Processing item with ID: {item_id}\t{item_name}")
            if check_annotation(gc, item_id, item_name, annotation_reqs):
                data.append([item_name, item_id])

        print(f"Found {len(data)} items with annotation {annotation_reqs} in folder {folder_id}")

        df = pd.DataFrame(data, columns=['Item Name', 'Item ID'])

        file_path = f'public/{folder_name}.csv'
        df.to_csv(file_path, index=False)
        return folder_name, file_path

    except Exception as e:
        print(f'Error processing folder {folder_id}: {e}')
