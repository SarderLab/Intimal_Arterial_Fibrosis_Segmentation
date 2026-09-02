from typing import List
from itseg.config import DEFAULT_ANNOTATIONS_REQ, ARTERIES_FEATURE_FILE
from itseg.utils import get_local_file_path


def check_annotations(annotation_list: List[str], annotations: list) -> List[str]:
    """Checks whether all the required annotation layers are present before proceeding.

    Args:
        annotation_list (list): Names of the required annotation layers.
        annotations (list): This item's annotations, from storage_client.get_annotations().

    Returns:
        list: Names from annotation_list that are NOT present (empty if all present).
    """
    if not annotation_list:
        raise ValueError("Please provide atleast one annotation file to verify")

    names = [annotation['annotation']['name'].strip().lower() for annotation in annotations]
    missing = [name for name in annotation_list if name.lower() not in names]
    if missing:
        print(f'Annotation(s) not present on the slide: {missing}. Please upload it/them and try again')
    return missing


# Check whether both the annotation files are present, then download the WSI and any required feature files.
def check_and_download_files(item_id: str, client, annotations: list, annotation_list=None) -> str:
    if not annotation_list:
        annotation_list = DEFAULT_ANNOTATIONS_REQ

    missing = check_annotations(annotation_list=annotation_list, annotations=annotations)
    if missing:
        raise Exception(f"Missing the annotations required for the plugin: {missing}")

    local_path = get_local_file_path()
    full_file_path = client.download_input(item_id, local_path)
    download_feature_files(client, item_id=item_id, feature_fnames=[ARTERIES_FEATURE_FILE])
    return full_file_path


def download_feature_files(client, item_id: str, feature_fnames: List = None):
    if not feature_fnames:
        return

    local_path = get_local_file_path()
    files = client.list_files(item_id)
    existing_names = {file['name'].strip() for file in files}

    for feature_file_name in feature_fnames:
        if feature_file_name in existing_names:
            client.download_file_by_name(item_id, feature_file_name, local_path)
