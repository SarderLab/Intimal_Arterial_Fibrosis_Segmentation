import os
import copy
import json
import logging
from .config import DEFAULT_DOCKER_TMP_PATH, OVERLAYS_FOLDER_NAME, TMPDIR_ENV_NAME, COLLECTION_NAME,OP_FOLDER_NAME,JSON_ANNOTATION_TEMPLATE, PREDICTIONS_FOLDER_NAME, IMAGES_FOLDER_NAME
# retire-girder-dependency: this module-level `from girder_client import GirderClient` broke the
# live entrypoint (uploadIntemaAnnotations/uploadImages below, actually called from
# bin/get_prediction.py) even though GirderClient itself is only used as a type hint on four
# already-dead, unreferenced helpers (getItemId/get_file_name/getFiles/get_folderId, per Task 6.1's
# original rewrite notes). Dropped the import and those hints rather than the dead functions
# themselves, matching how dead code was left in place elsewhere in this migration.

logger = logging.getLogger(__name__)

def get_local_file_path():
    #Try to access mnt location (Specific to Docker dsa deployment at UF) #TODO
    filepath = ''
    if os.path.exists(DEFAULT_DOCKER_TMP_PATH):
        filepath = '{}/{}'.format(DEFAULT_DOCKER_TMP_PATH, os.listdir(DEFAULT_DOCKER_TMP_PATH)[0])
    #DSA's tmp file location is specified with this env value.
    elif os.getenv(TMPDIR_ENV_NAME,None):
        filepath = os.getenv(TMPDIR_ENV_NAME)
    else:
        # retire-girder-dependency: real dispatch (container_dispatch.py's build_job_env()) never
        # sets TMPDIR, and this container has no /mnt/girder_worker — found via a real containerized
        # run, which raised here immediately. Every sibling pipeline's own entrypoint already
        # defaults to '/tmp' the same way (os.getenv('TMPDIR', '/tmp')); this was the one place that
        # instead raised.
        filepath = '/tmp'
    return filepath

def getItemId(gc, file_id: str) -> str:
    """This function is used to get the corresponding itemId for a fileId on Girder.

    Args:
        gc (GirderClient): The girder-client object that is authentaicated. 
        file_id (str): The file_id of the file 

    Returns:
        str: Return the ItemId of the given File.
    """
    if not gc:
        raise ValueError("Please pass the gc object to access girder API")

    if not file_id:
        raise ValueError("File ID cannot be empty")
    
    try:
        response = gc.get(f'/file/{file_id}')
        return response['itemId']
    except Exception as e:
        raise e
    
def get_file_name(gc,fileid:str) -> str:
    """This function is used to return the filename for a given fileid

    Args:
        gc (GirderClient): The girderClient object for interacting with Girder API
        fileid (str): The file id of the file for which name is requested. 

    Returns:
        str: Return the filename on Girder for the requested fileid
    """
    try:
        if not fileid:
            raise ValueError("FileId cannot be empty")
        response = gc.get(f'/file/{fileid}')
        if not response.get('name'):
            raise ValueError("File Name is empty string")
        return response.get('name')
    except Exception as e:
        raise e

def getFiles(gc, itemId:str) -> list[dict]:
    """This function returns all the files that are present in the files section of an item on Girder.

    Args:
        gc (GirderClient): The girderClient object for interacting with Girder API
        itemId (str): The itemId of the item for which this information is requested. 

    Returns:
        list[dict]: Returns a list of JSON objects where each object corresponds to complete information about a file listed under that item.
    """
    endpoint = f'/item/{itemId}/files'
    try:
        if not itemId or not gc:
            raise ValueError("Please pass the ItemId and the girder client object")
        response = gc.get(endpoint, parameters={'limit': 0})  # limit=0 means unlimited in Girder
        return response
    except Exception as e:
        raise e

def get_folderId(gc, collectionName: str = None) -> str:
    """This function retrieves the folderId where the output pngs will be stored so they can be added and referenced from the annotation file. 
    By default, it looks for a collection with Name IntemaSegmentation. If it doesn't find that collection, it creates it. 
    After this, it checks inside this collection, for a folder output. It creates it if absent and returns the folderId

    Args:
        gc (GirderClient): The Girder Client object to interact with the Girder API
        collectionName (str, optional): Change the Collection name where the output masks will be stored. Defaults to None.

    Returns:
        str: Return the folderID where the resuting masks will be stored. 
    """
    if not gc:
        raise ValueError("Please pass the girder client object")
    if not collectionName:
        collectionName = COLLECTION_NAME

    try:
        collectionEndpoint = f'/collection?text={collectionName}'
        collection = gc.get(collectionEndpoint)
        if not collection:
            collection = gc.createCollection(COLLECTION_NAME, public=True)
        
        if isinstance(collection, list):
            collectionId = collection[0]['_id']
        else:
            collectionId = collection["_id"]

        if not collectionId:
            raise Exception(f"Unable to create Collection {COLLECTION_NAME}")
        folder = gc.get(path='folder', parameters={"parentType": "collection",
                                                   "parentId": collectionId,
                                                   "name": OP_FOLDER_NAME})
        if not folder:
            folder = gc.createFolder(parentId=collectionId,parentType='collection', name=OP_FOLDER_NAME, public=True)
        if isinstance(folder, list):
            return folder[0]["_id"]
        return folder["_id"]
    
    except Exception as e:
        raise e
    
def generateAnnotationJSON(girder_items:list,box_coords_dict:dict) -> dict:
    """This function is used to generate the Annotation data required for the Annotation layer for displaying the results of IntemaSegmentation. 

    Args:
        girder_items (list): A list of (imagename, girderId) where imagename is the name of the result mask and girderId is the corresponding id on Girder for the same image.
        box_coords_dict (dict): Provides the original dimensions of the Result image.

    Returns:
        dict: Returns a dict that will be used for the annotation file.
    """
    json_data = copy.deepcopy(JSON_ANNOTATION_TEMPLATE)
    elements = []
    for image, itemId in girder_items:
        annotation_item = {
            "type": "image",
            "opacity": 0.5,
            "hasAlpha": False
        }
        bbox = box_coords_dict[image]
        if not bbox:
            continue
        width = bbox["xmin"]
        height = bbox["ymin"]
        annotation_item["girderId"] = itemId
        annotation_item["transform"] = {
            "xoffset": width,
            "yoffset": height
        }
        elements.append(annotation_item)
    json_data["elements"] = elements
    return json_data
    
        

def uploadIntemaAnnotations(client,item_id:str,dataset_path:str,box_coords_dict:dict, upload_folder:str = "overlays") -> None:
    """Uploads a copy of the cropped source images and the prediction/overlay images as result files.

    retire-girder-dependency: dropped the "upload a second copy to a folder, convert it to a
    large-image tile item, so DSA's annotation viewer can render it" dance. That existed purely to
    support the final annotation-layer POST below it — which was already commented out (dead) in
    the source this was rewritten from. Nothing currently reachable used its output; the plain
    result-file upload preserves everything that was actually live.

    Args:
        client: storage_client.StorageClient
        item_id (str): The item ID of the svs image
        dataset_path (str): The basepath for accessing the local result files.
        box_coords_dict (dict): A dict containing the original dimensions of all the resulting masks.
    """
    if not dataset_path:
        raise ValueError("Please pass the info file containing the crop image information")

    folder_name = OVERLAYS_FOLDER_NAME if upload_folder == 'overlays' else PREDICTIONS_FOLDER_NAME
    folder_path = os.path.join(dataset_path, folder_name)
    available_images = {item for item in os.listdir(folder_path) if item.endswith('.webp')}

    cropped_img_path = os.path.join(dataset_path, IMAGES_FOLDER_NAME)
    cropped_images = [item for item in os.listdir(cropped_img_path) if item.endswith('.webp')]

    logger.info(f"Uploading {len(cropped_images)} cropped source image(s) to item {item_id}")
    for idx, image in enumerate(cropped_images):
        image_path = f"{cropped_img_path}/{image}"
        file_name = f"{image.split('_cropped')[0]}_cropped_image.webp"
        logger.info(f"[{idx + 1}/{len(cropped_images)}] Uploading '{image_path}' as '{file_name}'")
        uploadImages(client,item_id,file_path=image_path,filename=file_name)

    logger.info(f"Uploading {folder_name} for {len(cropped_images)} cropped image(s) to item {item_id}")
    for image in cropped_images:
        if image not in available_images:
            logger.warning(f"Skipping predicted upload for '{image}': file not found in '{folder_name}' folder.")
            continue
        image_path = f"{folder_path}/{image}"
        predicted_file_name = f"{image.split('_cropped')[0]}_predicted_image.webp"
        uploadImages(client,item_id,file_path=image_path,filename=predicted_file_name)


def uploadImages(client, item_id:str, file_path:str,filename=None) -> None:
    try:
        if not client or not item_id or not file_path:
            raise Exception(f"Please pass the parameters for file upload - (client, item_id, file_path)")
        client.upload_result_file(item_id, filename or os.path.basename(file_path), file_path)
    except Exception as e:
        raise e
    
    