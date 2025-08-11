#  Histological Segmentation Pipeline

## Introduction
This project focuses on segmenting point annotated entities and calculating computational thickness and other pathological metrics WSI images using three main scripts. The `train` script allows users to train a custom UNET model, while `evaluate` assesses model performance on test data. The core `inference` script processes WSI images by downloading `.svs` files based on a user-provided Folder ID, filters images containing **intima** and **artery** annotations (specific to usecase), and crops regions of interest. It then applies the trained model to generate predictions and calculates key metrics like **Intimal Thickness** and **Stenosis Ratio** through computer vision operations.

The last step is completely specific to this project and can be altered. For exmaple, if just segmentation is required to be the downstream task for this ML pipeline, one can make modifications to the code for removal of the thickness calculation part and just generate segmentation pipeline to generate predictions

## Installation
1. Clone the repository:
```bash
git clone https://github.com/SarderLab/Intimal_Arterial_Fibrosis_Segmentation
cd Intimal_Arterial_Fibrosis_Segmentation
```

2. Set up the environment in HPG. (Optional) Change the name of the environment by first editing the `name` field in the `.yml` file:
```
module load conda
conda env create -f environment.yaml

# If you already have environment setup but need to update with most new yml file
conda env update --file environment.yml
```

3. Activate environment
```
conda activate MestC
```


4. Add kernel definition
```
python -m ipykernel install --user --name MestC  --display-name MestC
```

## Getting Tokens and Access
For accessing the WSI images on [Athena](https://athena.rc.ufl.edu/#), one needs to the [Web-API](https://athena.rc.ufl.edu/api/v1) and perform 2 crucial operations.

- Access the `POST: /api_key`: Give a appropriate name and `tokenDuration` of 365. Copy the API_Key in the response.
- Access the `POST: /api_key/token`: Give the API_Key created above and give `duration` as 365. Copy this token and use in your code

## Scripts

NOTE: If any of these scripts take longer to process, run this command for GPU access in the terminal:
```
srun --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8gb --partition=hpg-turin --gpus=1 --time=2:00:00 --pty bash -i
```

- `-generate_crops.py`: This script is specifically designed to generate the crops from a given list of WSI images contained in a folder on Athena. Running this script generates the cropped images of all specifed polygons **nearest** to the specified point annotation. The script accepts the following arguments:

    - `--folder_id`: The unique identifier for the folder on Athena containing the annotated WSI images.
    - `--working_dir`: Path to the local directory where cropped images and masks will be saved.
    - `--point`: Name of the point annotation to use for locating regions of interest (e.g., "Intima_test").
    - `--parent_polygon`: Name of the parent polygon annotation, by default we will be using "non_globally_sclerotic_glomerulli"
    - `--polygon`: Name of the polygon annotation to use for cropping (e.g., "arteries/arterioles", "CG_cresent", "FSGS", etc).
    - `--margin`: Margin (in pixels) to include around the polygon annotation when cropping.
    - `--api_url`: The API endpoint URL for Athena's Girder Client (e.g., `https://athena.rc.ufl.edu/api/v1/`).
    - `--token`: User's private authentication token for accessing the Athena API.

    These flags allow you to specify the source data, annotation types, cropping parameters, and authentication details required to generate the desired image crops.

    Command for running this script with flags given below:
    ```
    python generate_crops.py --folder_id [Athena folder_id] --working_dir [path in orange/blue] --point [name of point annotation] --polygon [name of polygon annotation] --margin [margin for cropping]
    ```

    - `dataset_creator.py`: This script is designed to facilitate the creation of datasets by organizing cropped images and their corresponding ground truth masks into a structured format suitable for training and evaluation. It helps automate the process of pairing images with masks, splitting data into training and validation sets, and ensuring consistency in dataset preparation. The script accepts the following arguments:
        - `--name`: Name of the dataset to be created.
        - `--path`: Path to the directory containing the cropped images and masks. The cropped images must be in the folder called `images` and masks should be in the folder called `masks`.
        - `--splits`: Space-separated split sizes for train/val/test (e.g. 0.7 0.15 0.15).
        - `--resize`: Space-seperated Width and Height dimensions for resizing your images (e.g. 800 800)

        These arguments allow you to specify the dataset name, source directory, desired split ratios, and an optional seed for consistent results. You can also change the augmentation methods and types by editing the code. Currently the code performs these Augmentations by default:

    ```
        augmentations = [
            HorizontalFlip(p=1.0),
            CoarseDropout(p=1.0, max_holes=10, max_height=32, max_width=32),
            RandomBrightnessContrast(p=1.0)
        ]
    ```
    Command for running this script with flags given below:

    ```
    python dataset_creator.py --name [dataset_name] --path [path_to_files] --splits [space seperated split sizes] --resize [space seperated width & height]
    ```

- `train.py`: This script is used to train the segmentation model using user-specified cropped PNG images and their corresponding ground truth masks. The images and masks must be spatially aligned for correct training. The script accepts the following arguments:

    - `--dataset_path`: Path to the dataset files which contain the folders named after their split type. Eg: train, valid, test
    - `--epochs`: Number of training epochs.
    - `--batch_size`: Batch size for training.
    - `--lr`: Initial learning rate for the optimizer.
    - `--training_type`: Traing in normal setup or K-Fold setup: `normal` | `k-fold`
    - `--folds`: Number of cross-validation folds to use. This is a required field if training_type is `k-fold`.
    - `--seed`: Random seed for reproducibility.

    **Training Flow:**
    1. Sets the random seed, prepares the device (CPU/GPU), and creates necessary directories.
    2. Loads images and masks from the specified directories. The scripts expect the dataset to be split before hand
    3. Initializes PyTorch Datasets and DataLoaders for both splits.
    4. Sets up the UNET model (with optional attention), optimizer, loss function (`nn.BCELoss`), and learning rate scheduler if specified.
    5. Performs k-fold cross-validation training if `--folds` > 1 or if training type if `k-fold` folds are specified.

        - If the training type is `k-fold`, the folds should be specified. 
        - The model trains `k+1` models, out of which `k` models are trained on respective folds of dataset while a main model is trained on the entire dataset and checkpoints of saved according to the average performance of the `k` models.
        - When the `k-fold` is opted, the script expects the `dataset_path` to not contain any validation set (`valid/`).
    6. Saves model checkpoints and logs metrics (loss, accuracy, etc.) to the specified `--save_dir` using the `--model_uid` for identification.
    7. Optionally applies early stopping if enabled.
    8. Retains only the best-performing model(s) based on validation metrics.

This modular setup allows for flexible experimentation with different datasets, model configurations, and training strategies.

Command for running this script with flags given below:

```
python train.py --dataset_path [path_to_dataset] --epochs [num_of_epochs] --batch_size [batch_size] --lr [starting_learning_rate] --training_type [training_type]
```

- `evaluate.py`: The evaluation script goes hand in hand with the training script. The evaluation script uses the test set split formulated in the training script to generate evaluations. The results of the evaluation are logged when the script is run, but users can also view the results stored in csv format in the `results/` directory. The csv file helps use see the performance of the model on each image from the test set. Like the training, the evaluate script does not require many arguments to be specified.
    - `--dataset_path`: Path to your dataset which contains 'test' folder
    - `-uid`: Model UID you want to load
    - `checkpoint_type`: The type of checkpoint you want to load. Please choose from 'loss', 'accuracy' and 'adc'.
    - `--checkpoint_epoch`: The epoch which you want to load from the saved models(it should be saved at that epoch)
    - `-s`|`--save_predictions`: By default this is true, so you predictions will be saved in `test/predictions/[YourModelName-UID]/`.
    - `--seed`: The user can specify a seed for dataset spliting and random generation. This helps in reproducing results for research purposes.


- `inference.py`: The final script is the inference script. The user again need to specify many arguments necessary for running inference any the user specified data using user specified model. The script takes a directory of WSI images, crops the correctly annotated WSI images into png images and stores them. The model is then used to generate predictions over these images and finally a `csv` is generated summarizing the requried computations for each image. The following arguments are expected from the inference script:
    - `--api_url`: This requires the API_URL that Girder Client uses to the filter and fetch data.
    - `--token`: User's private token for accessing the API URL.
    - `--folder_id`: Takes in the folder ID which is unique to the each folder in the API URLs file system.
    - `--artery_cropping_margin`: Margin(in pixels) used to surround the annotated intima before cropping.
    - `--working_dir`: This is the path to the working directory where the WSI images are downloaded, cropped images and predictions are stored.
    - `--model_path`: The model path is required for the model checkpoint to be loaded and intialized.
    - `--model_save_type`: The best metrics according to which the respective checkpoint will be loaded.
    - `--model_uid`: Specifies the model's unique identifier which is used to load the model.

    The inference script is followed a series of predefined steps which are run in the given order for generating predictions and computation results.
    1. The script starts with initializing a Girder Client `gc` object which is used to fetch WSI files, annotations, etc.
    2. The `process_folder_annotation` function is then called which collects all the WSI files in the give `folder_id` with the specified annotation present in them and store the names and ids in a `csv` file names after the specific `folder_name` peratining to the `folder_id` using `gc` client.
    3. The `download_svs` function downloads all these `.svs` files in the specifed directory path `working_dir/folder_name/WSI`.
    4. The `process_csv_and_generate_crops` function is then called to take in all the WSI images downloaded, find point annotations for each, crop the images along with the specified `artery_margin`(pixels) around it. The cropped images are stored in the `working_dir/dataset/folder_name/images` path.
    5. Once the cropped images are generated, the script prepares the specified model checkpoint from the `model_path` using the `model_save_type` and `model_uid`. The model is then used to generate predictions over all the cropped images and the predictions are stored in `working_dir/dataset/folder_name/predictions` path.
    6. The `evaluate_csv` function is the last function in the script which takes all the predictions for each cropped artery image, and performs morphological operation like **contourDetection**, **distanceTransform** and **skeletonize** to calculate the necessary computations.
    7. The results of this are saved in a `csv` which is stored in `working_dir/dataset/folder_name/intimal_pipeline_results.csv`

## Bugs and Assumptions
- Assumptions:
    - The `train.py` assumes that the user is specifiying a path to the cropped images and respective ground truth masks. This assumption is done as the model can only perform correctly if the crops and masks are exactly aligned in resolution.
    - The `inference.py` assumes that the user is giving folder ID with point annotated WSI images with annotations name `Intima_test` and `arteries/arterioles`.
