import os
import argparse
import cv2
import warnings
import bin.utils as utils
from glob import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from albumentations import  HorizontalFlip, CoarseDropout, RandomBrightnessContrast

warnings.filterwarnings("ignore")

def load_dataset(path):
    images = sorted(glob(os.path.join(path, 'images', '*')))
    masks = sorted(glob(os.path.join(path, 'masks', '*')))

    return images, masks

def split_dataset(images, masks, split=0.2):
    split_size = int(len(images) * split)
    if split_size == 0:
        raise ValueError("Split size is zero. Please provide a larger dataset or a smaller split ratio.")

    train_x, test_x = train_test_split(images, test_size=split_size, random_state=42)
    train_y, test_y = train_test_split(masks, test_size=split_size, random_state=42)

    return (train_x, train_y), (test_x, test_y)

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_dataset(images, masks, resize_dims: tuple[int, int], save_dir, augmentations = None):
    print(f"Saving {len(images)} images and masks to {save_dir}")

    if augmentations is None:
        augmentations = []
        
    for x, y in tqdm(zip(images, masks), total=len(images)):
        file = x.split('/')[-1]
        name = file.split('.')[0]
        ext = file.split('.')[-1]

        x = cv2.imread(x, cv2.IMREAD_COLOR)
        y = cv2.imread(y, cv2.IMREAD_GRAYSCALE)
        augment = True if len(augmentations) > 0 else False
        if augment:
            aug_x, aug_y = [x], [y]
            for aug in augmentations:
                augmented = aug(image=x, mask=y)
                x_aug = augmented['image']
                y_aug = augmented['mask']

                aug_x.append(x_aug)
                aug_y.append(y_aug)
        else:
            aug_x = [x]
            aug_y = [y]


        idx = 0
        for ax, ay in zip(aug_x, aug_y):
            aug_name = f'{name}_{idx}.{ext}'

            save_image_path = os.path.join(save_dir, 'images', aug_name)
            save_mask_path = os.path.join(save_dir, 'masks', aug_name)

            ax = cv2.resize(ax, resize_dims, interpolation = cv2.INTER_AREA)
            ay = cv2.resize(ay, resize_dims, interpolation = cv2.INTER_AREA)

            cv2.imwrite(save_image_path, ax)
            cv2.imwrite(save_mask_path, ay)
            idx += 1

def main(args, augmentations=None):
    # Print the arguments
    utils.print_args(args)

    if not os.path.exists(args.path):
        raise ValueError(f"Path {args.path} does not exist. Please provide a valid path to the dataset.")

    save_dir = os.path.join(args.name)
    create_dir(save_dir)

    if len(args.splits) == 3:
        splits = ['train', 'valid', 'test']
        split_sizes = [float(s) for s in args.splits]
    elif len(args.splits) == 2:
        splits = ['train', 'test']
        split_sizes = [float(s) for s in args.splits]
    else:
        raise ValueError("Please provide 2 or 3 split sizes.")
    
    for item in splits:
        create_dir(os.path.join(save_dir, item, 'images'))
        create_dir(os.path.join(save_dir, item, 'masks'))

    images, masks = load_dataset(args.path)
    print(f"Found {len(images)} images and {len(masks)} masks.")
    if len(images) != len(masks):
        raise ValueError("Number of images and masks do not match.")
    
    resize_dims = (args.resize[0], args.resize[1])
    print(f"Resizing images and masks to {resize_dims[0]}x{resize_dims[1]} while saving.")
    
    if len(args.splits) == 3:
        (train_x, train_y), (test_x, test_y) = split_dataset(images, masks, split_sizes.pop())
        (train_x, train_y), (valid_x, valid_y) = split_dataset(train_x, train_y, split_sizes.pop())

        save_dataset(train_x, train_y, resize_dims, os.path.join(save_dir, 'train'), augmentations)
        save_dataset(valid_x, valid_y, resize_dims, os.path.join(save_dir, 'valid'), augmentations)
        save_dataset(test_x, test_y, resize_dims, os.path.join(save_dir, 'test'))
    elif len(args.splits) == 2:
        # If only train and test splits are provided
        (train_x, train_y), (test_x, test_y) = split_dataset(images, masks, split_sizes.pop())
        save_dataset(train_x, train_y, resize_dims, os.path.join(save_dir, 'train'), augmentations)
        save_dataset(test_x, test_y, resize_dims, os.path.join(save_dir, 'test'))
    else:
        raise ValueError("Invalid number of splits provided. Please provide 2 or 3 split sizes.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a dataset for kidney segmentation.")
    parser.add_argument('--name', type=str, default='segmentation_dataset', help='Name of the dataset.')
    parser.add_argument('--path', type=str, required=True, help='Path to the cropped images and masks')
    parser.add_argument('--splits', type=str, nargs='+', default=[0.8, 0.1, 0.1], help='Train, validation, and test split ratios.')
    parser.add_argument('--resize', type=int, nargs=2, default=[800, 800], help='Resize dimensions(width and height) for the images and masks.')

    augmentations = [
        HorizontalFlip(p=1.0),
        CoarseDropout(p=1.0, max_holes=10, max_height=32, max_width=32),
        RandomBrightnessContrast(p=1.0)
    ]

    args = parser.parse_args()
    main(args, augmentations=augmentations)

# python dataset_creator.py --name dataset --path /orange/pinaki.sarder/anish.tatke/INTIMA/Anish/dataset/Donors_excluded_after_biospy --splits 0.8 0.1 0.1 --resize 800 800

# python dataset_creator.py --name cresent_v2 --path /orange/pinaki.sarder/Davy_Jones_Locker/Backup_Orange/conniegao.usf/whole_glom/dataset/All_slides --splits 0.9 0.1 --resize 512 512

# python dataset_creator.py --name FSGS_v2 --path /orange/pinaki.sarder/Davy_Jones_Locker/Backup_Orange/lylybell.zhou/FSGS_v2 --splits 0.9 0.1 --resize 900 900

