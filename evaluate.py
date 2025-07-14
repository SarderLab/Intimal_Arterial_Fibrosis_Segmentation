import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

import warnings
warnings.filterwarnings("ignore")

from bin.utils import create_dir, load_checkpoint_from_uid, print_args
from bin.trainer import evaluate
from resources.Models import UNETWithAttention
from resources.Dataset import SegTrainDataset
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

def get_model(uid, checkpoint_path, checkpoint_epoch, checkpoint_type):
    """
    Load the model from the checkpoint.
    """
    if checkpoint_type and checkpoint_type not in ['loss', 'accuracy', 'adc']:
        raise ValueError(f"Invalid checkpoint type: {checkpoint_type}. Must be one of ['loss', 'accuracy', 'adc'] or not specified.")
    
    model_name = f"{UNETWithAttention.__name__}{uid}"
    print(f"Model Name: {model_name}")

    checkpoints = os.listdir(os.path.join(checkpoint_path, model_name))
    checkpoints = list(filter(lambda x: checkpoint_type in x, checkpoints)) if checkpoint_type else list(filter(lambda x: 'at' in x, checkpoints))
    epochs = [int(cp.split('_')[-1].split('.')[0]) for cp in checkpoints]

    if not epochs:
        raise FileNotFoundError(f"No checkpoints found for model {model_name} with type {checkpoint_type}.")
    
    if checkpoint_epoch == 'best':
        checkpoint_epoch = max([int(epoch) for epoch in epochs])
    else:
        if int(checkpoint_epoch) not in epochs:
            raise ValueError(f"Checkpoint epoch {checkpoint_epoch} not found for model {model_name}. Available epochs: {epochs}")
    
    print(f"Loading {checkpoint_type} checkpoint for {model_name} at epoch {checkpoint_epoch}")
    unet = UNETWithAttention(1)
    optim = torch.optim.Adam(unet.parameters(), lr=1e-4)
    unet, optim, metrics = load_checkpoint_from_uid(unet, optim, uid, checkpoint_epoch, checkpoint_type, checkpoint_path)

    print(f"Model loaded with {sum(p.numel() for p in unet.parameters() if p.requires_grad)} trainable parameters.")
    print("Model Summary:\n", unet)

    return unet, optim, metrics


def main(args, test_set_path, checkpoint_path, results_path, method, transforms = None):

    # Print the arguments
    print_args(args)

    # Set the device to GPU if available, else CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device Type:', device)    

    # Get the Dataset
    dataset = SegTrainDataset(test_set_path, transforms=transforms)
    print(f"Test Set Size {len(dataset)}")

    save_predictions = args.save_predictions

    # Load the model
    unet, optim, metrics = get_model(args.uid, checkpoint_path, args.checkpoint_epoch, args.checkpoint_type)
    unet.to(device)
    
    # Evaluate the model
    time_taken, saved_path = evaluate(unet, args.checkpoint_epoch, dataset, device, "Test", test_set_path, method, save_predictions, results_path)
    print(f"Took {sum(time_taken):.4f} to predict {len(dataset)} number of images")
    if saved_path:
        print(f"Results saved at {saved_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, help="Path to the dataset", required=False, default="dataset/")
    parser.add_argument("--uid", type=str, help="Unique ID for model", required=True)
    parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint directory", required=False, default="./checkpoints/")
    parser.add_argument("--checkpoint_type", type=str, help="Type of checkpoint to load", required=False, default=None, choices=['loss', 'accuracy', 'adc'])
    parser.add_argument("--checkpoint_epoch", type=str, help="Epoch number of the checkpoint to load", required=False, default='best')
    parser.add_argument("-s", "--save_predictions", action='store_true', help="Save predictions to disk", default=True)
    parser.add_argument("--seed", type=int, help="Seed for reproducability", required=False, default=42)


    args = parser.parse_args()
    seed = int(args.seed)
    os.environ['PYTHONSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    checkpoint_path = args.checkpoint_path
    results_path = "./results/"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path {checkpoint_path} does not exist.")
    
    create_dir(results_path)

    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist. Please provide a valid dataset path.")
    
    test_set_path = os.path.join(dataset_path, 'test')
    if not os.path.exists(test_set_path):
        raise FileNotFoundError(f"Test set path {test_set_path} does not exist. Please provide a valid dataset path.")
    
    transforms = T.Compose([
        T.ToPILImage(),
        T.Resize((512, 512)),
    ])

    method = 'basic'

    transforms = T.Compose([
        T.ToPILImage(),
        T.Resize((512, 512)),
    ])

    main(args, test_set_path, checkpoint_path, results_path, method, transforms)

# python evaluate.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/dataset --uid f69206e9 --checkpoint_type loss --checkpoint_epoch 3 -s

# python3 evaluate.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/cresent_ds --uid caf77b8d --checkpoint_type loss --checkpoint_epoch 'best' -s

# python3 evaluate.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/FSGS_v2 --uid 8e0f7e5d --checkpoint_type loss --checkpoint_epoch 'best' -s 