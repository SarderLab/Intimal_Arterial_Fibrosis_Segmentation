# Imports
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
import argparse

from torchvision import transforms as T
from bin.utils import create_dir, get_metrics, save_checkpoint, plot_performance, keep_best_models, print_args, plot_singlemodel_performance
from bin.trainer import train, validate
from resources.Models import UNETWithAttention
from resources.Dataset import SegTrainDataset
from resources.Losses import UnifiedFocalLoss
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import KFold

def normal_training(train_dataset, valid_dataset, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE, device, loss_fn, method, checkpoint_path, files_path):
    train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True, num_workers = 2)
    valid_loader = DataLoader(valid_dataset, BATCH_SIZE // 2, shuffle=False)
    print(f"Number of batches in training set: {len(train_loader)}")
    print(f"Number of batches in validation set: {len(valid_loader)}")

    torch.cuda.empty_cache()
    model = UNETWithAttention(1).to(device)
    
    file_name = f"model_{model._get_name()}{model.uid}"
    print(f"Model Summary: {file_name}\n", model)

    optim = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, 'min')
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    best_val_adc = 0.0

    train_d = {'loss': [], 'acc': [], 'adc': []}
    val_d = {'loss': [], 'acc': [], 'adc': []}

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc, train_adc = train(epoch, model, train_loader, loss_fn, optim, NUM_EPOCHS, device, method)
        train_d['loss'].append(train_loss)
        train_d['acc'].append(train_acc)
        train_d['adc'].append(train_adc)
        val_loss, val_acc, val_adc = validate(epoch, model, valid_loader, loss_fn, optim, NUM_EPOCHS, device, method)
        val_d['loss'].append(val_loss)
        val_d['acc'].append(val_acc)
        val_d['adc'].append(val_adc)
        
        scheduler.step(val_loss)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            save_checkpoint(epoch, model, optim, 'accuracy', metrics, checkpoint_path)
            
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            save_checkpoint(epoch, model, optim, 'loss', metrics, checkpoint_path)

        elif val_adc > best_val_adc:
            best_val_adc = val_adc
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            save_checkpoint(epoch, model, optim, 'adc', metrics, checkpoint_path)

    plot_performance(train_d, val_d, files_path, f"{file_name}_{NUM_EPOCHS}")

def k_fold_training(dataset, K_FOLDS, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, device, loss_fn, method, checkpoint_path, files_path):
    """
    This function is a placeholder for K-Fold training logic.
    It is not implemented in this script but can be used to implement K-Fold training.
    """
    kfold = KFold(n_splits=K_FOLDS, shuffle=True)
    fold_ids = list(kfold.split(dataset))

    # Random Subset Samplers for each fold
    train_samplers = [SubsetRandomSampler(ids[0]) for ids in fold_ids]
    valid_samplers = [SubsetRandomSampler(ids[1]) for ids in fold_ids]

    # Dictionary for storing the average results across all folds
    train_results = {'loss': [], 'acc': [], 'adc':[]}
    val_results = {'loss': [], 'acc': [], 'adc':[]}

    torch.cuda.empty_cache()
    # Base Model Initialization
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=4)
    unet = UNETWithAttention(1).to(device)
    model_name = f"{unet._get_name()}{unet.uid}"

    print(f"Model Summary: {model_name}\n", unet)

    optim = torch.optim.Adam(unet.parameters(), lr=LEARNING_RATE)

    # Lists for storing intermediate results
    main_losses, main_accs, main_adcs = [], [], []

    # Best Accuracy and Loss initializtion
    best_loss = float('inf')
    best_acc = 0.0
    best_adc = 0.0
    
    best_models = dict(
        loss=None,
        adc=None,
        accuracy=None
    )

    # K-Fold Model, Optimizer and Scheduler Initialization
    models = [UNETWithAttention(1) for _ in range(K_FOLDS)]
    optimizers = [torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) for model in models]
    schedulers = [torch.optim.lr_scheduler.ReduceLROnPlateau(optim, 'min') for optim in optimizers]

    # Model Run
    for epoch in range(NUM_EPOCHS):
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        train_adcs = []
        val_adcs = []
        for fold, (train_sampler, valid_sampler, fold_model, fold_optim, fold_scheduler) in enumerate(zip(train_samplers, valid_samplers, models, optimizers, schedulers)):
            fold_model.to(device)
            fold_model.train()

            file_name = f"model_{fold_model._get_name()}{fold_model.uid}_"
            print(f"Epoch {epoch+1}\tFold: {fold + 1}\t Model: {file_name}")
            print("---------------------------------------------------------------------------")
            
            # Data Loader Initialization
            train_loader = DataLoader(dataset, batch_size = BATCH_SIZE, sampler=train_sampler)
            valid_loader = DataLoader(dataset, batch_size = BATCH_SIZE, sampler=valid_sampler)

            # Training Each Fold Model
            train_loss, train_acc, train_adc = train(epoch, fold_model, train_loader, loss_fn, fold_optim, NUM_EPOCHS, device, method)
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            train_adcs.append(train_adc)

            # Validating Each Fold Model
            val_loss, val_acc, val_adc = validate(epoch, fold_model, valid_loader, loss_fn, fold_optim, NUM_EPOCHS, device, method)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            val_adcs.append(val_adc)
            
            fold_scheduler.step(val_loss)

            fold_model = fold_model.cpu()
            del fold_model, fold_optim, fold_scheduler
            print("---------------------------------------------------------------------------")
            torch.cuda.empty_cache()

        train_loss = np.array(train_losses).mean()
        train_acc = np.array(train_accs).mean()
        train_adc = np.array(train_adcs).mean()
        # Average Training Results
        train_results['loss'].append(train_loss)
        train_results['acc'].append(train_acc)
        train_results['adc'].append(train_adc)
        print(f"Average Train Results for Fold Models\nTrain Loss: {train_loss:.3f}\tTrain Accuracy: {train_acc:.2f}%\tAverage Training Dice Score[ADC]: {train_adc:.2f}")
        val_loss = np.array(val_losses).mean()
        val_acc = np.array(val_accs).mean()
        val_adc = np.array(val_adcs).mean()
        # Average Validation Results
        val_results['loss'].append(val_loss)
        val_results['acc'].append(val_acc)
        val_results['adc'].append(val_adc)
        
        print(f"Average Validation Results for Fold Models\nValidation Loss: {val_loss:.3f}\tValidation Accuracy: {val_acc:.2f}%\tAverage Validation Dice Score[ADC]: {val_adc:.2f}")
        print("---------------------------------------------------------------------------")
        
        print(f"Training Combination Model model_{model_name}_")

        # Train Base Model
        loss, acc, adc = train(epoch, unet, loader, loss_fn, optim, NUM_EPOCHS, device, method)
        main_losses.append(loss)
        main_accs.append(acc)
        main_adcs.append(adc)
        
        if epoch % 50 == 0:
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            save_checkpoint(epoch, unet, optim, None, metrics, checkpoint_path)
        
        if val_loss < best_loss:
            best_loss = val_loss
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            # Save model by best loss
            save_checkpoint(epoch, unet, optim, 'loss', metrics, checkpoint_path)
            best_models['loss'] = epoch
            
        elif val_acc > best_acc:
            best_acc = val_acc
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            # Save model by best accuracy
            save_checkpoint(epoch, unet, optim, 'accuracy', metrics, checkpoint_path)
            best_models['accuracy'] = epoch
            
        elif val_adc > best_adc:
            best_adc = val_adc
            metrics = get_metrics(train_loss, train_acc, val_loss, val_acc)
            save_checkpoint(epoch, unet, optim, 'adc', metrics, checkpoint_path)
            best_models['adc'] = epoch

        print("---------------------------------------------------------------------------")

        # Plot main model metrics
        plot_singlemodel_performance(
            main_losses, main_accs, main_adcs, f"{model_name}_{NUM_EPOCHS}_main_metrics.png", files_path
        )

        # Plot average metrics for 100 epochs
        plot_performance(train_results, val_results, files_path, f"{K_FOLDS}_{model_name}_{NUM_EPOCHS}")
        
        # Remove all other saved models
        keep_best_models(model_name, best_models, checkpoint_path)

        torch.cuda.empty_cache()

def main(dataset_path, checkpoint_path, files_path, args, transforms=None):
    # Print the arguments
    print_args(args)

    method = 'basic'

    # Set the device to GPU if available, else CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device Type:', device)

    # Loss Function
    loss = UnifiedFocalLoss(delta=0.6, gamma=0.7, lmbda=0.5)
    def loss_fn(logits, masks):
        return loss(logits, masks)

    if args.training_type == 'k_fold':
        print("Starting K-Fold Training...")

        if args.folds <= 0:
            raise ValueError("Number of folds must be greater than 0")
        if not args.folds:
            raise ValueError("Please provide the number of folds for K-Fold training")

        # Data set initialization
        dataset = SegTrainDataset(os.path.join(dataset_path, 'train'), transforms=transforms)
        print(f"Train Dataset Size: {len(dataset)}")
    
        # K-Fold Training
        k_fold_training(
            dataset,
            args.folds,
            args.batch_size,
            args.lr,
            args.epochs,
            device,
            loss_fn,
            method, 
            checkpoint_path,
            files_path
        )
    elif args.training_type == 'normal':
        print("Starting Normal Training...")

        # Data set initialization
        train_dataset = SegTrainDataset(os.path.join(dataset_path, 'train'), transforms=transforms)
        valid_dataset = SegTrainDataset(os.path.join(dataset_path, 'valid'), transforms=transforms)

        print(f"Train Dataset Size: {len(train_dataset)}")
        print(f"Validation Dataset Size: {len(valid_dataset)}")

        # Normal Training
        normal_training(
            train_dataset,
            valid_dataset,
            args.epochs,
            args.batch_size,
            args.lr,
            device,
            loss_fn,
            method,
            checkpoint_path,
            files_path  
        )

# Code
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, help="Path to the dataset", required=False, default="./dataset/")
    parser.add_argument("--epochs", type=int, help="Number of epochs to run", required=True)
    parser.add_argument("--batch_size", type=int, help="The batch size used while training", required=True)
    parser.add_argument("--lr", type=float, help="Learning rate for the model", required=False, default=1e-4)
    parser.add_argument("--training_type", type=str, help="Type of training to run: normal or k_fold", required=False, default='normal')
    parser.add_argument("--folds", type=int, help="Number of fold to split the dataset on", required=False)
    parser.add_argument("--seed", type=int, help="Seed for reproducability", required=False, default=42)

    args = parser.parse_args()

    # Set the seed for reproducibility
    seed = int(args.seed)
    os.environ['PYTHONSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Paths for dataset, checkpoints, files, results, and predictions
    checkpoint_path = "./checkpoints/"
    files_path = "./files/"

    # Create directories if they do not exist
    create_dir(checkpoint_path)
    create_dir(files_path)

    # Dataset path
    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path {dataset_path} does not exist. Please provide a valid dataset path.")
    
    transforms = T.Compose([
        T.ToPILImage(),
        T.Resize((512, 512)),
    ])

    if args.epochs and args.batch_size and args.lr:
        main(dataset_path, checkpoint_path, files_path, args, transforms=transforms)
    else:
        print("Please provide all the required arguments")
        parser.print_help()


# python train.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/dataset --epochs 10 --batch_size 4 --lr 1e-4 --training_type normal

# python train.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/cresent_ds --epochs 200 --batch_size 8 --lr 2e-4 --training_type k_fold --folds 5

# python train.py --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/cresent_v2 --epochs 250 --batch_size 8 --lr 2e-4 --training_type k_fold --folds 5