import os
import cv2
import torch
import shutil
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from skimage import filters
from resources.Dataset import SegTrainDataset

# Model saving, loading and keeping best models
def keep_best_models(model_name, best_models, checkpoint_path='checkpoints/'):
    model_path = os.path.join(checkpoint_path, model_name)
    for key, val in best_models.items():
        for cp in os.listdir(model_path):
            if key in cp and str(val) not in cp:
                os.remove(os.path.join(model_path, cp))

def save_checkpoint(epoch, model, optim, val=None, metrics = None, checkpoint_path='checkpoints/'):
    file_dir = checkpoint_path + f"{model._get_name()}{model.uid}/"
    if not os.path.exists(file_dir):
        create_dir(file_dir)    
    file_path = file_dir + f"best_model_by_{val}_{epoch}.pth" if val else file_dir + f"model_at_{epoch}.pth"
    
    if metrics:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optim.state_dict(),
            'metrics': metrics
        }, file_path)
    else:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optim.state_dict(),
        }, file_path)
    if val:
        print(f"Saved model at {file_path} at {epoch} according to best {val}.")
    else:
        print(f"Saved model at {file_path} at {epoch}.")

def load_checkpoint(model, optimizer, params):
    file_path = params['path'] + f"model_by_{params['val']}_{params['epoch']}.pth" if params['val'] else params['path'] + f"model_at_{params['epoch']}.pth"
    checkpoint = torch.load(file_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from {file_path}")
    if checkpoint['metrics']:
        metrics = checkpoint['metrics']
        return model, optimizer, metrics
    else:
        return model, optimizer
    
def load_checkpoint_from_uid(model, optimizer, uid, epoch, val=None, checkpoint_path='checkpoints/'):
    file_path = os.path.join(checkpoint_path, f"{model._get_name()}{uid}/")
    file_path += f"best_model_by_{val}_{epoch}.pth" if val else f"model_at_{epoch}.pth"
    checkpoint = torch.load(file_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from {file_path}")
    model.uid = uid
    epoch = checkpoint['epoch']
    if checkpoint['metrics']:
        metrics = checkpoint['metrics']
        return model, optimizer, metrics
    else:
        return model, optimizer, None

# Metrics saving, loading and plotting
def load_metrics(model, epoch, val=None, checkpoint_path='checkpoints/'):
    file_path = checkpoint_path + f"{model._get_name()}{model.uid}/"
    file_path += f"model_by_{val}_{epoch}.pth" if val else f"model_at_{epoch}.pth"
    checkpoint = torch.load(file_path)
    metrics = checkpoint['metrics']
    return metrics

def plot_singlemodel_performance(main_losses, main_accs, main_adcs, plot_name, files_path):
    # Plot main model metrics
    fig, ax = plt.subplots(3, 1, figsize=(15, 5))
    ax[0].plot(main_losses, label='Loss')
    ax[0].set_title('Main Model Loss')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].legend()
    ax[1].plot(main_accs, label='Accuracy')
    ax[1].set_title('Main Model Accuracy')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Accuracy')
    ax[1].legend()
    ax[2].plot(main_adcs, label='Average Dice Score[ADC]')
    ax[2].set_title('Main Model ADC')
    ax[2].set_xlabel('Epoch')
    ax[2].set_ylabel('ADC')
    ax[2].legend()
    plt.savefig(os.path.join(files_path, f"{plot_name}"))

def plot_performance(td, vd, file_path, file_name):
    if not td.keys() == vd.keys():
        raise KeyError(f"Keys Mismatch")
        
    keys = list(td.keys())
    fig, ax = plt.subplots(len(keys), 2, figsize=(20, 6))

    for idx, key in enumerate(keys):
        ax[idx, 0].plot(range(1, len(td[key]) + 1), td[key], label='Training')
        ax[idx, 0].set_title(f'Training {key.title()}')
        ax[idx, 0].set_xlabel('Epoch')
        ax[idx, 0].set_ylabel(key.title())
        ax[idx, 0].legend()

        ax[idx, 1].plot(range(1, len(vd[key]) + 1), vd[key], label='Validation', color='orange')
        ax[idx, 1].set_title(f'Validation {key.title()}')
        ax[idx, 1].set_xlabel('Epoch')
        ax[idx, 1].set_ylabel(key.title())
        ax[idx, 1].legend()
    
    plt.savefig(os.path.join(file_path,(file_name + '.png')))
    plt.tight_layout()
    plt.show()
    
def get_metrics(train_loss, train_acc, val_loss, val_acc):
    metrics = {
        'train': {
            'loss': train_loss,
            'acc': train_acc
        },
        'val': {
            'loss': val_loss,
            'acc': val_acc
        }
    }
    return metrics

# Data visualization
def get_mem_info():
    print(f'''
        Memory allocated: {(torch.cuda.memory_allocated() / 1e6):.3f} MBs
        Maximum Memory Aloocated: {(torch.cuda.max_memory_allocated() / 1e6):.3f} MBs
        Memory Reserved: {(torch.cuda.memory_reserved() / 1e6):.3f} MBs
        Maximum Memory Reserved: {(torch.cuda.max_memory_reserved() / 1e6):.3f} MBs
    ''')
    
def visualize(dataset, method, save_path, set_type = 'Test', dataset_path="./dataset/", top=1.0):
    if save_path.split('/')[-1][-8:] != dataset.uid or set_type.lower() != '_'.join(save_path.split('/')[-1].split('_')[:-1]):
        raise Exception("Incorrect UID or dataset type given")
    
    image_files = sorted(os.listdir(os.path.join(dataset_path, set_type.lower(), "images")))
    pred_files = sorted(os.listdir(save_path))
    if image_files != pred_files:
        raise ValueError("Number of images and predictions do not match")
        
    for idx, file in enumerate(image_files):
        image = cv2.imread(os.path.join(dataset_path, set_type.lower(), "images", file), cv2.IMREAD_COLOR)
        image = cv2.resize(image, (dataset.WIDTH, dataset.HEIGHT), interpolation = cv2.INTER_AREA)
        mask = cv2.imread(os.path.join(dataset_path, set_type.lower(), "masks", file), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (dataset.WIDTH, dataset.HEIGHT), interpolation = cv2.INTER_AREA)
        pred = cv2.imread(os.path.join(save_path, file), cv2.IMREAD_GRAYSCALE)
        pred = cv2.resize(pred, (dataset.WIDTH, dataset.HEIGHT), interpolation = cv2.INTER_AREA)
        
        fig, ax = plt.subplots(1, 3, figsize=(10, 5))
        fig.suptitle(file)
        fig.tight_layout()
        fig.subplots_adjust(top=top)
        ax[0].set_title("Image")
        ax[0].imshow(image)
        ax[1].set_title("Mask")
        ax[1].imshow(mask, cmap='gray')
        ax[2].set_title("Prediction")
        ax[2].imshow(pred, cmap='gray')

# Saving predictions
def save_logit(logit, name, dataset, predictions_path, set_type=''):
    path = os.path.join(predictions_path, f"{set_type.lower()}_{dataset.uid}")
    resize_dims = tuple(int(x) for x in name.split('.')[0].split('_')[-2:])

    logit = logit.cpu().detach().numpy()
    logit = logit * 255
    logit = logit.astype(np.uint8)
    logit = logit.reshape(logit.shape[2], logit.shape[3])
    logit = cv2.resize(logit, resize_dims, interpolation=cv2.INTER_AREA)

    
    if not os.path.exists(path):
        create_dir(path)
        
    cv2.imwrite(os.path.join(path, name), logit)
    return path

# Metrics calculation
def calculate_ss(true_y, pred_y):
    # Calculate true positives, false positives, true negatives, false negatives
    tp = np.sum((true_y == 1) & (pred_y == 1))
    tn = np.sum((true_y == 0) & (pred_y == 0))
    fp = np.sum((true_y == 0) & (pred_y == 1))
    fn = np.sum((true_y == 1) & (pred_y == 0))
    
    return tp, tn, fp, fn

def calculate_metrics(true_y, pred_y):
    if all([type(true_y) == torch.Tensor, type(pred_y) == torch.Tensor]):
        true_y = true_y.view(-1).long().cpu().detach().numpy()
        pred_y = pred_y.view(-1).long().cpu().detach().numpy()
    elif all([type(true_y) != torch.Tensor, type(pred_y) != torch.Tensor]):
        true_y = true_y.flatten()
        pred_y = pred_y.flatten()

    tp, tn, fp, fn = calculate_ss(true_y, pred_y)
    # Calculate accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    # Calculate precision
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    # Calculate recall
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0
    # Calculate F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    # Calculate Jaccard index (IoU)
    jaccard = tp / (tp + fp + fn) if (tp + fp + fn) != 0 else 0
    return accuracy, precision, recall, f1, jaccard

def calc_dice(true_y, pred_y, epsilon = 1):
    if all([type(true_y) == torch.Tensor and type(pred_y) == torch.Tensor]):
        if not true_y.size(0) == pred_y.size(0) and not true_y.ndims == pred_y.ndims:
           raise ValueError(f"Incorrect Input size or shape {true_y.shape} and {pred_y.shape}")
    
        true_y = true_y.contiguous().view(-1)
        pred_y = pred_y.contiguous().view(-1)
        
        intersection = torch.sum(pred_y * true_y).detach().cpu().numpy()
        union = torch.sum(pred_y + true_y).detach().cpu().numpy()
    elif all([type(true_y) != torch.Tensor and type(pred_y) != torch.Tensor]):
        true_y = true_y.flatten()
        pred_y = pred_y.flatten()
        
        intersection = np.sum(true_y * pred_y)
        union = np.sum(true_y) + np.sum(pred_y)

    return ((2 * intersection) + epsilon) / (union + epsilon)

# File operations
def clear_dir(path, uid=None):
    if uid:
        for file in os.listdir(path):
            if uid in file:
                file_path = os.path.join(path, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                shutil.rmtree(file_path)
    else:
        for file in os.listdir(path):
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                if os.path.isfile(file_path):
                    os.remove(file_path)
                shutil.rmtree(file_path)
                
def create_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# Get predictions
def get_pred(logits, method='basic', threshold = None):
    if threshold:
        return (logits > threshold)
    else:
        if method == 'basic':
            threshold = 0.5
            if type(logits) == torch.Tensor:
                return (logits > threshold).long()
            else:
                return (logits > threshold).astype(np.int32)
        elif method == 'li':
            pred = []
            for logit in logits:
                threshold = filters.threshold_li(logit.detach().cpu().numpy())
                pred.append((logit > threshold).long())
            return torch.stack(pred)

# Reset trainable parameters and clear variables
def reset_weights(m):
    for layer in m.children():
        if hasattr(layer, 'reset_parameters'):
            print(f'Reset trainable parameters of layer = {layer}')
            layer.reset_parameters()
            
def clear_variables(*args):
    for arg in args:
        del arg

def print_args(args):
    print("Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")

def generate_overlays(path):
    create_dir(os.path.join(path, 'overlays'))
    if len(os.listdir(os.path.join(path, 'images'))) != len(os.listdir(os.path.join(path, 'predictions'))):
        print("Images and predictions count mismatch. Skipping overlay generation...")
        return
    
    create_dir(os.path.join(path, 'overlays'))
    image_list = os.listdir(os.path.join(path, 'images'))
    try:
        for file in image_list:
            image = cv2.imread(os.path.join(path, 'images', file), cv2.IMREAD_COLOR)
            pred = cv2.imread(os.path.join(path, 'predictions', file), cv2.IMREAD_GRAYSCALE)
            if image.shape[:2] != pred.shape[:2]:
                # If the shapes do not match, skip this file
                print(f"Image and prediction shape mismatch for {file}. Skipping...")
                continue

            overlay = create_overlay(image, pred)
            cv2.imwrite(os.path.join(path, 'overlays', file), overlay)
        print(f"Overlays generated at {os.path.join(path, 'overlays')}")

    except Exception as e:
        print(f"Error generating overlays: {e}")

def create_overlay(image, mask, alpha=0.5):
    """
    Create an overlay of the mask on the image.
    """

    # Ensure mask is binary (0 or 255)
    if mask.max() > 1:
        mask_bin = (mask > 127).astype(np.uint8)
    else:
        mask_bin = mask.astype(np.uint8)

    # Create a red mask
    red_mask = np.zeros_like(image)
    red_mask[..., 2] = 255  # OpenCV uses BGR, so channel 2 is red

    # Apply the binary mask to the red mask
    red_mask = cv2.bitwise_and(red_mask, red_mask, mask=mask_bin)

    # Overlay the red mask on the image
    overlay = cv2.addWeighted(image, 1 - alpha, red_mask, alpha, 0)
    return overlay

def download_feature_files(gc, folder_id, save_path, csv_path):
    df = pd.read_csv(csv_path)
    item_names = df['Item Name'].str.strip().tolist()
    items = gc.listItem(folder_id)

    for item in items:
        item_name = item['name'].strip()
        if item_name in item_names:
            files = gc.listFile(item['_id'])
            for file in files:
                if file['name'].startswith('arteriesarterioles') and file['name'].endswith('.xlsx'):
                    create_dir(os.path.join(save_path, item_name))
                    file_path = os.path.join(save_path, item_name, file['name'])
                    gc.downloadFile(file['_id'], file_path)