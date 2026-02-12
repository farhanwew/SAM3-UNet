"""
Training script for Pothole Segmentation using SAM3-UNet
Features:
- Stratified train/val split based on mask coverage
- Dice Loss (directly optimizes competition metric)
- Mixed Precision Training (FP16) for faster training
- Learning Rate Warmup for stable training
- Early Stopping to prevent overfitting
- Saves best model based on validation Dice score
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
# Updated autocast/GradScaler import for newer PyTorch versions
try:
    from torch.amp.autocast_mode import autocast
    from torch.amp.grad_scaler import GradScaler
    USE_NEW_AMP = True
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
    USE_NEW_AMP = False
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from SAM3UNet import SAM3UNet


def get_autocast_context():
    """Get the appropriate autocast context based on PyTorch version."""
    if USE_NEW_AMP:
        return autocast(device_type='cuda')
    else:
        return autocast()


def get_grad_scaler():
    """Get the appropriate GradScaler based on PyTorch version."""
    if USE_NEW_AMP:
        return GradScaler(device='cuda')
    else:
        return GradScaler()


parser = argparse.ArgumentParser("SAM3-UNet Pothole Training")
parser.add_argument("--sam3_path", type=str, required=True, 
                    help="path to the sam3 pretrained pth")
parser.add_argument("--data_root", type=str, required=True, 
                    help="path to the dataset root (contains train/images and train/mask)")
parser.add_argument('--save_path', type=str, required=True,
                    help="path to store the checkpoint")
# Updated hyperparameters with recommendations
parser.add_argument("--epoch", type=int, default=50, 
                    help="training epochs (increased for small dataset)")
parser.add_argument("--lr", type=float, default=0.0002, help="learning rate")
parser.add_argument("--batch_size", default=8, type=int,
                    help="batch size (increased for more stable gradients)")
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--val_split", type=float, default=0.15, 
                    help="validation split ratio (reduced to keep more training data)")
parser.add_argument("--seed", type=int, default=42, help="random seed")
parser.add_argument("--num_workers", type=int, default=4, help="number of data loader workers")
parser.add_argument("--img_size", type=int, default=512, 
                    help="input image size (increased for better detail)")
# New arguments for improvements
parser.add_argument("--warmup_epochs", type=int, default=3, 
                    help="number of warmup epochs")
parser.add_argument("--early_stopping_patience", type=int, default=15, 
                    help="epochs to wait before early stopping")
parser.add_argument("--use_amp", action="store_true", default=True,
                    help="use automatic mixed precision training")
parser.add_argument("--threshold", type=float, default=0.5,
                    help="threshold for dice coefficient calculation")
parser.add_argument("--loss_type", type=str, default="combined", choices=["dice", "bce", "combined"],
                    help="loss function: dice, bce, or combined (recommended)")
parser.add_argument("--grad_clip", type=float, default=1.0,
                    help="gradient clipping max norm (0 to disable)")
args = parser.parse_args()


def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ==================== Dataset Classes ====================

class ToTensor(object):
    def __call__(self, data):
        image, label = data['image'], data['label']
        return {'image': TF.to_tensor(image), 'label': TF.to_tensor(label)}


class Resize(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        image, label = data['image'], data['label']
        return {
            'image': TF.resize(image, self.size),
            'label': TF.resize(label, self.size, interpolation=InterpolationMode.NEAREST)
        }


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']
        if random.random() < self.p:
            return {'image': TF.hflip(image), 'label': TF.hflip(label)}
        return {'image': image, 'label': label}


class RandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']
        if random.random() < self.p:
            return {'image': TF.vflip(image), 'label': TF.vflip(label)}
        return {'image': image, 'label': label}


class RandomRotation(object):
    def __init__(self, degrees=15):
        self.degrees = degrees

    def __call__(self, data):
        image, label = data['image'], data['label']
        angle = random.uniform(-self.degrees, self.degrees)
        return {
            'image': TF.rotate(image, angle),
            'label': TF.rotate(label, angle, interpolation=InterpolationMode.NEAREST)
        }


class ColorJitter(object):
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, data):
        image, label = data['image'], data['label']
        # Only apply to image, not label
        if self.brightness > 0:
            factor = random.uniform(1 - self.brightness, 1 + self.brightness)
            image = TF.adjust_brightness(image, factor)
        if self.contrast > 0:
            factor = random.uniform(1 - self.contrast, 1 + self.contrast)
            image = TF.adjust_contrast(image, factor)
        if self.saturation > 0:
            factor = random.uniform(1 - self.saturation, 1 + self.saturation)
            image = TF.adjust_saturation(image, factor)
        return {'image': image, 'label': label}


class Normalize(object):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image = TF.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}


class PotholeDataset(Dataset):
    """
    Dataset for pothole segmentation.
    Handles different naming conventions between images and masks.
    """
    def __init__(self, image_paths, mask_paths, size, mode='train'):
        self.images = image_paths
        self.masks = mask_paths
        self.size = size
        self.mode = mode
        
        if mode == 'train':
            self.transform = transforms.Compose([
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                RandomRotation(degrees=15),
                ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.masks[idx])
        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')


# ==================== Loss Functions ====================

def dice_loss(pred, target, smooth=1e-6):
    """
    Dice Loss - directly optimizes the competition metric (Dice Coefficient)
    
    Dice Loss = 1 - Dice Coefficient
    
    Args:
        pred: Model predictions (logits, before sigmoid)
        target: Ground truth masks
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice loss value (lower is better)
    """
    pred = torch.sigmoid(pred)
    
    # Flatten spatial dimensions
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    
    dice = (2. * intersection + smooth) / (union + smooth)
    
    return (1 - dice).mean()


def bce_loss(pred, target):
    """
    Binary Cross Entropy Loss with logits.
    Helps with gradient flow especially in early training.
    """
    return F.binary_cross_entropy_with_logits(pred, target)

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """
    Focal Loss - untuk mengatasi ketidakseimbangan kelas.
    Args:
        pred: Model predictions (logits, sebelum sigmoid)
        target: Ground truth masks
        alpha: Weighting factor (default 0.25)
        gamma: Focusing parameter (default 2.0)
    """
    BCE_loss = F.binary_cross_entropy_with_logits(pred, target, reduce='none')
    pt = torch.exp(-BCE_loss)
    F_loss = alpha * (1-pt)**gamma * BCE_loss
    return F_loss.mean()

def combined_loss(pred, target, dice_weight=0.5, bce_weight=0.5, smooth=1e-6):
    """
    Combined Dice + BCE Loss.
    Often performs better than Dice alone as BCE provides better gradients.
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks
        dice_weight: Weight for Dice loss component
        bce_weight: Weight for BCE loss component
    """
    d_loss = dice_loss(pred, target, smooth)
    b_loss = bce_loss(pred, target)
    return dice_weight * d_loss + bce_weight * b_loss

def combined_focal_loss(pred, target, dice_weight=0.5, focal_weight=0.5, smooth=1e-6, alpha=0.25, gamma=2.0):
    d_loss = dice_loss(pred, target, smooth)
    f_loss = focal_loss(pred, target, alpha, gamma)
    return dice_weight * d_loss + focal_weight * f_loss


def get_loss_function(loss_type):
    """Get loss function based on type string."""
    if loss_type == "dice":
        return dice_loss
    elif loss_type == "bce":
        return bce_loss
    elif loss_type == "combined":
        return combined_loss
    elif loss_type == "focal":
        return focal_loss
    elif loss_type == "combined_focal":
        return combined_focal_loss
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def dice_coefficient(pred, target, threshold=0.5, smooth=1e-6):
    """
    Calculate Dice Coefficient (competition metric) - for evaluation
    Uses thresholding for binary prediction
    """
    pred = torch.sigmoid(pred)
    pred_binary = (pred > threshold).float()
    
    intersection = (pred_binary * target).sum(dim=(2, 3))
    union = pred_binary.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()


# ==================== Learning Rate Schedulers ====================

def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, min_lr=1e-7):
    """
    Learning rate scheduler with linear warmup followed by cosine annealing.
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            # Linear warmup
            return (epoch + 1) / warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return max(min_lr / optimizer.defaults['lr'], 
                      0.5 * (1 + np.cos(np.pi * progress)))
    
    return LambdaLR(optimizer, lr_lambda)


# ==================== Early Stopping ====================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    def __init__(self, patience=10, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        
        return self.early_stop


# ==================== Stratified Sampling ====================

def compute_mask_coverage(mask_path):
    """
    Compute the percentage of positive pixels in the mask.
    Used for stratified sampling.
    """
    with open(mask_path, 'rb') as f:
        mask = Image.open(f).convert('L')
    mask_array = np.array(mask)
    # Normalize to [0, 1]
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    coverage = mask_array.mean()
    return coverage


def get_stratified_split(image_paths, mask_paths, val_split=0.2, n_bins=5, seed=42):
    """
    Split data into train/val using stratified sampling based on mask coverage.
    """
    # Compute coverage for each mask
    coverages = []
    for mask_path in tqdm(mask_paths, desc="Computing mask coverage"):
        coverage = compute_mask_coverage(mask_path)
        coverages.append(coverage)
    
    coverages = np.array(coverages)
    
    # Bin coverages for stratification
    # Use quantile-based binning
    bins = np.percentile(coverages, np.linspace(0, 100, n_bins + 1))
    bins[-1] += 0.001  # Include max value
    bin_indices = np.digitize(coverages, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    # Perform stratified split
    indices = np.arange(len(image_paths))
    train_idx, val_idx = train_test_split(
        indices, 
        test_size=val_split, 
        stratify=bin_indices, 
        random_state=seed
    )
    
    train_images = [image_paths[i] for i in train_idx]
    train_masks = [mask_paths[i] for i in train_idx]
    val_images = [image_paths[i] for i in val_idx]
    val_masks = [mask_paths[i] for i in val_idx]
    
    # Print distribution
    print(f"\nStratified Split Summary:")
    print(f"  Train: {len(train_images)} samples")
    print(f"  Val:   {len(val_images)} samples")
    
    train_coverages = coverages[train_idx]
    val_coverages = coverages[val_idx]
    print(f"\n  Train coverage - Mean: {train_coverages.mean():.4f}, Std: {train_coverages.std():.4f}")
    print(f"  Val coverage   - Mean: {val_coverages.mean():.4f}, Std: {val_coverages.std():.4f}")
    
    return train_images, train_masks, val_images, val_masks


def load_dataset_paths(data_root):
    """
    Load image and mask paths, handling different naming conventions.
    train_XXX.jpg -> mask_XXX.png
    """
    train_img_dir = os.path.join(data_root, 'train', 'images')
    train_mask_dir = os.path.join(data_root, 'train', 'mask')
    
    image_files = sorted([f for f in os.listdir(train_img_dir) 
                          if f.endswith('.jpg') or f.endswith('.png')])
    
    image_paths = []
    mask_paths = []
    
    for img_file in image_files:
        # Extract number from image filename (train_XXX.jpg)
        num = img_file.replace('train_', '').replace('.jpg', '').replace('.png', '')
        mask_file = f'mask_{num}.png'
        
        img_path = os.path.join(train_img_dir, img_file)
        mask_path = os.path.join(train_mask_dir, mask_file)
        
        if os.path.exists(mask_path):
            image_paths.append(img_path)
            mask_paths.append(mask_path)
        else:
            print(f"Warning: Mask not found for {img_file}")
    
    print(f"Found {len(image_paths)} image-mask pairs")
    return image_paths, mask_paths


# ==================== Validation ====================

def validate(model, val_loader, device, criterion, use_amp=True, threshold=0.5):
    """
    Validate model and compute Dice coefficient
    """
    model.eval()
    total_dice = 0.0
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            masks = batch['label'].to(device)
            
            if use_amp:
                with get_autocast_context():
                    preds = model(images)
                    loss = criterion(preds, masks)
            else:
                preds = model(images)
                loss = criterion(preds, masks)
            
            dice = dice_coefficient(preds, masks, threshold=threshold)
            
            total_loss += loss.item()
            total_dice += dice.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    
    model.train()
    return avg_loss, avg_dice


# ==================== Main Training ====================

def main(args):
    # Set seed
    seed_torch(args.seed)
    
    # Print configuration
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"  Epochs: {args.epoch}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Image Size: {args.img_size}")
    print(f"  Val Split: {args.val_split}")
    print(f"  Warmup Epochs: {args.warmup_epochs}")
    print(f"  Early Stopping Patience: {args.early_stopping_patience}")
    print(f"  Mixed Precision (AMP): {args.use_amp}")
    print(f"  Loss Function: {args.loss_type}")
    print(f"  Gradient Clipping: {args.grad_clip if args.grad_clip > 0 else 'Disabled'}")
    print("=" * 60)
    
    # Load dataset paths
    print("\nLoading dataset paths...")
    image_paths, mask_paths = load_dataset_paths(args.data_root)
    
    # Stratified split
    print("\nPerforming stratified train/val split...")
    train_images, train_masks, val_images, val_masks = get_stratified_split(
        image_paths, mask_paths, 
        val_split=args.val_split, 
        seed=args.seed
    )
    
    # Create datasets
    train_dataset = PotholeDataset(train_images, train_masks, args.img_size, mode='train')
    val_dataset = PotholeDataset(val_images, val_masks, args.img_size, mode='val')
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Model
    print("\nLoading SAM3-UNet model...")
    model = SAM3UNet(args.sam3_path, args.img_size)
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = opt.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    
    # Scheduler with warmup
    scheduler = get_warmup_cosine_scheduler(
        optimizer, 
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epoch
    )
    
    # Mixed precision scaler
    scaler = get_grad_scaler() if args.use_amp else None
    
    # Loss function
    criterion = get_loss_function(args.loss_type)
    print(f"\nUsing loss function: {args.loss_type}")
    
    # Early stopping
    early_stopping = EarlyStopping(patience=args.early_stopping_patience)
    
    # Create save directory
    os.makedirs(args.save_path, exist_ok=True)
    
    # Training loop
    best_dice = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'train_dice': [], 'val_loss': [], 'val_dice': [], 'lr': []}
    
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    for epoch in range(args.epoch):
        model.train()
        epoch_loss = 0.0
        epoch_dice = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epoch}")
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['label'].to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision training
            if args.use_amp:
                with get_autocast_context():
                    preds = model(images)
                    loss = criterion(preds, masks)
                
                scaler.scale(loss).backward()
                # Gradient clipping
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(images)
                loss = criterion(preds, masks)
                loss.backward()
                # Gradient clipping
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            
            # Compute training dice
            with torch.no_grad():
                dice = dice_coefficient(preds, masks, threshold=args.threshold)
            
            epoch_loss += loss.item()
            epoch_dice += dice.item()
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice.item():.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        scheduler.step()
        
        # Compute epoch averages
        avg_train_loss = epoch_loss / num_batches
        avg_train_dice = epoch_dice / num_batches
        
        # Validation
        val_loss, val_dice = validate(model, val_loader, device, criterion, args.use_amp, args.threshold)
        
        # Record history
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_loss)
        history['train_dice'].append(avg_train_dice)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['lr'].append(current_lr)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{args.epoch} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Dice: {avg_train_dice:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}, Val Dice:   {val_dice:.4f}")
        print(f"  LR: {current_lr:.2e}")
        
        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(args.save_path, 'best_model.pth'))
            print(f"  [NEW BEST] Val Dice: {val_dice:.4f}")
        
        # Save periodic checkpoints
        if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epoch:
            ckpt_path = os.path.join(args.save_path, f'SAM3-UNet-epoch{epoch+1}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f"  [Checkpoint saved]: {ckpt_path}")
        
        # Early stopping check
        if early_stopping(val_dice):
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"No improvement in validation Dice for {args.early_stopping_patience} epochs")
            break
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best Val Dice: {best_dice:.4f} at Epoch {best_epoch}")
    print("=" * 60)
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(args.save_path, 'final_model.pth'))
    
    # Save training info and history
    with open(os.path.join(args.save_path, 'training_info.txt'), 'w') as f:
        f.write(f"Best Val Dice: {best_dice:.4f}\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Total Epochs Run: {epoch+1}\n")
        f.write(f"Max Epochs: {args.epoch}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Image Size: {args.img_size}\n")
        f.write(f"Val Split: {args.val_split}\n")
        f.write(f"Train Samples: {len(train_images)}\n")
        f.write(f"Val Samples: {len(val_images)}\n")
        f.write(f"Warmup Epochs: {args.warmup_epochs}\n")
        f.write(f"Early Stopping Patience: {args.early_stopping_patience}\n")
        f.write(f"Mixed Precision: {args.use_amp}\n")
    
    # Save history as CSV
    import csv
    with open(os.path.join(args.save_path, 'training_history.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_dice', 'val_loss', 'val_dice', 'lr'])
        for i in range(len(history['train_loss'])):
            writer.writerow([
                i+1, 
                history['train_loss'][i], 
                history['train_dice'][i],
                history['val_loss'][i],
                history['val_dice'][i],
                history['lr'][i]
            ])
    
    print(f"\nTraining history saved to: {os.path.join(args.save_path, 'training_history.csv')}")


if __name__ == "__main__":
    main(args)
