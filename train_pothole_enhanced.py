"""
Training script for Pothole Segmentation using SAM3-UNet (ENHANCED VERSION)
Features:
- ASPP (Atrous Spatial Pyramid Pooling) for multi-scale context
- Attention Gates for noise reduction in skip connections
- Stratified train/val split based on mask coverage
- Dice Loss (directly optimizes competition metric)
- Mixed Precision Training (FP16) for faster training
- Learning Rate Warmup for stable training
- Early Stopping to prevent overfitting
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

# IMPORTANT: Importing the ENHANCED version of SAM3UNet
from SAM3UNet_Enhanced import SAM3UNet


def get_autocast_context():
    if USE_NEW_AMP:
        return autocast(device_type='cuda')
    else:
        return autocast()


def get_grad_scaler():
    if USE_NEW_AMP:
        return GradScaler(device='cuda')
    else:
        return GradScaler()


parser = argparse.ArgumentParser("SAM3-UNet Pothole Training Enhanced")
parser.add_argument("--sam3_path", type=str, required=True, 
                    help="path to the sam3 pretrained pth")
parser.add_argument("--data_root", type=str, required=True, 
                    help="path to the dataset root (contains train/images and train/mask)")
parser.add_argument('--save_path', type=str, required=True,
                    help="path to store the checkpoint")
parser.add_argument("--epoch", type=int, default=50, 
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.0002, help="learning rate")
parser.add_argument("--batch_size", default=8, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--val_split", type=float, default=0.15)
parser.add_argument("--seed", type=int, default=42, help="random seed")
parser.add_argument("--num_workers", type=int, default=4, help="number of data loader workers")
parser.add_argument("--img_size", type=int, default=512, 
                    help="input image size")
parser.add_argument("--warmup_epochs", type=int, default=3)
parser.add_argument("--early_stopping_patience", type=int, default=15)
parser.add_argument("--use_amp", action="store_true", default=True)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--loss_type", type=str, default="combined", choices=["dice", "bce", "combined"])
parser.add_argument("--grad_clip", type=float, default=1.0)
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
    pred = torch.sigmoid(pred)
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2. * intersection + smooth) / (union + smooth)
    return (1 - dice).mean()


def bce_loss(pred, target):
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
    d_loss = dice_loss(pred, target, smooth)
    b_loss = bce_loss(pred, target)
    return dice_weight * d_loss + bce_weight * b_loss

def combined_focal_loss(pred, target, dice_weight=0.5, focal_weight=0.5, smooth=1e-6, alpha=0.25, gamma=2.0):
    d_loss = dice_loss(pred, target, smooth)
    f_loss = focal_loss(pred, target, alpha, gamma)
    return dice_weight * d_loss + focal_weight * f_loss


def get_loss_function(loss_type):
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
    pred = torch.sigmoid(pred)
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum(dim=(2, 3))
    union = pred_binary.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()


def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, min_lr=1e-7):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return max(min_lr / optimizer.defaults['lr'], 
                      0.5 * (1 + np.cos(np.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


class EarlyStopping:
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


def compute_mask_coverage(mask_path):
    with open(mask_path, 'rb') as f:
        mask = Image.open(f).convert('L')
    mask_array = np.array(mask)
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    return mask_array.mean()


def get_stratified_split(image_paths, mask_paths, val_split=0.2, n_bins=5, seed=42):
    coverages = []
    for mask_path in tqdm(mask_paths, desc="Computing mask coverage"):
        coverages.append(compute_mask_coverage(mask_path))
    coverages = np.array(coverages)
    bins = np.percentile(coverages, np.linspace(0, 100, n_bins + 1))
    bins[-1] += 0.001
    bin_indices = np.digitize(coverages, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    indices = np.arange(len(image_paths))
    train_idx, val_idx = train_test_split(indices, test_size=val_split, stratify=bin_indices, random_state=seed)
    return ([image_paths[i] for i in train_idx], [mask_paths[i] for i in train_idx], 
            [image_paths[i] for i in val_idx], [mask_paths[i] for i in val_idx])


def load_dataset_paths(data_root):
    train_img_dir = os.path.join(data_root, 'train', 'images')
    train_mask_dir = os.path.join(data_root, 'train', 'mask')
    image_files = sorted([f for f in os.listdir(train_img_dir) if f.endswith('.jpg') or f.endswith('.png')])
    image_paths, mask_paths = [], []
    for img_file in image_files:
        num = img_file.replace('train_', '').replace('.jpg', '').replace('.png', '')
        mask_path = os.path.join(train_mask_dir, f'mask_{num}.png')
        if os.path.exists(mask_path):
            image_paths.append(os.path.join(train_img_dir, img_file))
            mask_paths.append(mask_path)
    return image_paths, mask_paths


def validate(model, val_loader, device, criterion, use_amp=True, threshold=0.5):
    model.eval()
    total_dice, total_loss, num_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            images, masks = batch['image'].to(device), batch['label'].to(device)
            if use_amp:
                with get_autocast_context():
                    preds = model(images)
                    loss = criterion(preds, masks)
            else:
                preds = model(images)
                loss = criterion(preds, masks)
            total_loss += loss.item()
            total_dice += dice_coefficient(preds, masks, threshold=threshold).item()
            num_batches += 1
    model.train()
    return total_loss / num_batches, total_dice / num_batches


def main(args):
    seed_torch(args.seed)
    image_paths, mask_paths = load_dataset_paths(args.data_root)
    train_images, train_masks, val_images, val_masks = get_stratified_split(image_paths, mask_paths, val_split=args.val_split, seed=args.seed)
    train_dataset = PotholeDataset(train_images, train_masks, args.img_size, mode='train')
    val_dataset = PotholeDataset(val_images, val_masks, args.img_size, mode='val')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SAM3UNet(args.sam3_path, args.img_size).to(device)
    optimizer = opt.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epoch)
    scaler = get_grad_scaler() if args.use_amp else None
    criterion = get_loss_function(args.loss_type)
    early_stopping = EarlyStopping(patience=args.early_stopping_patience)
    os.makedirs(args.save_path, exist_ok=True)
    best_dice = 0.0

    for epoch in range(args.epoch):
        model.train()
        epoch_loss, epoch_dice, num_batches = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epoch}")
        for batch in pbar:
            images, masks = batch['image'].to(device), batch['label'].to(device)
            optimizer.zero_grad()
            if args.use_amp:
                with get_autocast_context():
                    preds = model(images)
                    loss = criterion(preds, masks)
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(images)
                loss = criterion(preds, masks)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            with torch.no_grad():
                dice = dice_coefficient(preds, masks, threshold=args.threshold)
            epoch_loss += loss.item()
            epoch_dice += dice.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{dice.item():.4f}'})
        
        scheduler.step()
        val_loss, val_dice = validate(model, val_loader, device, criterion, args.use_amp, args.threshold)
        print(f"Epoch {epoch+1} Summary: Train Loss: {epoch_loss/num_batches:.4f}, Val Dice: {val_dice:.4f}")
        
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), os.path.join(args.save_path, 'best_model.pth'))
            print(f"  [NEW BEST] Val Dice: {val_dice:.4f}")
        
        if early_stopping(val_dice):
            print(f"Early stopping at epoch {epoch+1}")
            break

    torch.save(model.state_dict(), os.path.join(args.save_path, 'final_model.pth'))


if __name__ == "__main__":
    main(args)
