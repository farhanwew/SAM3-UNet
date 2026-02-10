"""
Visualization script for Pothole Segmentation Results - MEMORY OPTIMIZED
Shows top 5 best and worst predictions based on Dice score

OPTIMIZED FOR COLAB:
- Processes images one at a time without storing in memory
- Only keeps dice scores, loads images again for visualization
- Clears GPU cache frequently
"""

import os
import argparse
import gc
import numpy as np
import torch
import torch.nn.functional as F
# Updated autocast import for newer PyTorch versions
try:
    from torch.amp.autocast_mode import autocast
    USE_NEW_AUTOCAST = True
except ImportError:
    from torch.cuda.amp import autocast
    USE_NEW_AUTOCAST = False
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from SAM3UNet import SAM3UNet


parser = argparse.ArgumentParser("Visualize Best/Worst Predictions - Memory Optimized")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to model checkpoint (.pth)")
parser.add_argument("--data_root", type=str, required=True,
                    help="path to dataset root (contains train/images and train/mask)")
parser.add_argument("--output_dir", type=str, default="./visualizations",
                    help="directory to save visualization results")
parser.add_argument("--img_size", type=int, default=512,
                    help="input image size")
parser.add_argument("--top_k", type=int, default=5,
                    help="number of best/worst samples to visualize")
parser.add_argument("--threshold", type=float, default=0.5,
                    help="threshold for binary prediction")
parser.add_argument("--use_tta", action="store_true",
                    help="use Test Time Augmentation")
parser.add_argument("--show", action="store_true",
                    help="display plots interactively")
args = parser.parse_args()


def get_autocast_context():
    """Get the appropriate autocast context based on PyTorch version."""
    if USE_NEW_AUTOCAST:
        return autocast(device_type='cuda')
    else:
        return autocast()


def load_image(path, size):
    """Load and preprocess image for inference."""
    img = Image.open(path).convert('RGB')
    img_resized = TF.resize(img, (size, size))
    img_tensor = TF.to_tensor(img_resized)
    img_tensor = TF.normalize(img_tensor, 
                               mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
    return img_tensor


def load_mask(path):
    """Load ground truth mask."""
    mask = Image.open(path).convert('L')
    mask_array = np.array(mask)
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    return mask_array


def predict_single(model, img_tensor, device, use_tta=False):
    """Run inference on single image with optional TTA."""
    with torch.no_grad():
        img = img_tensor.unsqueeze(0).to(device)
        
        if use_tta:
            preds = []
            
            with get_autocast_context():
                pred = torch.sigmoid(model(img))
            preds.append(pred)
            
            with get_autocast_context():
                pred_hflip = torch.sigmoid(model(TF.hflip(img)))
            preds.append(TF.hflip(pred_hflip))
            
            with get_autocast_context():
                pred_vflip = torch.sigmoid(model(TF.vflip(img)))
            preds.append(TF.vflip(pred_vflip))
            
            with get_autocast_context():
                pred_both = torch.sigmoid(model(TF.vflip(TF.hflip(img))))
            preds.append(TF.hflip(TF.vflip(pred_both)))
            
            pred_avg = torch.stack(preds).mean(dim=0)
            pred_mask = pred_avg.squeeze().cpu().numpy()
            
            # Clear intermediate tensors
            del preds, pred, pred_hflip, pred_vflip, pred_both, pred_avg
        else:
            with get_autocast_context():
                pred = model(img)
            pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
            del pred
        
        del img
    
    return pred_mask


def compute_dice(pred, target, threshold=0.5, smooth=1e-6):
    """Compute Dice coefficient."""
    pred_binary = (pred > threshold).astype(np.float32)
    target = target.astype(np.float32)
    
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice


def load_dataset_paths(data_root):
    """Load image and mask paths."""
    train_img_dir = os.path.join(data_root, 'train', 'images')
    train_mask_dir = os.path.join(data_root, 'train', 'mask')
    
    image_files = sorted([f for f in os.listdir(train_img_dir) 
                          if f.endswith('.jpg') or f.endswith('.png')])
    
    image_paths = []
    mask_paths = []
    
    for img_file in image_files:
        num = img_file.replace('train_', '').replace('.jpg', '').replace('.png', '')
        mask_file = f'mask_{num}.png'
        
        img_path = os.path.join(train_img_dir, img_file)
        mask_path = os.path.join(train_mask_dir, mask_file)
        
        if os.path.exists(mask_path):
            image_paths.append(img_path)
            mask_paths.append(mask_path)
    
    return image_paths, mask_paths


def create_visualization(img_path, mask_path, pred, dice_score, save_path, args):
    """Create and save visualization for a single sample."""
    # Load original image and mask fresh
    img = Image.open(img_path).convert('RGB')
    mask = load_mask(mask_path)
    
    # Resize prediction to match mask
    h, w = mask.shape
    pred_resized = np.array(
        Image.fromarray((pred * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0
    
    pred_binary = (pred_resized > args.threshold).astype(np.float32)
    
    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(img)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    # Ground truth - resize to match image
    img_array = np.array(img)
    img_h, img_w = img_array.shape[:2]
    
    # Resize mask and prediction to match image size
    mask_resized_for_display = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).resize((img_w, img_h), Image.NEAREST)
    ) / 255.0
    pred_resized_for_display = np.array(
        Image.fromarray((pred_resized * 255).astype(np.uint8)).resize((img_w, img_h), Image.BILINEAR)
    ) / 255.0
    
    axes[1].imshow(mask_resized_for_display, cmap='gray')
    axes[1].set_title('Ground Truth', fontsize=12)
    axes[1].axis('off')
    
    # Prediction
    pred_binary_display = (pred_resized_for_display > args.threshold).astype(np.float32)
    axes[2].imshow(pred_binary_display, cmap='gray')
    axes[2].set_title(f'Prediction (Dice: {dice_score:.4f})', fontsize=12)
    axes[2].axis('off')
    
    # Overlay
    overlay = img_array.copy().astype(np.float32)
    
    # Green for GT, Red for prediction
    gt_mask = mask_resized_for_display > 0.5
    pred_mask = pred_resized_for_display > args.threshold
    
    overlay[gt_mask, 1] = np.clip(overlay[gt_mask, 1] + 100, 0, 255)
    overlay[pred_mask, 0] = np.clip(overlay[pred_mask, 0] + 100, 0, 255)
    overlay = (0.5 * overlay + 0.5 * img_array).astype(np.uint8)
    
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay (Green=GT, Red=Pred)', fontsize=12)
    axes[3].axis('off')
    
    filename = os.path.basename(img_path)
    plt.suptitle(f'{filename}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_file = os.path.join(save_path, f'{os.path.splitext(filename)[0]}_dice{dice_score:.4f}.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Clear memory
    del img, mask, pred_resized, img_array, overlay, mask_resized_for_display, pred_resized_for_display
    gc.collect()
    
    return save_file


def main(args):
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    best_dir = os.path.join(args.output_dir, 'best')
    worst_dir = os.path.join(args.output_dir, 'worst')
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(worst_dir, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Clear checkpoint from memory
    del checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    
    # Load dataset paths
    print(f"\nLoading dataset from: {args.data_root}")
    image_paths, mask_paths = load_dataset_paths(args.data_root)
    print(f"Found {len(image_paths)} samples")
    
    # PHASE 1: Compute all Dice scores (memory efficient - only store scores)
    print(f"\nPhase 1: Computing Dice scores (TTA: {args.use_tta})...")
    dice_scores = []
    
    for idx, (img_path, mask_path) in enumerate(tqdm(zip(image_paths, mask_paths), total=len(image_paths))):
        try:
            # Load image tensor only
            img_tensor = load_image(img_path, args.img_size)
            mask_array = load_mask(mask_path)
            
            # Predict
            pred = predict_single(model, img_tensor, device, args.use_tta)
            
            # Resize prediction
            pred_resized = np.array(
                Image.fromarray((pred * 255).astype(np.uint8)).resize(
                    (mask_array.shape[1], mask_array.shape[0]), Image.BILINEAR
                )
            ) / 255.0
            
            # Compute Dice
            dice = compute_dice(pred_resized, mask_array, args.threshold)
            
            # Store only score and index
            dice_scores.append((idx, dice))
            
            # Aggressive memory cleanup every 10 images
            del img_tensor, mask_array, pred, pred_resized
            if idx % 10 == 0:
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"\nError processing {img_path}: {e}")
            dice_scores.append((idx, 0.0))
            continue
    
    print(f"\nProcessed {len(dice_scores)} samples")
    
    # Sort by Dice score
    dice_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get best and worst indices
    best_indices = [idx for idx, _ in dice_scores[:args.top_k]]
    worst_indices = [idx for idx, _ in dice_scores[-args.top_k:]]
    
    # Statistics
    all_dice = [d for _, d in dice_scores]
    print("\n" + "=" * 60)
    print("OVERALL STATISTICS")
    print("=" * 60)
    print(f"  Mean Dice:   {np.mean(all_dice):.4f}")
    print(f"  Std Dice:    {np.std(all_dice):.4f}")
    print(f"  Min Dice:    {np.min(all_dice):.4f}")
    print(f"  Max Dice:    {np.max(all_dice):.4f}")
    print(f"  Median Dice: {np.median(all_dice):.4f}")
    
    # Print best/worst
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} BEST PREDICTIONS")
    print("=" * 60)
    for i, (idx, dice) in enumerate(dice_scores[:args.top_k], 1):
        print(f"  {i}. {os.path.basename(image_paths[idx])}: Dice = {dice:.4f}")
    
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} WORST PREDICTIONS")
    print("=" * 60)
    for i, (idx, dice) in enumerate(dice_scores[-args.top_k:], 1):
        print(f"  {i}. {os.path.basename(image_paths[idx])}: Dice = {dice:.4f}")
    
    # PHASE 2: Generate visualizations only for best/worst (re-run inference)
    print(f"\nPhase 2: Creating visualizations...")
    
    print(f"\nVisualizing {args.top_k} best predictions...")
    for idx, dice in tqdm(dice_scores[:args.top_k], desc="Best"):
        img_path = image_paths[idx]
        mask_path = mask_paths[idx]
        
        # Re-run inference for this image
        img_tensor = load_image(img_path, args.img_size)
        pred = predict_single(model, img_tensor, device, args.use_tta)
        
        # Create visualization
        create_visualization(img_path, mask_path, pred, dice, best_dir, args)
        
        del img_tensor, pred
        gc.collect()
        torch.cuda.empty_cache()
    
    print(f"\nVisualizing {args.top_k} worst predictions...")
    for idx, dice in tqdm(dice_scores[-args.top_k:], desc="Worst"):
        img_path = image_paths[idx]
        mask_path = mask_paths[idx]
        
        # Re-run inference for this image
        img_tensor = load_image(img_path, args.img_size)
        pred = predict_single(model, img_tensor, device, args.use_tta)
        
        # Create visualization
        create_visualization(img_path, mask_path, pred, dice, worst_dir, args)
        
        del img_tensor, pred
        gc.collect()
        torch.cuda.empty_cache()
    
    # Save Dice scores to CSV
    import csv
    csv_path = os.path.join(args.output_dir, 'dice_scores.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'dice_score'])
        for idx, dice in dice_scores:
            writer.writerow([os.path.basename(image_paths[idx]), f"{dice:.6f}"])
    
    print(f"\n" + "=" * 60)
    print("VISUALIZATION COMPLETE!")
    print("=" * 60)
    print(f"  Best samples:  {best_dir}")
    print(f"  Worst samples: {worst_dir}")
    print(f"  Dice scores:   {csv_path}")


if __name__ == "__main__":
    main(args)
