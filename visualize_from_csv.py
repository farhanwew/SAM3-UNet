"""
Visualization script using existing evaluation results (CSV)
Only runs inference on the selected best/worst images for visualization

Much faster - no need to re-evaluate all 498 images!
"""

import os
import argparse
import gc
import numpy as np
import pandas as pd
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


parser = argparse.ArgumentParser("Visualize Best/Worst from CSV Results")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to model checkpoint (.pth)")
parser.add_argument("--csv_path", type=str, required=True,
                    help="path to CSV file with dice scores (columns: filename/ImageId, dice_score/dice)")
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
            
            del preds, pred, pred_hflip, pred_vflip, pred_both, pred_avg
        else:
            with get_autocast_context():
                pred = model(img)
            pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
            del pred
        
        del img
    
    return pred_mask


def create_visualization(img_path, mask_path, pred, dice_score, save_path, args):
    """Create and save visualization for a single sample."""
    # Load original image and mask fresh
    img = Image.open(img_path).convert('RGB')
    mask = load_mask(mask_path)
    
    # Get image dimensions
    img_array = np.array(img)
    img_h, img_w = img_array.shape[:2]
    
    # Resize prediction to match mask size for Dice calculation reference
    h, w = mask.shape
    pred_resized = np.array(
        Image.fromarray((pred * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0
    
    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(img)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    # Resize mask and prediction to match image size for display
    mask_display = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).resize((img_w, img_h), Image.NEAREST)
    ) / 255.0
    pred_display = np.array(
        Image.fromarray((pred_resized * 255).astype(np.uint8)).resize((img_w, img_h), Image.BILINEAR)
    ) / 255.0
    
    # Ground truth
    axes[1].imshow(mask_display, cmap='gray')
    axes[1].set_title('Ground Truth', fontsize=12)
    axes[1].axis('off')
    
    # Prediction
    pred_binary = (pred_display > args.threshold).astype(np.float32)
    axes[2].imshow(pred_binary, cmap='gray')
    axes[2].set_title(f'Prediction (Dice: {dice_score:.4f})', fontsize=12)
    axes[2].axis('off')
    
    # Overlay
    overlay = img_array.copy().astype(np.float32)
    gt_mask = mask_display > 0.5
    pred_mask_bool = pred_display > args.threshold
    
    overlay[gt_mask, 1] = np.clip(overlay[gt_mask, 1] + 100, 0, 255)
    overlay[pred_mask_bool, 0] = np.clip(overlay[pred_mask_bool, 0] + 100, 0, 255)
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
    del img, mask, pred_resized, img_array, overlay, mask_display, pred_display
    gc.collect()
    
    return save_file


def get_image_mask_paths(data_root, filename):
    """Get image and mask paths from filename."""
    # Handle different filename formats
    # Could be: train_001.jpg, mask_001.png, or just 001
    
    # Extract number from filename
    basename = os.path.splitext(filename)[0]
    
    # Try to extract number
    if 'train_' in basename:
        num = basename.replace('train_', '')
    elif 'mask_' in basename:
        num = basename.replace('mask_', '')
    else:
        num = basename
    
    # Construct paths
    img_path = os.path.join(data_root, 'train', 'images', f'train_{num}.jpg')
    mask_path = os.path.join(data_root, 'train', 'mask', f'mask_{num}.png')
    
    # Check if jpg exists, try png
    if not os.path.exists(img_path):
        img_path = os.path.join(data_root, 'train', 'images', f'train_{num}.png')
    
    return img_path, mask_path


def load_csv_results(csv_path):
    """Load and parse CSV with dice scores."""
    df = pd.read_csv(csv_path)
    
    # Handle different column names
    if 'filename' in df.columns:
        filename_col = 'filename'
    elif 'ImageId' in df.columns:
        filename_col = 'ImageId'
    elif 'image' in df.columns:
        filename_col = 'image'
    else:
        filename_col = df.columns[0]
    
    if 'dice_score' in df.columns:
        dice_col = 'dice_score'
    elif 'dice' in df.columns:
        dice_col = 'dice'
    elif 'Dice' in df.columns:
        dice_col = 'Dice'
    else:
        dice_col = df.columns[1]
    
    # Convert to list of tuples
    results = [(row[filename_col], float(row[dice_col])) for _, row in df.iterrows()]
    
    return results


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
    
    # Load CSV results
    print(f"\nLoading results from: {args.csv_path}")
    results = load_csv_results(args.csv_path)
    print(f"Loaded {len(results)} samples from CSV")
    
    # Sort by Dice score
    results.sort(key=lambda x: x[1], reverse=True)
    
    # Get best and worst
    best_samples = results[:args.top_k]
    worst_samples = results[-args.top_k:]
    
    # Print summary
    all_dice = [d for _, d in results]
    print("\n" + "=" * 60)
    print("STATISTICS FROM CSV")
    print("=" * 60)
    print(f"  Mean Dice:   {np.mean(all_dice):.4f}")
    print(f"  Std Dice:    {np.std(all_dice):.4f}")
    print(f"  Min Dice:    {np.min(all_dice):.4f}")
    print(f"  Max Dice:    {np.max(all_dice):.4f}")
    print(f"  Median Dice: {np.median(all_dice):.4f}")
    
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} BEST PREDICTIONS")
    print("=" * 60)
    for i, (filename, dice) in enumerate(best_samples, 1):
        print(f"  {i}. {filename}: Dice = {dice:.4f}")
    
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} WORST PREDICTIONS")
    print("=" * 60)
    for i, (filename, dice) in enumerate(worst_samples, 1):
        print(f"  {i}. {filename}: Dice = {dice:.4f}")
    
    # Load model only for visualization (inference on 10 images only!)
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    del checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    
    # Visualize best samples (only 5 inferences!)
    print(f"\nVisualizing {args.top_k} best predictions...")
    for filename, dice in tqdm(best_samples, desc="Best"):
        img_path, mask_path = get_image_mask_paths(args.data_root, filename)
        
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            print(f"\nWarning: Could not find {img_path} or {mask_path}")
            continue
        
        # Run inference
        img_tensor = load_image(img_path, args.img_size)
        pred = predict_single(model, img_tensor, device, args.use_tta)
        
        # Create visualization
        create_visualization(img_path, mask_path, pred, dice, best_dir, args)
        
        del img_tensor, pred
        gc.collect()
        torch.cuda.empty_cache()
    
    # Visualize worst samples (only 5 inferences!)
    print(f"\nVisualizing {args.top_k} worst predictions...")
    for filename, dice in tqdm(worst_samples, desc="Worst"):
        img_path, mask_path = get_image_mask_paths(args.data_root, filename)
        
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            print(f"\nWarning: Could not find {img_path} or {mask_path}")
            continue
        
        # Run inference
        img_tensor = load_image(img_path, args.img_size)
        pred = predict_single(model, img_tensor, device, args.use_tta)
        
        # Create visualization
        create_visualization(img_path, mask_path, pred, dice, worst_dir, args)
        
        del img_tensor, pred
        gc.collect()
        torch.cuda.empty_cache()
    
    print(f"\n" + "=" * 60)
    print("VISUALIZATION COMPLETE!")
    print("=" * 60)
    print(f"  Best samples:  {best_dir}")
    print(f"  Worst samples: {worst_dir}")
    print(f"\nTotal inferences: {args.top_k * 2} (instead of {len(results)})")


if __name__ == "__main__":
    main(args)
