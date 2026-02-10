"""
Visualization script for Pothole Segmentation Results
Shows top 5 best and worst predictions based on Dice score

Features:
- Visualizes original image, ground truth mask, predicted mask, and overlay
- Ranks predictions by Dice score
- Saves visualization to file and optionally displays
"""

import os
import argparse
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


parser = argparse.ArgumentParser("Visualize Best/Worst Predictions")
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
parser.add_argument("--max_samples", type=int, default=None,
                    help="limit number of samples to process (for quick testing)")
parser.add_argument("--batch_size", type=int, default=4,
                    help="batch size for inference (increase for faster processing)")
parser.add_argument("--no_tta", action="store_true",
                    help="disable TTA for faster processing")
args = parser.parse_args()


# ==================== Helper Functions ====================

def load_image(path, size):
    """Load and preprocess image for inference."""
    img = Image.open(path).convert('RGB')
    original_size = img.size  # (W, H)
    
    # Resize
    img_resized = TF.resize(img, (size, size))
    
    # To tensor and normalize
    img_tensor = TF.to_tensor(img_resized)
    img_tensor = TF.normalize(img_tensor, 
                               mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
    
    return img_tensor, img, original_size


def load_mask(path):
    """Load ground truth mask."""
    mask = Image.open(path).convert('L')
    mask_array = np.array(mask)
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    return mask_array, mask


def get_autocast_context():
    """Get the appropriate autocast context based on PyTorch version."""
    if USE_NEW_AUTOCAST:
        return autocast(device_type='cuda')
    else:
        return autocast()


def predict_single(model, img_tensor, device, use_tta=False, threshold=0.5):
    """Run inference on single image with optional TTA."""
    model.eval()
    
    with torch.no_grad():
        img = img_tensor.unsqueeze(0).to(device)
        
        if use_tta:
            # TTA: original + flips
            preds = []
            
            # Original
            with get_autocast_context():
                pred = torch.sigmoid(model(img))
            preds.append(pred)
            
            # Horizontal flip
            with get_autocast_context():
                pred_hflip = torch.sigmoid(model(TF.hflip(img)))
            preds.append(TF.hflip(pred_hflip))
            
            # Vertical flip
            with get_autocast_context():
                pred_vflip = torch.sigmoid(model(TF.vflip(img)))
            preds.append(TF.vflip(pred_vflip))
            
            # Both flips
            with get_autocast_context():
                pred_both = torch.sigmoid(model(TF.vflip(TF.hflip(img))))
            preds.append(TF.hflip(TF.vflip(pred_both)))
            
            # Average predictions
            pred_avg = torch.stack(preds).mean(dim=0)
            pred_mask = pred_avg.squeeze().cpu().numpy()
        else:
            with get_autocast_context():
                pred = model(img)
            pred_mask = torch.sigmoid(pred).squeeze().cpu().numpy()
    
    return pred_mask


def compute_dice(pred, target, threshold=0.5, smooth=1e-6):
    """Compute Dice coefficient."""
    pred_binary = (pred > threshold).astype(np.float32)
    target = target.astype(np.float32)
    
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice


def create_overlay(image, mask, pred, alpha=0.5):
    """Create overlay visualization."""
    # Convert image to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Resize masks to match image size
    h, w = image.shape[:2]
    
    if mask.shape != (h, w):
        mask_resized = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) / 255.0
    else:
        mask_resized = mask
        
    if pred.shape != (h, w):
        pred_resized = np.array(Image.fromarray((pred * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) / 255.0
    else:
        pred_resized = pred
    
    # Create colored overlays
    overlay = image.copy().astype(np.float32)
    
    # Ground truth in green
    gt_mask = mask_resized > 0.5
    overlay[gt_mask, 1] = np.clip(overlay[gt_mask, 1] + 100, 0, 255)
    
    # Prediction in red  
    pred_mask = pred_resized > 0.5
    overlay[pred_mask, 0] = np.clip(overlay[pred_mask, 0] + 100, 0, 255)
    
    # Blend
    result = (alpha * overlay + (1 - alpha) * image).astype(np.uint8)
    
    return result


def visualize_sample(image, mask, pred, dice_score, filename, save_path, show=False):
    """Create visualization for a single sample."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    # Ground truth mask
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Ground Truth', fontsize=12)
    axes[1].axis('off')
    
    # Predicted mask
    pred_binary = (pred > 0.5).astype(np.float32)
    axes[2].imshow(pred_binary, cmap='gray')
    axes[2].set_title(f'Prediction (Dice: {dice_score:.4f})', fontsize=12)
    axes[2].axis('off')
    
    # Overlay
    overlay = create_overlay(np.array(image), mask, pred)
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay (Green=GT, Red=Pred)', fontsize=12)
    axes[3].axis('off')
    
    # Add legend
    green_patch = mpatches.Patch(color='green', label='Ground Truth')
    red_patch = mpatches.Patch(color='red', label='Prediction')
    axes[3].legend(handles=[green_patch, red_patch], loc='upper right', fontsize=8)
    
    plt.suptitle(f'{filename}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save
    save_file = os.path.join(save_path, f'{os.path.splitext(filename)[0]}_dice{dice_score:.4f}.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return save_file


def create_summary_grid(samples, title, save_path, show=False):
    """Create a grid visualization of multiple samples."""
    n_samples = len(samples)
    fig, axes = plt.subplots(n_samples, 4, figsize=(20, 5 * n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, (image, mask, pred, dice_score, filename) in enumerate(samples):
        # Original image
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f'{filename}', fontsize=10)
        axes[i, 0].axis('off')
        
        # Ground truth
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title('Ground Truth', fontsize=10)
        axes[i, 1].axis('off')
        
        # Prediction
        pred_binary = (pred > 0.5).astype(np.float32)
        axes[i, 2].imshow(pred_binary, cmap='gray')
        axes[i, 2].set_title(f'Dice: {dice_score:.4f}', fontsize=10)
        axes[i, 2].axis('off')
        
        # Overlay
        overlay = create_overlay(np.array(image), mask, pred)
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title('Overlay', fontsize=10)
        axes[i, 3].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_file = os.path.join(save_path, f'{title.lower().replace(" ", "_")}.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return save_file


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


def main(args):
    # Handle TTA flag
    use_tta = args.use_tta and not args.no_tta
    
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
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Load dataset
    print(f"\nLoading dataset from: {args.data_root}")
    image_paths, mask_paths = load_dataset_paths(args.data_root)
    print(f"Found {len(image_paths)} samples")
    
    # Limit samples if specified
    if args.max_samples is not None and args.max_samples < len(image_paths):
        print(f"Limiting to {args.max_samples} samples for quick testing")
        # Take evenly spaced samples
        indices = np.linspace(0, len(image_paths)-1, args.max_samples, dtype=int)
        image_paths = [image_paths[i] for i in indices]
        mask_paths = [mask_paths[i] for i in indices]
    
    # Run inference and compute Dice scores
    print(f"\nRunning inference (TTA: {use_tta})...")
    results = []
    
    # Process with progress saving
    for idx, (img_path, mask_path) in enumerate(tqdm(zip(image_paths, mask_paths), total=len(image_paths))):
        try:
            # Load image and mask
            img_tensor, img_pil, orig_size = load_image(img_path, args.img_size)
            mask_array, mask_pil = load_mask(mask_path)
            
            # Predict
            pred = predict_single(model, img_tensor, device, use_tta, args.threshold)
            
            # Resize prediction to original mask size
            pred_resized = np.array(
                Image.fromarray((pred * 255).astype(np.uint8)).resize(
                    (mask_array.shape[1], mask_array.shape[0]), Image.BILINEAR
                )
            ) / 255.0
            
            # Compute Dice
            dice = compute_dice(pred_resized, mask_array, args.threshold)
            
            # Store results
            filename = os.path.basename(img_path)
            results.append({
                'filename': filename,
                'image_path': img_path,
                'mask_path': mask_path,
                'dice': dice,
                'image': img_pil,
                'mask': mask_array,
                'pred': pred_resized
            })
            
            # Clear GPU cache periodically
            if idx % 50 == 0 and device.type == 'cuda':
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"\nError processing {img_path}: {e}")
            continue
    
    if len(results) == 0:
        print("No results to visualize!")
        return
    
    # Sort by Dice score
    results.sort(key=lambda x: x['dice'], reverse=True)
    
    # Get best and worst
    best_results = results[:args.top_k]
    worst_results = results[-args.top_k:][::-1]  # Reverse to show worst first
    
    # Print summary
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} BEST PREDICTIONS")
    print("=" * 60)
    for i, r in enumerate(best_results, 1):
        print(f"  {i}. {r['filename']}: Dice = {r['dice']:.4f}")
    
    print("\n" + "=" * 60)
    print(f"TOP {args.top_k} WORST PREDICTIONS")
    print("=" * 60)
    for i, r in enumerate(worst_results, 1):
        print(f"  {i}. {r['filename']}: Dice = {r['dice']:.4f}")
    
    # Overall statistics
    all_dice = [r['dice'] for r in results]
    print("\n" + "=" * 60)
    print("OVERALL STATISTICS")
    print("=" * 60)
    print(f"  Mean Dice:   {np.mean(all_dice):.4f}")
    print(f"  Std Dice:    {np.std(all_dice):.4f}")
    print(f"  Min Dice:    {np.min(all_dice):.4f}")
    print(f"  Max Dice:    {np.max(all_dice):.4f}")
    print(f"  Median Dice: {np.median(all_dice):.4f}")
    
    # Visualize best samples
    print(f"\nSaving best predictions to: {best_dir}")
    best_samples = []
    for r in tqdm(best_results, desc="Visualizing best"):
        save_file = visualize_sample(
            r['image'], r['mask'], r['pred'], r['dice'], 
            r['filename'], best_dir, args.show
        )
        best_samples.append((r['image'], r['mask'], r['pred'], r['dice'], r['filename']))
    
    # Visualize worst samples
    print(f"\nSaving worst predictions to: {worst_dir}")
    worst_samples = []
    for r in tqdm(worst_results, desc="Visualizing worst"):
        save_file = visualize_sample(
            r['image'], r['mask'], r['pred'], r['dice'],
            r['filename'], worst_dir, args.show
        )
        worst_samples.append((r['image'], r['mask'], r['pred'], r['dice'], r['filename']))
    
    # Create summary grids
    print("\nCreating summary grids...")
    best_grid = create_summary_grid(best_samples, f"Top {args.top_k} Best Predictions", args.output_dir, args.show)
    worst_grid = create_summary_grid(worst_samples, f"Top {args.top_k} Worst Predictions", args.output_dir, args.show)
    
    print(f"\nVisualization complete!")
    print(f"  Best samples:  {best_dir}")
    print(f"  Worst samples: {worst_dir}")
    print(f"  Best grid:     {best_grid}")
    print(f"  Worst grid:    {worst_grid}")
    
    # Save Dice scores to CSV
    import csv
    csv_path = os.path.join(args.output_dir, 'dice_scores.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'dice_score'])
        for r in results:
            writer.writerow([r['filename'], r['dice']])
    print(f"  Dice scores:   {csv_path}")


if __name__ == "__main__":
    main(args)
