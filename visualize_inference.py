"""
Inference visualization script for new images
Runs pothole segmentation on new images and creates visualizations

Features:
- Single image or batch inference
- Test Time Augmentation (TTA) option
- Multiple visualization options (overlay, side-by-side, mask only)
- Saves results as PNG files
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
import glob

from SAM3UNet import SAM3UNet


parser = argparse.ArgumentParser("Inference on New Images")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to model checkpoint (.pth)")
parser.add_argument("--input", type=str, required=True,
                    help="path to single image or directory of images")
parser.add_argument("--output_dir", type=str, default="./inference_output",
                    help="directory to save results")
parser.add_argument("--img_size", type=int, default=512,
                    help="input image size for model")
parser.add_argument("--threshold", type=float, default=0.5,
                    help="threshold for binary prediction")
parser.add_argument("--use_tta", action="store_true",
                    help="use Test Time Augmentation for better accuracy")
parser.add_argument("--save_mask", action="store_true", default=True,
                    help="save binary mask as separate file")
parser.add_argument("--save_overlay", action="store_true", default=True,
                    help="save overlay visualization")
parser.add_argument("--save_comparison", action="store_true", default=True,
                    help="save side-by-side comparison")
parser.add_argument("--overlay_alpha", type=float, default=0.5,
                    help="transparency for overlay (0-1)")
parser.add_argument("--overlay_color", type=str, default="red",
                    choices=["red", "green", "blue", "yellow", "cyan", "magenta"],
                    help="color for mask overlay")
parser.add_argument("--show", action="store_true",
                    help="display results interactively")
args = parser.parse_args()


# Color mapping for overlay
COLORS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255)
}


# ==================== Helper Functions ====================

def get_autocast_context():
    """Get the appropriate autocast context based on PyTorch version."""
    if USE_NEW_AUTOCAST:
        return autocast(device_type='cuda')
    else:
        return autocast()


def load_image(path, size):
    """Load and preprocess image for inference."""
    img = Image.open(path).convert('RGB')
    original_size = img.size  # (W, H)
    
    # Resize for model
    img_resized = TF.resize(img, (size, size))
    
    # To tensor and normalize
    img_tensor = TF.to_tensor(img_resized)
    img_tensor = TF.normalize(img_tensor, 
                               mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
    
    return img_tensor, img, original_size


def predict_single(model, img_tensor, device, use_tta=False):
    """Run inference on single image with optional TTA."""
    model.eval()
    
    with torch.no_grad():
        img = img_tensor.unsqueeze(0).to(device)
        
        if use_tta:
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


def create_overlay(image, mask, color=(255, 0, 0), alpha=0.5, threshold=0.5):
    """Create overlay of mask on image."""
    # Convert to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Resize mask to match image
    h, w = image.shape[:2]
    if mask.shape != (h, w):
        mask_resized = np.array(
            Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ) / 255.0
    else:
        mask_resized = mask
    
    # Create colored mask
    binary_mask = mask_resized > threshold
    
    # Create overlay
    overlay = image.copy().astype(np.float32)
    for i, c in enumerate(color):
        overlay[:, :, i] = np.where(
            binary_mask,
            overlay[:, :, i] * (1 - alpha) + c * alpha,
            overlay[:, :, i]
        )
    
    return overlay.astype(np.uint8)


def create_comparison(image, mask, threshold=0.5):
    """Create side-by-side comparison image."""
    # Convert to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    h, w = image.shape[:2]
    
    # Resize mask
    if mask.shape != (h, w):
        mask_resized = np.array(
            Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ) / 255.0
    else:
        mask_resized = mask
    
    # Binary mask
    binary_mask = (mask_resized > threshold).astype(np.uint8) * 255
    
    # Convert mask to RGB for display
    mask_rgb = np.stack([binary_mask] * 3, axis=-1)
    
    # Create comparison (original | mask)
    comparison = np.concatenate([image, mask_rgb], axis=1)
    
    return comparison


def visualize_single(image, mask, filename, output_dir, args):
    """Create all visualizations for a single image."""
    basename = os.path.splitext(filename)[0]
    saved_files = []
    
    # Convert image to numpy
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image
    
    h, w = img_array.shape[:2]
    
    # Resize mask to original size
    if mask.shape != (h, w):
        mask_resized = np.array(
            Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ) / 255.0
    else:
        mask_resized = mask
    
    binary_mask = (mask_resized > args.threshold).astype(np.uint8) * 255
    
    # 1. Save binary mask
    if args.save_mask:
        mask_path = os.path.join(output_dir, f"{basename}_mask.png")
        Image.fromarray(binary_mask).save(mask_path)
        saved_files.append(mask_path)
    
    # 2. Save overlay
    if args.save_overlay:
        color = COLORS.get(args.overlay_color, (255, 0, 0))
        overlay = create_overlay(img_array, mask_resized, color, args.overlay_alpha, args.threshold)
        overlay_path = os.path.join(output_dir, f"{basename}_overlay.png")
        Image.fromarray(overlay).save(overlay_path)
        saved_files.append(overlay_path)
    
    # 3. Save comparison
    if args.save_comparison:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original
        axes[0].imshow(img_array)
        axes[0].set_title('Original Image', fontsize=12)
        axes[0].axis('off')
        
        # Mask
        axes[1].imshow(binary_mask, cmap='gray')
        axes[1].set_title('Predicted Mask', fontsize=12)
        axes[1].axis('off')
        
        # Overlay
        color = COLORS.get(args.overlay_color, (255, 0, 0))
        overlay = create_overlay(img_array, mask_resized, color, args.overlay_alpha, args.threshold)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay', fontsize=12)
        axes[2].axis('off')
        
        # Add pothole area info
        pothole_ratio = binary_mask.sum() / (binary_mask.shape[0] * binary_mask.shape[1] * 255) * 100
        plt.suptitle(f'{filename}\nPothole Coverage: {pothole_ratio:.2f}%', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        comparison_path = os.path.join(output_dir, f"{basename}_comparison.png")
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        
        if args.show:
            plt.show()
        else:
            plt.close()
        
        saved_files.append(comparison_path)
    
    return saved_files


def get_image_files(input_path):
    """Get list of image files from path."""
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(input_path, ext)))
            files.extend(glob.glob(os.path.join(input_path, ext.upper())))
        return sorted(files)
    else:
        raise ValueError(f"Input path does not exist: {input_path}")


def main(args):
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Get image files
    image_files = get_image_files(args.input)
    print(f"\nFound {len(image_files)} image(s) to process")
    
    if len(image_files) == 0:
        print("No images found!")
        return
    
    # Process each image
    print(f"\nRunning inference (TTA: {args.use_tta})...")
    all_results = []
    
    for img_path in tqdm(image_files, desc="Processing"):
        filename = os.path.basename(img_path)
        
        # Load image
        img_tensor, img_pil, orig_size = load_image(img_path, args.img_size)
        
        # Predict
        pred_mask = predict_single(model, img_tensor, device, args.use_tta)
        
        # Create visualizations
        saved_files = visualize_single(img_pil, pred_mask, filename, args.output_dir, args)
        
        # Calculate pothole coverage
        h, w = np.array(img_pil).shape[:2]
        mask_resized = np.array(
            Image.fromarray((pred_mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ) / 255.0
        binary = mask_resized > args.threshold
        coverage = binary.sum() / binary.size * 100
        
        all_results.append({
            'filename': filename,
            'coverage': coverage,
            'saved_files': saved_files
        })
    
    # Print summary
    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)
    print(f"Processed: {len(image_files)} images")
    print(f"Output directory: {args.output_dir}")
    print(f"TTA enabled: {args.use_tta}")
    print(f"Threshold: {args.threshold}")
    
    print("\n" + "-" * 60)
    print("Results Summary:")
    print("-" * 60)
    for r in all_results:
        print(f"  {r['filename']}: {r['coverage']:.2f}% pothole coverage")
    
    # Statistics
    if len(all_results) > 1:
        coverages = [r['coverage'] for r in all_results]
        print("\n" + "-" * 60)
        print("Coverage Statistics:")
        print("-" * 60)
        print(f"  Mean coverage:   {np.mean(coverages):.2f}%")
        print(f"  Min coverage:    {np.min(coverages):.2f}%")
        print(f"  Max coverage:    {np.max(coverages):.2f}%")
        print(f"  Median coverage: {np.median(coverages):.2f}%")
    
    # Save results to CSV
    import csv
    csv_path = os.path.join(args.output_dir, 'inference_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'pothole_coverage_percent'])
        for r in all_results:
            writer.writerow([r['filename'], f"{r['coverage']:.4f}"])
    
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main(args)
