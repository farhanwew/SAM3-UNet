"""
Single Image Inference with Visualization
Quick script to predict and display pothole segmentation on a single image
Supports optional ground truth mask for comparison

Usage:
    python predict_single.py --checkpoint model.pth --image path/to/image.jpg
    python predict_single.py --checkpoint model.pth --image path/to/image.jpg --gt path/to/mask.png
"""

import os
import argparse
import numpy as np
import torch
try:
    from torch.amp.autocast_mode import autocast
    USE_NEW_AUTOCAST = True
except ImportError:
    from torch.cuda.amp import autocast
    USE_NEW_AUTOCAST = False
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

from SAM3UNet import SAM3UNet


def get_autocast_context():
    if USE_NEW_AUTOCAST:
        return autocast(device_type='cuda')
    else:
        return autocast()


def compute_dice(pred, target, threshold=0.5, smooth=1e-6):
    """Compute Dice coefficient."""
    pred_binary = (pred > threshold).astype(np.float32)
    target = target.astype(np.float32)
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice


def predict(model, image_path, img_size, device, use_tta=False):
    """Run inference on single image."""
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (W, H)
    
    # Preprocess
    img_resized = TF.resize(img, (img_size, img_size))
    img_tensor = TF.to_tensor(img_resized)
    img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    model.eval()
    with torch.no_grad():
        x = img_tensor.unsqueeze(0).to(device)
        
        if use_tta:
            preds = []
            with get_autocast_context():
                preds.append(torch.sigmoid(model(x)))
                preds.append(TF.hflip(torch.sigmoid(model(TF.hflip(x)))))
                preds.append(TF.vflip(torch.sigmoid(model(TF.vflip(x)))))
                preds.append(TF.hflip(TF.vflip(torch.sigmoid(model(TF.vflip(TF.hflip(x)))))))
            pred = torch.stack(preds).mean(dim=0)
        else:
            with get_autocast_context():
                pred = torch.sigmoid(model(x))
        
        pred_mask = pred.squeeze().cpu().numpy()
    
    # Resize prediction to original size
    pred_resized = np.array(
        Image.fromarray((pred_mask * 255).astype(np.uint8)).resize(original_size, Image.BILINEAR)
    ) / 255.0
    
    return img, pred_resized


def load_gt_mask(gt_path, target_size):
    """Load and preprocess ground truth mask."""
    mask = Image.open(gt_path).convert('L')
    mask = mask.resize(target_size, Image.NEAREST)
    mask_array = np.array(mask)
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    return mask_array


def visualize(image, prediction, gt_mask=None, threshold=0.5, title="Pothole Segmentation"):
    """Display image, prediction, overlay, and optionally ground truth."""
    img_array = np.array(image)
    pred_binary = (prediction > threshold).astype(np.float32)
    
    # Calculate coverage
    coverage = pred_binary.sum() / pred_binary.size * 100
    
    # Determine layout based on whether GT is provided
    if gt_mask is not None:
        # 5 panels: Original, GT, Prediction, Overlay, Comparison
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        
        # Calculate Dice
        dice = compute_dice(prediction, gt_mask, threshold)
        gt_coverage = gt_mask.sum() / gt_mask.size * 100
    else:
        # 3 panels: Original, Prediction, Overlay
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        dice = None
    
    # Panel 1: Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')
    
    if gt_mask is not None:
        # Panel 2: Ground Truth
        axes[1].imshow(gt_mask, cmap='gray')
        axes[1].set_title(f'Ground Truth\n(Coverage: {gt_coverage:.2f}%)', fontsize=12)
        axes[1].axis('off')
        
        # Panel 3: Prediction
        axes[2].imshow(pred_binary, cmap='gray')
        axes[2].set_title(f'Prediction\n(Coverage: {coverage:.2f}%)', fontsize=12)
        axes[2].axis('off')
        
        # Panel 4: Overlay (Pred on Image)
        overlay = img_array.copy().astype(np.float32)
        mask = prediction > threshold
        overlay[mask, 0] = np.clip(overlay[mask, 0] + 100, 0, 255)
        overlay = (0.6 * img_array + 0.4 * overlay).astype(np.uint8)
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay\n(Red = Prediction)', fontsize=12)
        axes[3].axis('off')
        
        # Panel 5: Comparison (GT vs Pred)
        # Green = GT only, Red = Pred only, Yellow = Both (correct)
        comparison = img_array.copy().astype(np.float32)
        gt_only = (gt_mask > 0.5) & (pred_binary < 0.5)  # False Negative (missed)
        pred_only = (gt_mask < 0.5) & (pred_binary > 0.5)  # False Positive (wrong)
        both = (gt_mask > 0.5) & (pred_binary > 0.5)  # True Positive (correct)
        
        comparison[gt_only, 1] = np.clip(comparison[gt_only, 1] + 150, 0, 255)  # Green = missed
        comparison[pred_only, 0] = np.clip(comparison[pred_only, 0] + 150, 0, 255)  # Red = wrong
        comparison[both, 0] = np.clip(comparison[both, 0] + 100, 0, 255)  # Yellow = correct
        comparison[both, 1] = np.clip(comparison[both, 1] + 100, 0, 255)
        comparison = (0.5 * img_array + 0.5 * comparison).astype(np.uint8)
        
        axes[4].imshow(comparison)
        axes[4].set_title(f'Comparison\nGreen=Missed, Red=Wrong, Yellow=Correct', fontsize=10)
        axes[4].axis('off')
        
        plt.suptitle(f'{title}\nDice Score: {dice:.4f}', fontsize=14, fontweight='bold')
    else:
        # Panel 2: Prediction
        axes[1].imshow(pred_binary, cmap='gray')
        axes[1].set_title(f'Prediction\n(Coverage: {coverage:.2f}%)', fontsize=12)
        axes[1].axis('off')
        
        # Panel 3: Overlay
        overlay = img_array.copy().astype(np.float32)
        mask = prediction > threshold
        overlay[mask, 0] = np.clip(overlay[mask, 0] + 100, 0, 255)
        overlay = (0.6 * img_array + 0.4 * overlay).astype(np.uint8)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay\n(Red = Pothole)', fontsize=12)
        axes[2].axis('off')
        
        plt.suptitle(f'{title}\nCoverage: {coverage:.2f}%', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    return pred_binary, coverage, dice


def main():
    parser = argparse.ArgumentParser("Single Image Pothole Prediction")
    parser.add_argument("--checkpoint", type=str, required=True, help="path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="path to input image")
    parser.add_argument("--gt", type=str, default=None, help="path to ground truth mask (optional)")
    parser.add_argument("--img_size", type=int, default=512, help="model input size")
    parser.add_argument("--threshold", type=float, default=0.5, help="binary threshold")
    parser.add_argument("--use_tta", action="store_true", help="use TTA for better accuracy")
    parser.add_argument("--save", type=str, default=None, help="save prediction mask to path")
    args = parser.parse_args()
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded!")
    
    # Predict
    print(f"Processing: {args.image}")
    image, prediction = predict(model, args.image, args.img_size, device, args.use_tta)
    
    # Load GT if provided
    gt_mask = None
    if args.gt:
        print(f"Loading GT: {args.gt}")
        gt_mask = load_gt_mask(args.gt, image.size)
    
    # Visualize
    filename = os.path.basename(args.image)
    pred_binary, coverage, dice = visualize(image, prediction, gt_mask, args.threshold, title=filename)
    
    # Print results
    print(f"\n{'='*40}")
    print(f"Results for: {filename}")
    print(f"{'='*40}")
    print(f"Pothole Coverage: {coverage:.2f}%")
    if dice is not None:
        print(f"Dice Score: {dice:.4f}")
    
    # Save if requested
    if args.save:
        mask_img = Image.fromarray((pred_binary * 255).astype(np.uint8))
        mask_img.save(args.save)
        print(f"Mask saved to: {args.save}")


# ============================================================
# For Colab/Jupyter - can be imported and used directly
# ============================================================

def predict_and_show(checkpoint_path, image_path, gt_path=None, img_size=512, threshold=0.5, use_tta=False):
    """
    Convenience function for Colab/Jupyter notebooks.
    
    Args:
        checkpoint_path: path to model checkpoint
        image_path: path to input image
        gt_path: path to ground truth mask (optional)
        img_size: model input size
        threshold: binary threshold
        use_tta: use Test Time Augmentation
    
    Returns:
        prediction: numpy array of prediction
        coverage: pothole coverage percentage
        dice: dice score (if gt provided, else None)
    
    Example:
        from predict_single import predict_and_show
        
        # Without GT
        predict_and_show("./checkpoints/best_model.pth", "./test.jpg")
        
        # With GT
        predict_and_show("./checkpoints/best_model.pth", "./test.jpg", gt_path="./mask.png")
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = SAM3UNet(checkpoint_path=None, img_size=img_size)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # Predict
    image, prediction = predict(model, image_path, img_size, device, use_tta)
    
    # Load GT if provided
    gt_mask = None
    if gt_path:
        gt_mask = load_gt_mask(gt_path, image.size)
    
    # Visualize
    filename = os.path.basename(image_path)
    pred_binary, coverage, dice = visualize(image, prediction, gt_mask, threshold, title=filename)
    
    return prediction, coverage, dice


if __name__ == "__main__":
    main()
