"""
Evaluation script for Pothole Segmentation
Features:
- Computes Dice Coefficient (competition metric) for each image
- Provides per-image scores and overall statistics
- Optional Test Time Augmentation
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
# Updated autocast import for newer PyTorch versions
try:
    from torch.amp.autocast_mode import autocast
    USE_NEW_AMP = True
except ImportError:
    from torch.cuda.amp import autocast
    USE_NEW_AMP = False
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import csv

from SAM3UNet_UPA import SAM3UNet_UPA as SAM3UNet


def get_autocast_context():
    """Get the appropriate autocast context based on PyTorch version."""
    if USE_NEW_AMP:
        return autocast(device_type='cuda')
    else:
        return autocast()


parser = argparse.ArgumentParser("SAM3-UNet Pothole Evaluation")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to the model checkpoint")
parser.add_argument("--data_root", type=str, required=True, 
                    help="path to the dataset root")
parser.add_argument("--output_path", type=str, default="./eval_results",
                    help="path to save evaluation results")
parser.add_argument("--img_size", type=int, default=512, help="input image size")
parser.add_argument("--threshold", type=float, default=0.5, help="binarization threshold")
parser.add_argument("--save_predictions", action="store_true", help="save prediction masks")
parser.add_argument("--use_tta", action="store_true", default=False,
                    help="use Test Time Augmentation")
parser.add_argument("--use_amp", action="store_true", default=True,
                    help="use automatic mixed precision")
args = parser.parse_args()


def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice Coefficient
    Args:
        pred: Binary prediction mask (numpy array)
        target: Binary ground truth mask (numpy array)
    Returns:
        Dice coefficient value
    """
    pred = pred.astype(np.float32).flatten()
    target = target.astype(np.float32).flatten()
    
    # Normalize to [0, 1] if needed
    if pred.max() > 1:
        pred = pred / 255.0
    if target.max() > 1:
        target = target / 255.0
    
    # Binarize
    pred = (pred > 0.5).astype(np.float32)
    target = (target > 0.5).astype(np.float32)
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice


def iou_score(pred, target, smooth=1e-6):
    """
    Calculate IoU (Intersection over Union)
    """
    pred = pred.astype(np.float32).flatten()
    target = target.astype(np.float32).flatten()
    
    if pred.max() > 1:
        pred = pred / 255.0
    if target.max() > 1:
        target = target / 255.0
    
    pred = (pred > 0.5).astype(np.float32)
    target = (target > 0.5).astype(np.float32)
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou


class TestTimeAugmentation:
    """Test Time Augmentation for better predictions."""
    def __init__(self, model, device, img_size, use_amp=True):
        self.model = model
        self.device = device
        self.img_size = img_size
        self.use_amp = use_amp
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _predict(self, image_tensor):
        if self.use_amp:
            with get_autocast_context():
                return self.model(image_tensor)
        return self.model(image_tensor)
    
    def predict_with_tta(self, image_pil, original_size):
        """Apply TTA and return averaged prediction."""
        predictions = []
        
        # Original
        img_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
        predictions.append(pred)
        
        # Horizontal flip
        img_hflip = image_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        img_tensor = self.transform(img_hflip).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            pred = torch.flip(pred, dims=[3])
        predictions.append(pred)
        
        # Vertical flip
        img_vflip = image_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        img_tensor = self.transform(img_vflip).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            pred = torch.flip(pred, dims=[2])
        predictions.append(pred)
        
        # Horizontal + Vertical flip
        img_hvflip = image_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        img_tensor = self.transform(img_hvflip).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            pred = torch.flip(pred, dims=[2, 3])
        predictions.append(pred)
        
        # Average all predictions
        avg_pred = torch.stack(predictions).mean(dim=0)
        avg_pred = F.interpolate(avg_pred, size=original_size, mode='bilinear', align_corners=False)
        
        return avg_pred.cpu().numpy().squeeze()
    
    def predict_single(self, image_pil, original_size):
        """Single prediction without TTA"""
        img_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            pred = F.interpolate(pred, size=original_size, mode='bilinear', align_corners=False)
        return pred.cpu().numpy().squeeze()


def load_val_data(data_root):
    """Load validation data paths (using all training data for final evaluation)"""
    train_img_dir = os.path.join(data_root, 'train', 'images')
    train_mask_dir = os.path.join(data_root, 'train', 'mask')
    
    image_files = sorted([f for f in os.listdir(train_img_dir) 
                          if f.endswith('.jpg') or f.endswith('.png')])
    
    image_paths = []
    mask_paths = []
    names = []
    
    for img_file in image_files:
        num = img_file.replace('train_', '').replace('.jpg', '').replace('.png', '')
        mask_file = f'mask_{num}.png'
        
        img_path = os.path.join(train_img_dir, img_file)
        mask_path = os.path.join(train_mask_dir, mask_file)
        
        if os.path.exists(mask_path):
            image_paths.append(img_path)
            mask_paths.append(mask_path)
            names.append(img_file)
    
    return image_paths, mask_paths, names


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()
    model.upa_enabled = True  # Enable UPA for sharp edges during evaluation
    
    # Load data
    print("\nLoading evaluation data...")
    image_paths, mask_paths, names = load_val_data(args.data_root)
    print(f"Found {len(image_paths)} images to evaluate")
    
    # Create TTA predictor
    tta = TestTimeAugmentation(model, device, args.img_size, args.use_amp)
    
    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)
    if args.save_predictions:
        pred_dir = os.path.join(args.output_path, 'predictions')
        os.makedirs(pred_dir, exist_ok=True)
    
    # Evaluate each image
    results = []
    all_dice = []
    all_iou = []
    
    print(f"\nEvaluating (TTA: {args.use_tta})...")
    for i, (img_path, mask_path, name) in enumerate(tqdm(zip(image_paths, mask_paths, names), total=len(image_paths))):
        # Load image
        with open(img_path, 'rb') as f:
            image = Image.open(f).convert('RGB')
        
        # Load ground truth
        with open(mask_path, 'rb') as f:
            gt = Image.open(f).convert('L')
        gt_array = np.array(gt)
        original_size = (gt_array.shape[0], gt_array.shape[1])
        
        # Predict with or without TTA
        if args.use_tta:
            pred_array = tta.predict_with_tta(image, original_size)
        else:
            pred_array = tta.predict_single(image, original_size)
        
        # Binarize prediction
        pred_binary = (pred_array > args.threshold).astype(np.uint8) * 255
        
        # Calculate metrics
        dice = dice_coefficient(pred_binary, gt_array)
        iou = iou_score(pred_binary, gt_array)
        
        all_dice.append(dice)
        all_iou.append(iou)
        
        results.append({
            'image': name,
            'dice': dice,
            'iou': iou
        })
        
        # Save prediction if requested
        if args.save_predictions:
            pred_path = os.path.join(pred_dir, name.replace('.jpg', '.png'))
            Image.fromarray(pred_binary).save(pred_path)
    
    # Calculate statistics
    mean_dice = np.mean(all_dice)
    std_dice = np.std(all_dice)
    min_dice = np.min(all_dice)
    max_dice = np.max(all_dice)
    
    mean_iou = np.mean(all_iou)
    std_iou = np.std(all_iou)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Evaluation Results Summary")
    print("=" * 60)
    print(f"\nDice Coefficient (Competition Metric):")
    print(f"  Mean:  {mean_dice:.4f}")
    print(f"  Std:   {std_dice:.4f}")
    print(f"  Min:   {min_dice:.4f}")
    print(f"  Max:   {max_dice:.4f}")
    print(f"\nIoU:")
    print(f"  Mean:  {mean_iou:.4f}")
    print(f"  Std:   {std_iou:.4f}")
    
    # Save per-image results to CSV
    csv_path = os.path.join(args.output_path, 'per_image_scores.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'dice', 'iou'])
        writer.writeheader()
        for result in results:
            writer.writerow(result)
    print(f"\nPer-image scores saved to: {csv_path}")
    
    # Save summary
    summary_path = os.path.join(args.output_path, 'evaluation_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Evaluation Results Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Total Images: {len(image_paths)}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write(f"TTA Enabled: {args.use_tta}\n\n")
        f.write(f"Dice Coefficient (Competition Metric):\n")
        f.write(f"  Mean:  {mean_dice:.4f}\n")
        f.write(f"  Std:   {std_dice:.4f}\n")
        f.write(f"  Min:   {min_dice:.4f}\n")
        f.write(f"  Max:   {max_dice:.4f}\n\n")
        f.write(f"IoU:\n")
        f.write(f"  Mean:  {mean_iou:.4f}\n")
        f.write(f"  Std:   {std_iou:.4f}\n")
    print(f"Summary saved to: {summary_path}")
    
    # Print worst and best performing images
    print("\n" + "-" * 60)
    print("Top 5 Best Performing Images:")
    sorted_results = sorted(results, key=lambda x: x['dice'], reverse=True)
    for i, r in enumerate(sorted_results[:5]):
        print(f"  {i+1}. {r['image']}: Dice = {r['dice']:.4f}")
    
    print("\nTop 5 Worst Performing Images:")
    for i, r in enumerate(sorted_results[-5:]):
        print(f"  {i+1}. {r['image']}: Dice = {r['dice']:.4f}")
    
    print("\n" + "=" * 60)
    print(f"Final Mean Dice Score: {mean_dice:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main(args)
