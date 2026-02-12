"""
Inference script for Pothole Segmentation Competition
Features:
- Test Time Augmentation (TTA) for better predictions
- Generates predictions for the test set
- Encodes masks using RLE format
- Creates submission.csv file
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


parser = argparse.ArgumentParser("SAM3-UNet Pothole Inference")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to the model checkpoint")
parser.add_argument("--data_root", type=str, required=True, 
                    help="path to the dataset root (contains test/images)")
parser.add_argument("--output_path", type=str, default="./submission",
                    help="path to save submission files")
parser.add_argument("--img_size", type=int, default=512, help="input image size")
parser.add_argument("--threshold", type=float, default=0.5, help="binarization threshold")
parser.add_argument("--save_masks", action="store_true", help="save prediction masks as PNG")
parser.add_argument("--use_tta", action="store_true", default=True,
                    help="use Test Time Augmentation")
parser.add_argument("--use_amp", action="store_true", default=True,
                    help="use automatic mixed precision for faster inference")
args = parser.parse_args()


def encode_rle(mask: np.ndarray, pos_value: int = 255) -> str:
    """
    Run Length Encoding for mask.
    Competition-provided encoding function.
    
    Args:
        mask: Binary mask (H, W) with values 0 and pos_value
        pos_value: The value representing positive class (default 255)
    
    Returns:
        RLE encoded string
    """
    binary = (mask == pos_value).astype(np.uint8)
    pixels = binary.T.flatten()  # Column-major order (Fortran style)
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(x) for x in runs)


def load_test_data(data_root):
    """
    Load test image paths
    """
    test_img_dir = os.path.join(data_root, 'test', 'images')
    
    image_files = sorted([f for f in os.listdir(test_img_dir) 
                          if f.endswith('.jpg') or f.endswith('.png')])
    
    image_paths = [os.path.join(test_img_dir, f) for f in image_files]
    
    return image_paths, image_files


class TestTimeAugmentation:
    """
    Test Time Augmentation for better predictions.
    Applies multiple augmentations and averages the results.
    """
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
        """Single forward pass with optional AMP"""
        if self.use_amp:
            with get_autocast_context():
                return self.model(image_tensor)
        return self.model(image_tensor)
    
    def predict_with_tta(self, image_pil, original_size):
        """
        Apply TTA and return averaged prediction.
        
        Augmentations:
        1. Original
        2. Horizontal flip
        3. Vertical flip
        4. Horizontal + Vertical flip
        5. 90 degree rotation (optional)
        """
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
            # Flip back
            pred = torch.flip(pred, dims=[3])
        predictions.append(pred)
        
        # Vertical flip
        img_vflip = image_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        img_tensor = self.transform(img_vflip).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            # Flip back
            pred = torch.flip(pred, dims=[2])
        predictions.append(pred)
        
        # Horizontal + Vertical flip
        img_hvflip = image_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        img_tensor = self.transform(img_hvflip).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self._predict(img_tensor)
            pred = torch.sigmoid(pred)
            # Flip back
            pred = torch.flip(pred, dims=[2, 3])
        predictions.append(pred)
        
        # Average all predictions
        avg_pred = torch.stack(predictions).mean(dim=0)
        
        # Resize to original size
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


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = SAM3UNet(checkpoint_path=None, img_size=args.img_size).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()
    model.upa_enabled = True  # Enable UPA for sharp edges during inference
    
    # Load test data
    print("\nLoading test data...")
    image_paths, image_files = load_test_data(args.data_root)
    print(f"Found {len(image_paths)} test images")
    
    # Create TTA predictor
    tta = TestTimeAugmentation(model, device, args.img_size, args.use_amp)
    
    # Create output directories
    os.makedirs(args.output_path, exist_ok=True)
    if args.save_masks:
        mask_dir = os.path.join(args.output_path, 'masks')
        os.makedirs(mask_dir, exist_ok=True)
    
    # Inference
    submissions = []
    
    print(f"\nRunning inference (TTA: {args.use_tta})...")
    for img_path, img_name in tqdm(zip(image_paths, image_files), total=len(image_paths)):
        # Load image
        with open(img_path, 'rb') as f:
            image = Image.open(f).convert('RGB')
        original_size = (image.size[1], image.size[0])  # (H, W)
        
        # Predict with or without TTA
        if args.use_tta:
            pred_array = tta.predict_with_tta(image, original_size)
        else:
            pred_array = tta.predict_single(image, original_size)
        
        # Binarize prediction
        pred_binary = (pred_array > args.threshold).astype(np.uint8) * 255
        
        # Encode RLE
        rle = encode_rle(pred_binary, pos_value=255)
        
        # If no pothole detected, leave rle empty
        if pred_binary.sum() == 0:
            rle = ""
        
        submissions.append({
            'ImageId': img_name,
            'rle': rle
        })
        
        # Save mask if requested
        if args.save_masks:
            mask_path = os.path.join(mask_dir, img_name.replace('.jpg', '.png'))
            Image.fromarray(pred_binary).save(mask_path)
    
    # Save submission CSV
    submission_path = os.path.join(args.output_path, 'submission.csv')
    with open(submission_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['ImageId', 'rle'])
        writer.writeheader()
        for sub in submissions:
            writer.writerow(sub)
    
    print(f"\nSubmission file saved to: {submission_path}")
    print(f"Total images processed: {len(submissions)}")
    
    # Statistics
    num_with_pothole = sum(1 for s in submissions if s['rle'] != "")
    num_without_pothole = len(submissions) - num_with_pothole
    print(f"\nPrediction Statistics:")
    print(f"  Images with pothole: {num_with_pothole}")
    print(f"  Images without pothole: {num_without_pothole}")
    
    # Save inference config
    config_path = os.path.join(args.output_path, 'inference_config.txt')
    with open(config_path, 'w') as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Image Size: {args.img_size}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write(f"TTA Enabled: {args.use_tta}\n")
        f.write(f"AMP Enabled: {args.use_amp}\n")
        f.write(f"Total Images: {len(submissions)}\n")
        f.write(f"Images with pothole: {num_with_pothole}\n")
        f.write(f"Images without pothole: {num_without_pothole}\n")
    
    print(f"\nDone! Submit '{submission_path}' to the competition.")


if __name__ == "__main__":
    main(args)
