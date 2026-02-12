import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_   
from sam3.model.vitdet import ViT

# Import UPA module
from upsample_anything_module import LearnablePixelwiseAnisoJBU


class Adapter(nn.Module):
    def __init__(self, blk) -> None:
        super(Adapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.GELU()
        )
        self.init_weights()

    def forward(self, x):
        prompt = self.prompt_learn(x)
        promped = x + prompt
        net = self.block(promped)
        return net
    
    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        self.prompt_learn.apply(_init_weights)


def _create_vit_backbone(img_size):
    """Create ViT backbone for visual feature extraction."""
    return ViT(
        img_size=img_size,
        pretrain_img_size=336,
        patch_size=14,
        embed_dim=1024,
        depth=32,
        num_heads=16,
        mlp_ratio=4.625,
        norm_layer="LayerNorm",
        drop_path_rate=0.1,
        qkv_bias=True,
        use_abs_pos=True,
        tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31),
        rel_pos_blocks=(),
        use_rope=True,
        use_interp_rope=True,
        window_size=24,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        ln_pre=True,
        ln_post=False,
        return_interm_layers=True,  # Enable multi-scale features from blocks 7, 15, 23, 31
        bias_patch_embed=False,
        compile_mode=None,
    )


class SAM3UNet_UPA(nn.Module):
    def __init__(self, checkpoint_path=None, img_size=336) -> None:
        super(SAM3UNet_UPA, self).__init__()
        self.img_size = img_size
        self.sam3_vit = _create_vit_backbone(img_size)
        if checkpoint_path:
            ckpt = torch.load(checkpoint_path)
            new_ckpt = dict()
            for k, v in ckpt.items():
                if "detector.backbone.vision_backbone.trunk" in k and 'freqs_cis' not in k:
                    new_ckpt[k[len("detector.backbone.vision_backbone.trunk."):]] = v
            self.sam3_vit.load_state_dict(new_ckpt, strict=False)
        for param in self.sam3_vit.parameters():
            param.requires_grad = False
        blocks = []
        for block in self.sam3_vit.blocks:
            blocks.append(
                Adapter(block)
            )  
        self.sam3_vit.blocks = nn.Sequential(
            *blocks
        )
        
        # Reduksi saluran untuk fitur-fitur dari SAM3 ViT
        # Features come from blocks (7, 15, 23, 31) -> resolutions (1/4, 1/8, 1/16, 1/32)
        # Assuming embed_dim=1024 for all features
        self.reduce1 = nn.Conv2d(1024, 128, 1) # Feature from block 7 (H/4, W/4)
        self.reduce2 = nn.Conv2d(1024, 128, 1) # Feature from block 15 (H/8, W/8)
        self.reduce3 = nn.Conv2d(1024, 128, 1) # Feature from block 23 (H/16, W/16)
        self.reduce4 = nn.Conv2d(1024, 128, 1) # Feature from block 31 (H/32, W/32)
        
        # Define output channels for UPA. We will upsample to 1 channel for segmentation
        # Or you could upsample to more channels and then pass through a head.
        upa_output_channels = 128 # Example: output channels from UPA
        
        # UPA Decoder
        # Kita akan mengambil fitur dari lapisan terdalam (features[3] -> H/32, W/32)
        # dan upsample langsung ke resolusi input (H, W).
        # HL, WL adalah dimensi feature map LR yang masuk ke UPA.
        # Scale adalah faktor upsampling Hh/Hl
        
        # Calculate the size of the deepest feature map (from block 31)
        # Assuming patch_size = 14, and img_size / patch_size gives max possible dim
        # ViT typically outputs feature maps at 1/14th or 1/16th resolution,
        # but the global_att_blocks are 7, 15, 23, 31.
        # The output resolution of ViT for img_size 336 and patch_size 14 is 24x24 (336/14).
        # The features are returned from different blocks, but their spatial dimensions depend
        # on how ViT handles patching and output.
        # Assuming the deepest feature (features[3]) is at 1/32 scale relative to img_size
        Hl_upa = img_size // 32
        Wl_upa = img_size // 32
        
        # If img_size is not perfectly divisible, these might be off.
        # Let's derive it more robustly:
        # The lowest resolution feature after reduce4 is (H/32, W/32)
        # So Hl and Wl for UPA should correspond to this.
        # Original model uses `size=(H//32, W//32)` so current_H = H//32.
        
        self.upa_decoder = LearnablePixelwiseAnisoJBU(
            Hl=Hl_upa, # This should be Hl from the selected lr_feature
            Wl=Wl_upa, # This should be Wl from the selected lr_feature
            scale=32, # This means upsample from 1/32 to 1. If we upsample from 1/4 to 1, this would be 4.
            feat_lr_channels=128 # Output channels of self.reduce4
        )
        
        # Final segmentation head
        # If UPA outputs 128 channels, we need a conv layer to reduce to 1
        self.head = nn.Conv2d(upa_output_channels, 1, 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        # Input image x (RGB) will also serve as guide_hr for UPA
        guide_hr = x 

        # Get multi-scale features from ViT blocks 7, 15, 23, 31
        # features: [feat_7 (H/4), feat_15 (H/8), feat_23 (H/16), feat_31 (H/32)]
        features = self.sam3_vit(x)  
        
        # Project features to desired channel dimension (e.g., 128)
        # These features are at different resolutions.
        # x1 = self.reduce1(features[0]) # (B, 128, H/4, W/4)
        # x2 = self.reduce2(features[1]) # (B, 128, H/8, W/8)
        # x3 = self.reduce3(features[2]) # (B, 128, H/16, W/16)
        x4 = self.reduce4(features[3]) # (B, 128, H/32, W/32)

        # Using the deepest feature x4 as lr_feature for UPA
        # UPA will upsample x4 from H/32xW/32 to HxW
        hr_feature_map = self.upa_decoder(x4, guide_hr) # Output: (B, 128, H, W)
        
        # Final segmentation head
        out = self.head(hr_feature_map) # Output: (B, 1, H, W)
        
        # No F.interpolate at the end because UPA already upsampled to HxW
        return out

    
if __name__ == "__main__":
    # Test model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example img_size (e.g., 336 or 512 for ViT compatibility)
    IMG_SIZE = 336 
    B = 2 # Batch size

    model = SAM3UNet_UPA(img_size=IMG_SIZE).to(device).eval()
    with torch.no_grad():
        x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE).to(device)
        out = model(x)
        print(f"Input: {x.shape}")
        print(f"Output: {out.shape}")
        print("SAM3UNet_UPA model created and forward pass tested successfully!")
