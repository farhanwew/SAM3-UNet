import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from timm.layers import trunc_normal_
except ImportError:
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
        return_interm_layers=True,  # Get features from blocks 7, 15, 23, 31
        bias_patch_embed=False,
        compile_mode=None,
    )


class SAM3UNet_UPA(nn.Module):
    """
    SAM3-UNet with Pure UPA Decoder.
    
    Architecture:
        1. SAM3 ViT backbone extracts 4 depth features (blocks 7,15,23,31)
           at the same spatial resolution (img_size // patch_size).
        2. Channel reduction (1024 -> 128) for each feature.
        3. Concatenation + fusion conv to merge multi-depth semantics.
        4. UPA (Learnable Anisotropic JBU) upsamples from ViT resolution to 
           full resolution using the original RGB image as guide.
        5. 1x1 conv segmentation head.
    """
    PATCH_SIZE = 14

    def __init__(self, checkpoint_path=None, img_size=336) -> None:
        super(SAM3UNet_UPA, self).__init__()
        self.img_size = img_size
        
        # --- Backbone ---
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
        
        # Wrap blocks with adapters (learnable prompt tuning)
        blocks = []
        for block in self.sam3_vit.blocks:
            blocks.append(Adapter(block))
        self.sam3_vit.blocks = nn.Sequential(*blocks)
        
        # --- Channel Reduction (1024 -> 128 for each depth feature) ---
        embed_dim = 1024
        reduced_dim = 128
        self.reduce1 = nn.Conv2d(embed_dim, reduced_dim, 1)  # Block 7 (shallow)
        self.reduce2 = nn.Conv2d(embed_dim, reduced_dim, 1)  # Block 15
        self.reduce3 = nn.Conv2d(embed_dim, reduced_dim, 1)  # Block 23
        self.reduce4 = nn.Conv2d(embed_dim, reduced_dim, 1)  # Block 31 (deep)
        
        # --- Multi-Depth Fusion ---
        # Concatenate 4 reduced features -> fuse to single representation
        self.fusion = nn.Sequential(
            nn.Conv2d(reduced_dim * 4, reduced_dim, 1),
            nn.BatchNorm2d(reduced_dim),
            nn.GELU(),
        )
        
        # --- UPA Decoder ---
        # Compute ViT feature spatial resolution and UPA scale
        Hv = img_size // self.PATCH_SIZE  # e.g., 336//14=24, 512//14=36
        
        # Ensure integer scale: pick scale so that Hv * scale = img_size
        # If not perfectly divisible, we'll resize ViT features to make it work
        upa_scale = img_size // Hv  # e.g., 336//24=14, 512//36≈14
        Hl_upa = img_size // upa_scale  # Adjusted LR size for UPA
        
        self.upa_scale = upa_scale
        self.Hl_upa = Hl_upa
        self.Wl_upa = Hl_upa  # Square
        
        self.upa_decoder = LearnablePixelwiseAnisoJBU(
            Hl=self.Hl_upa,
            Wl=self.Wl_upa,
            scale=self.upa_scale,
            feat_lr_channels=reduced_dim,
        )
        
        # --- Segmentation Head ---
        self.head = nn.Conv2d(reduced_dim, 1, 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        guide_hr = x  # Original RGB image as guide for UPA
        
        # 1. Extract multi-depth features from ViT
        features = self.sam3_vit(x)  # 4 features from blocks 7, 15, 23, 31
        
        # 2. Channel reduction for each depth feature
        f1 = self.reduce1(features[0])  # (B, 128, Hv, Wv) - shallow
        f2 = self.reduce2(features[1])  # (B, 128, Hv, Wv)
        f3 = self.reduce3(features[2])  # (B, 128, Hv, Wv)
        f4 = self.reduce4(features[3])  # (B, 128, Hv, Wv) - deep
        
        # 3. Resize to UPA's expected LR resolution if needed
        #    (handles cases where img_size isn't perfectly divisible by patch_size)
        target_lr_size = (self.Hl_upa, self.Wl_upa)
        if f1.shape[2:] != target_lr_size:
            f1 = F.interpolate(f1, size=target_lr_size, mode='bilinear', align_corners=False)
            f2 = F.interpolate(f2, size=target_lr_size, mode='bilinear', align_corners=False)
            f3 = F.interpolate(f3, size=target_lr_size, mode='bilinear', align_corners=False)
            f4 = F.interpolate(f4, size=target_lr_size, mode='bilinear', align_corners=False)
        
        # 4. Fuse multi-depth features
        fused = torch.cat([f1, f2, f3, f4], dim=1)  # (B, 512, Hl, Wl)
        fused = self.fusion(fused)                     # (B, 128, Hl, Wl)
        
        # 5. UPA upsampling: LR features -> HR, guided by original image
        #    Resize guide to exact UPA output size (Hl * scale, Wl * scale)
        upa_target_h = self.Hl_upa * self.upa_scale
        upa_target_w = self.Wl_upa * self.upa_scale
        if guide_hr.shape[2] != upa_target_h or guide_hr.shape[3] != upa_target_w:
            guide_hr = F.interpolate(guide_hr, size=(upa_target_h, upa_target_w), 
                                     mode='bilinear', align_corners=False)
        
        hr_features = self.upa_decoder(fused, guide_hr)  # (B, 128, Hh, Wh)
        
        # 6. Segmentation head
        out = self.head(hr_features)  # (B, 1, Hh, Wh)
        
        # 7. Resize to exact input size if UPA output differs slightly
        if out.shape[2] != H or out.shape[3] != W:
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        
        return out

    
if __name__ == "__main__":
    # Test model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    IMG_SIZE = 336 
    B = 2

    model = SAM3UNet_UPA(img_size=IMG_SIZE).to(device).eval()
    with torch.no_grad():
        x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE).to(device)
        out = model(x)
        print(f"Input: {x.shape}")
        print(f"Output: {out.shape}")
        assert out.shape == (B, 1, IMG_SIZE, IMG_SIZE), f"Expected ({B},1,{IMG_SIZE},{IMG_SIZE}), got {out.shape}"
        print("SAM3UNet_UPA model created and forward pass tested successfully!")
