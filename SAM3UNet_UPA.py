"""
SAM3-UNet + UPA (Paper-Style)

Training:  identical to SAM3UNet (bilinear final upsample, fast)
Inference: UPA per-image fitting replaces final bilinear (edge-sharp)

UPA reference: Upsample-Anything (Seo et al., 2025)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_

from sam3.model.vitdet import ViT

# Import original UPA class (batch=1, paper implementation)
import sys
import os
_upa_src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Upsample-Anything_Pytorch', 'src')
if os.path.isdir(_upa_src_dir) and _upa_src_dir not in sys.path:
    sys.path.insert(0, _upa_src_dir)
from upsample_anything import LearnablePixelwiseAnisoJBU_NoParent as _UPAModule


# ==================== UNet Decoder Components (from SAM3UNet.py) ====================

class LightBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4, 1),
            nn.GELU()
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(in_channels//2, out_channels, 1),
            nn.BatchNorm2d(out_channels, 1),
            nn.GELU()
        )
        self.dw1 = nn.Sequential(
            nn.Conv2d(in_channels//8, in_channels//8, kernel_size=3, stride=1, padding=1, groups=in_channels//8),
            nn.BatchNorm2d(in_channels//8),
            nn.GELU()
        )
        self.dw2 = nn.Sequential(
            nn.Conv2d(in_channels//8, in_channels//8, kernel_size=3, stride=1, padding=1, groups=in_channels//8),
            nn.BatchNorm2d(in_channels//8),
            nn.GELU()
        )

    def forward(self, x):
        x = self.conv_in(x)
        x1, x2 = torch.split(x, x.shape[1]//2, 1)
        x3 = self.dw1(x2)
        x4 = self.dw2(x3)
        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.conv_out(x)
        return x


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = LightBlock(in_channels, out_channels)

    def forward(self, x1, x2=None):
        if x2 is not None:
            diffY = x1.size()[2] - x2.size()[2]
            diffX = x1.size()[3] - x2.size()[3]
            x2 = F.pad(x2, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
            x = torch.cat([x1, x2], dim=1)
        else:
            x = x1
        x = self.up(x)
        return self.conv(x)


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
    """Create ViT backbone (identical to SAM3UNet)."""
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
        return_interm_layers=False,  # Only last layer (same as SAM3UNet)
        bias_patch_embed=False,
        compile_mode=None,
    )


# ==================== Model ====================

class SAM3UNet_UPA(nn.Module):
    """
    SAM3-UNet with UPA (paper-style).
    
    Training:  UNet decoder + bilinear upsample (fast, same as SAM3UNet)
    Inference: UNet decoder + UPA per-image fitting (edge-sharp)
    """
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, checkpoint_path=None, img_size=336,
                 upa_steps=50, upa_lr=0.1):
        super(SAM3UNet_UPA, self).__init__()
        self.upa_steps = upa_steps
        self.upa_lr = upa_lr
        self.upa_enabled = False  # Set True for final inference only
        
        # === ViT Backbone (identical to SAM3UNet) ===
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
            blocks.append(Adapter(block))
        self.sam3_vit.blocks = nn.Sequential(*blocks)
        
        # === UNet Decoder (identical to SAM3UNet) ===
        self.reduce1 = nn.Conv2d(1024, 128, 1)
        self.reduce2 = nn.Conv2d(1024, 128, 1)
        self.reduce3 = nn.Conv2d(1024, 128, 1)
        self.reduce4 = nn.Conv2d(1024, 128, 1)
        self.up1 = Up(256, 128)
        self.up2 = Up(256, 128)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 128)
        self.head = nn.Conv2d(128, 1, 1)
    
    def forward(self, x):
        B, C, H, W = x.shape
        guide = x  # Save for UPA
        
        # === Encoder + Decoder (identical to SAM3UNet.forward) ===
        x = self.sam3_vit(x)[-1]
        x1 = F.interpolate(self.reduce1(x), size=(H//4, W//4), mode='bilinear')
        x2 = F.interpolate(self.reduce2(x), size=(H//8, W//8), mode='bilinear')
        x3 = F.interpolate(self.reduce3(x), size=(H//16, W//16), mode='bilinear')
        x4 = F.interpolate(self.reduce4(x), size=(H//32, W//32), mode='bilinear')
        x = self.up4(x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        out = self.head(x)
        
        # === Final Upsampling ===
        if self.training or not self.upa_enabled:
            # Training + validation: bilinear (fast)
            out = F.interpolate(out, size=(H, W), mode='bilinear')
        else:
            # Final inference with upa_enabled=True: UPA fitting (edge-sharp)
            out = self._upa_upsample(out, guide)
        
        return out
    
    def _upa_upsample(self, lr_mask, guide_hr):
        """
        UPA per-image fitting following the paper exactly.
        
        For each image: create fresh JBU → fit 50 steps → upsample mask.
        Reference: Upsample-Anything_Pytorch/src/upsample_anything.py UPA()
        """
        B, _, Hl, Wl = lr_mask.shape
        _, _, H, W = guide_hr.shape
        scale = H // Hl
        dev = lr_mask.device
        
        # Denormalize guide to [0,1] range (paper uses [0,1])
        mean = torch.tensor(self._MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self._STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        
        # Free GPU memory before UPA fitting (model forward already done)
        torch.cuda.empty_cache()
        
        results = []
        for i in range(B):
            mask_i = lr_mask[i:i+1].detach().float()
            guide_i = (guide_hr[i:i+1].detach().float() * std + mean).clamp(0, 1)
            
            # Resize guide to exact Hl*scale if needed
            Hh, Wh = Hl * scale, Wl * scale
            if guide_i.shape[2] != Hh or guide_i.shape[3] != Wh:
                guide_i = F.interpolate(guide_i, size=(Hh, Wh), mode='bilinear', align_corners=False)
            
            # --- UPA fitting (following paper exactly) ---
            # R_max=4 (K=81) instead of 8 (K=289) to save ~4x memory
            # eval_Nn_chunk=9 for small neighbor batches
            upa = _UPAModule(Hl=Hl, Wl=Wl, scale=scale, R_max=8, eval_Nn_chunk=9).to(dev)
            upa.train()
            
            opt = torch.optim.Adam(upa.parameters(), lr=self.upa_lr)
            max_sched = 5100
            gamma = (1e-9 / self.upa_lr) ** (1.0 / max_sched)
            scheduler = LambdaLR(opt, lr_lambda=lambda step: gamma ** step)
            
            try:
                scaler = torch.amp.GradScaler('cuda', enabled=True)
            except TypeError:
                scaler = torch.cuda.amp.GradScaler(enabled=True)
            
            lr_guide = F.interpolate(guide_i, size=(Hl, Wl), mode='bicubic', align_corners=False)
            
            with torch.enable_grad():
                for step in range(self.upa_steps):
                    opt.zero_grad(set_to_none=True)
                    try:
                        ctx = torch.amp.autocast('cuda', enabled=True, dtype=torch.float16)
                    except TypeError:
                        ctx = torch.cuda.amp.autocast(enabled=True, dtype=torch.float16)
                    with ctx:
                        recon = upa(lr_guide, guide_i)
                        loss = F.l1_loss(recon, guide_i)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    scheduler.step()
            
            # --- Upsample mask with fitted parameters ---
            upa.eval()
            with torch.no_grad():
                try:
                    ctx = torch.amp.autocast('cuda', enabled=True, dtype=torch.float16)
                except TypeError:
                    ctx = torch.cuda.amp.autocast(enabled=True, dtype=torch.float16)
                with ctx:
                    hr_mask = upa(mask_i, guide_i)
            
            if hr_mask.shape[2] != H or hr_mask.shape[3] != W:
                hr_mask = F.interpolate(hr_mask, size=(H, W), mode='bilinear', align_corners=False)
            
            results.append(hr_mask)
            
            # Cleanup per-image UPA to free memory
            del upa, opt, scaler, scheduler, lr_guide, guide_i, mask_i
            torch.cuda.empty_cache()
        
        return torch.cat(results, dim=0)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    IMG_SIZE = 336
    B = 1
    model = SAM3UNet_UPA(img_size=IMG_SIZE).to(device)
    
    model.train()
    x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE).to(device)
    out = model(x)
    print(f"Training  - Input: {x.shape}, Output: {out.shape}")
    
    model.eval()
    with torch.no_grad():
        out = model(x)
        print(f"Inference - Input: {x.shape}, Output: {out.shape}")
    print("SAM3UNet_UPA test passed!")
