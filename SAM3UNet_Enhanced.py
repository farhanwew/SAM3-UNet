import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_   
from sam3.model.vitdet import ViT


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling
    Membantu model menangkap objek dengan berbagai ukuran (multi-scale)
    """
    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()
        self.atrous_block1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.atrous_block6 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.atrous_block12 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.atrous_block18 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        size = x.shape[-2:]
        x1 = self.atrous_block1(x)
        x2 = self.atrous_block6(x)
        x3 = self.atrous_block12(x)
        x4 = self.atrous_block18(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=size, mode='bilinear', align_corners=True)
        x = torch.cat([x1, x2, x3, x4, x5], dim=1)
        return self.conv_out(x)


class AttentionGate(nn.Module):
    """
    Attention Gate
    Memfilter fitur dari encoder agar fokus pada wilayah objek saja
    """
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_l = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, l):
        g1 = self.W_g(g)
        l1 = self.W_l(l)
        psi = self.relu(g1 + l1)
        psi = self.psi(psi)
        return l * psi


class LightBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4),
            nn.GELU()
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(in_channels//2, out_channels, 1),
            nn.BatchNorm2d(out_channels),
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
    """Upscaling then attention gating then double conv"""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.att = AttentionGate(F_g=in_channels, F_l=skip_channels, F_int=skip_channels // 2)
        self.conv = LightBlock(in_channels + skip_channels, out_channels)

    def forward(self, x1, x2=None):
        x1 = self.up(x1)
        if x2 is not None:
            # Padding x2 to match x1 size if needed
            diffY = x1.size()[2] - x2.size()[2]
            diffX = x1.size()[3] - x2.size()[3]
            if diffY != 0 or diffX != 0:
                x2 = F.pad(x2, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
            
            # Apply Attention Gate
            x2 = self.att(g=x1, l=x2)
            x = torch.cat([x1, x2], dim=1)
        else:
            x = x1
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
        return_interm_layers=True,  # Mengaktifkan multi-scale fitur asli
        bias_patch_embed=False,
        compile_mode=None,
    )


class SAM3UNet(nn.Module):
    def __init__(self, checkpoint_path=None, img_size=336) -> None:
        super(SAM3UNet, self).__init__()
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
        self.reduce1 = nn.Conv2d(1024, 128, 1)
        self.reduce2 = nn.Conv2d(1024, 128, 1)
        self.reduce3 = nn.Conv2d(1024, 128, 1)
        self.reduce4 = nn.Conv2d(1024, 256, 1)
        
        # ASPP at the bottleneck
        self.aspp = ASPP(256, 256)
        
        # Enhanced Decoder with Attention
        self.up3 = Up(in_channels=256, skip_channels=128, out_channels=128)
        self.up2 = Up(in_channels=128, skip_channels=128, out_channels=128)
        self.up1 = Up(in_channels=128, skip_channels=128, out_channels=128)
        self.up0 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            LightBlock(128, 64)
        )
        
        self.head = nn.Conv2d(64, 1, 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        # Mengambil fitur multi-scale dari blok 7, 15, 23, 31
        features = self.sam3_vit(x)  
        
        # Proyeksi ke resolusi yang sesuai
        x1 = F.interpolate(self.reduce1(features[0]), size=(H//4, W//4), mode='bilinear', align_corners=True)
        x2 = F.interpolate(self.reduce2(features[1]), size=(H//8, W//8), mode='bilinear', align_corners=True)
        x3 = F.interpolate(self.reduce3(features[2]), size=(H//16, W//16), mode='bilinear', align_corners=True)
        x4 = F.interpolate(self.reduce4(features[3]), size=(H//32, W//32), mode='bilinear', align_corners=True)
        
        # Bottleneck ASPP
        x4 = self.aspp(x4)
        
        # Progressive Upsampling dengan Attention
        x = self.up3(x4, x3)  # -> 1/16
        x = self.up2(x, x2)   # -> 1/8
        x = self.up1(x, x1)   # -> 1/4
        x = self.up0(x)       # -> 1/2
        
        # Final head
        out = self.head(x)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=True)
        return out

    
if __name__ == "__main__":
    # Test model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SAM3UNet(img_size=336).to(device).eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 336, 336).to(device)
        out = model(x)
        print(f"Input: {x.shape}")
        print(f"Output: {out.shape}")
        print("Model created successfully!")
