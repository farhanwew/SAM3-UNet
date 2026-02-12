import math
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


# ==============================================================================
# Adaptasi Kode dari Upsample Anything Repository (arXiv:2511.16301v2)
# ==============================================================================

# Fungsi-fungsi utilitas ini diambil langsung dari upsample_anything.py
@torch.no_grad()
def _build_offsets(R_max: int, device: torch.device):
    """Return flattened neighbor offsets within square radius R_max."""
    offs = torch.arange(-R_max, R_max + 1, device=device)
    dY, dX = torch.meshgrid(offs, offs, indexing='ij')
    return dY.reshape(-1), dX.reshape(-1)  # [K], [K]


def _tanh_bound_pi(raw: torch.Tensor):
    """Map R -> (-pi, pi) smoothly."""
    return math.pi * torch.tanh(raw)


def gather_lr_scalar_general(map_lr: torch.Tensor, Ui: torch.Tensor, Vi: torch.Tensor):
    """
    map_lr: [B,1,Hl,Wl] or [B,Hl,Wl]
    Ui, Vi: [B, Bn, Hh, Wh] integer indices
    return: [B, Bn, Hh, Wh] gathered values
    """
    B, _, Hl, Wl = map_lr.shape
    flat = Hl * Wl
    
    # Reshape map_lr to [B, flat]
    map_lr_reshaped = map_lr.view(B, flat)
    
    # Reshape Ui, Vi to [B, Bn*Hh*Wh]
    Ui_reshaped = Ui.view(B, -1)
    Vi_reshaped = Vi.view(B, -1)
    
    # Calculate flat indices [B, Bn*Hh*Wh]
    idx = (Ui_reshaped * Wl + Vi_reshaped).long()
    
    # Use torch.gather for batch-wise gathering
    vals = torch.gather(map_lr_reshaped, 1, idx)
    
    return vals.view(B, Ui.shape[1], Ui.shape[2], Ui.shape[3]) # [B, Bn, Hh, Wh]


def gs_jbu_aniso_noparent(
    feat_lr: torch.Tensor,     # [B,C,Hl,Wl], float16/float32 (cuda)
    guide_hr: torch.Tensor,    # [B,3,Hh,Wh], float32 (cuda)
    scale: int,
    sigma_x_map: torch.Tensor, # [B,1,Hl,Wl], float32
    sigma_y_map: torch.Tensor, # [B,1,Hl,Wl], float32
    theta_map: torch.Tensor,   # [B,1,Hl,Wl], float32 (radians)
    sigma_r_map: torch.Tensor, # [B,1,Hl,Wl], float32
    R_max: int = 4,
    alpha_dyn: float = 2.0,
    C_chunk: int = 512,
    Nn_chunk: int = 81,
    center_mode: str = "nearest",  # "nearest" | "floor"
    use_autocast: bool = True,
):
    B, C, Hl, Wl = feat_lr.shape
    _, _, Hh, Wh = guide_hr.shape

    dev = feat_lr.device
    dtype_feat = feat_lr.dtype
    dtype_acc = torch.float32 # Accumulation in float32 for stability

    # HR grid coordinates
    y = torch.arange(Hh, device=dev, dtype=torch.float32)
    x = torch.arange(Wh, device=dev, dtype=torch.float32)
    Y, X = torch.meshgrid(y, x, indexing='ij')  # [Hh,Wh]

    # Map HR coordinates to LR grid
    u = (Y + 0.5) / scale - 0.5
    v = (X + 0.5) / scale - 0.5

    # Determine center of LR pixel
    if center_mode == "nearest":
        uc = torch.round(u).clamp(0, Hl - 1).to(torch.long)
        vc = torch.round(v).clamp(0, Wl - 1).to(torch.long)
    elif center_mode == "floor":
        uc = torch.floor(u).clamp(0, Hl - 1).to(torch.long)
        vc = torch.floor(v).clamp(0, Wl - 1).to(torch.long)
    else:
        raise ValueError("center_mode must be 'nearest' or 'floor'")

    # dynamic radius from (upsampled) sigma_e = max(sx,sy)
    sigma_eff = torch.maximum(sigma_x_map, sigma_y_map)  # [B,1,Hl,Wl]
    sigma_eff_hr = F.interpolate(sigma_eff, (Hh, Wh), mode='bilinear', align_corners=False)
    R_map = torch.ceil(alpha_dyn * sigma_eff_hr).clamp_(min=1, max=R_max).to(torch.int64)  # [B,1,Hh,Wh]

    dY_all, dX_all = _build_offsets(R_max, dev)
    K = dY_all.numel()

    # Initialize accumulators
    num_s = torch.zeros(B, C, Hh, Wh, device=dev, dtype=dtype_acc)
    den_s = torch.zeros(B,    Hh, Wh, device=dev, dtype=dtype_acc)
    m     = torch.full((B, Hh, Wh), float("-inf"), device=dev, dtype=dtype_acc)

    guide32 = guide_hr.to(torch.float32, copy=False)
    # Ensure sigma maps are compatible with batching for gather_lr_scalar_general
    sx_map32 = sigma_x_map.to(torch.float32, copy=False).repeat(1, 1, 1, 1) # [B,1,Hl,Wl]
    sy_map32 = sigma_y_map.to(torch.float32, copy=False).repeat(1, 1, 1, 1)
    th_map32 = theta_map.to(torch.float32, copy=False).repeat(1, 1, 1, 1)
    sr_map32 = sigma_r_map.to(torch.float32, copy=False).repeat(1, 1, 1, 1)
    
    # Repeat uc and vc for batch dimension
    uc_b = uc.unsqueeze(0).repeat(B, 1, 1) # [B, Hh, Wh]
    vc_b = vc.unsqueeze(0).repeat(B, 1, 1) # [B, Hh, Wh]

    # Convert to flat feature for index_select (once per batch)
    feat_flat_b = feat_lr.permute(0, 2, 3, 1).reshape(B, Hl * Wl, C).contiguous() # [B, flat, C]

    guide_lr = F.interpolate(guide32, size=(Hl, Wl), mode='bilinear', align_corners=False)  # [B,3,Hl,Wl]
    
    autocast_ctx = torch.cuda.amp.autocast(enabled=use_autocast, dtype=torch.float16)

    with autocast_ctx:
        for n0 in range(0, K, Nn_chunk):
            n1 = min(n0 + Nn_chunk, K)
            dY = dY_all[n0:n1].view(-1, 1, 1, 1)  # [Bn_chunk,1,1,1]
            dX = dX_all[n0:n1].view(-1, 1, 1, 1)
            Bn_chunk = dY.shape[0]

            Ui_chunk = torch.clamp(uc_b.unsqueeze(1) + dY, 0, Hl - 1) # [B, Bn_chunk, Hh, Wh]
            Vi_chunk = torch.clamp(vc_b.unsqueeze(1) + dX, 0, Wl - 1) # [B, Bn_chunk, Hh, Wh]

            # mask for R_map (batch-wise)
            rad2 = (dY ** 2 + dX ** 2) # [Bn_chunk, 1, 1, 1]
            mask_b = (rad2 <= (R_map.unsqueeze(1) ** 2)) # [B, Bn_chunk, Hh, Wh]
            
            cy = (Ui_chunk.to(torch.float32) + 0.5) * scale - 0.5
            cx = (Vi_chunk.to(torch.float32) + 0.5) * scale - 0.5
            dx = X.unsqueeze(0).unsqueeze(1) - cx # [B, Bn_chunk, Hh, Wh]
            dy = Y.unsqueeze(0).unsqueeze(1) - cy

            sx = gather_lr_scalar_general(sx_map32, Ui_chunk, Vi_chunk).clamp_min(1e-6)  # [B, Bn_chunk, Hh, Wh]
            sy = gather_lr_scalar_general(sy_map32, Ui_chunk, Vi_chunk).clamp_min(1e-6)
            th = gather_lr_scalar_general(th_map32, Ui_chunk, Vi_chunk)
            sr = gather_lr_scalar_general(sr_map32, Ui_chunk, Vi_chunk).clamp_min(1e-6)

            cos_t, sin_t = torch.cos(th), torch.sin(th)
            x_p = dx * cos_t + dy * sin_t
            y_p = -dx * sin_t + dy * cos_t
            log_ws = -(x_p ** 2) / (2 * sx ** 2 + 1e-8) - (y_p ** 2) / (2 * sy ** 2 + 1e-8)  # [B, Bn_chunk, Hh, Wh]
            
            # Guide data from guide_hr
            g0 = gather_lr_scalar_general(guide_lr[:, 0:1, :, :], Ui_chunk, Vi_chunk) # [B, Bn_chunk, Hh, Wh]
            g1 = gather_lr_scalar_general(guide_lr[:, 1:2, :, :], Ui_chunk, Vi_chunk)
            g2 = gather_lr_scalar_general(guide_lr[:, 2:3, :, :], Ui_chunk, Vi_chunk)

            diff2 = (guide32[:, 0:1, :, :] - g0) ** 2 + (guide32[:, 1:2, :, :] - g1) ** 2 + (guide32[:, 2:3, :, :] - g2) ** 2
            log_wr = -diff2 / (2.0 * sr * sr + 1e-8) # [B, Bn_chunk, Hh, Wh]

            log_w = log_ws + log_wr
            log_w = torch.where(mask_b, log_w, torch.full_like(log_w, float("-inf")))

            m_chunk = torch.max(log_w, dim=1).values # [B, Hh, Wh]
            
            # Handle -inf, if all are -inf, m_chunk will be -inf, which is fine
            valid = torch.isfinite(m_chunk)
            if not valid.any(): # No valid pixels in this chunk across batch
                continue

            m_new = m.clone()
            m_new[valid] = torch.maximum(m[valid], m_chunk[valid])

            delta = (m - m_new).clamp_max(0) # [B, Hh, Wh]
            scale_old = torch.ones_like(den_s)
            scale_old[valid] = torch.exp(delta[valid])
            den_s.mul_(scale_old) # [B, Hh, Wh]
            num_s.mul_(scale_old.unsqueeze(1)) # [B, C, Hh, Wh]

            log_w_shift = log_w - m_new.unsqueeze(1) # [B, Bn_chunk, Hh, Wh]
            log_w_shift[:, ~valid.unsqueeze(1).expand_as(log_w_shift)] = float("-inf") # Set non-valid to -inf
            s = torch.exp(log_w_shift)  # [B, Bn_chunk, Hh, Wh]

            den_s.add_(s.sum(1)) # sum over Bn_chunk -> [B, Hh, Wh]

            # Gather feat_lr based on Ui_chunk, Vi_chunk for all channels C
            # Reshape Ui_chunk, Vi_chunk to [B, Bn_chunk*Hh*Wh]
            idx_flat = (Ui_chunk.view(B, -1) * Wl + Vi_chunk.view(B, -1)).long() # [B, Bn_chunk*Hh*Wh]

            for b_idx in range(B): # Process batch by batch for feature selection
                for c0 in range(0, C, C_chunk):
                    c1 = min(c0 + C_chunk, C)
                    feat_sel_b = torch.gather(feat_flat_b[b_idx], 0, idx_flat[b_idx].unsqueeze(1).expand(-1, c1-c0)) # [Bn_chunk*Hh*Wh, Cc]
                    feat_sel_b = feat_sel_b.view(Bn_chunk, Hh, Wh, c1 - c0) # [Bn_chunk,Hh,Wh,Cc]
                    num_s[b_idx, c0:c1].add_((feat_sel_b * s[b_idx, ..., None]).sum(dim=0).permute(2, 0, 1))

            m = m_new

    out_raw = (num_s / den_s.clamp_min(1e-8).unsqueeze(1)).to(dtype_feat)  # [B,C,Hh,Wh]
    fallback = F.interpolate(feat_lr, size=(Hh, Wh), mode='bilinear', align_corners=False)
    tiny = (den_s < 1e-6).unsqueeze(1) # [B,1,Hh,Wh]
    out = torch.where(tiny, fallback, out_raw)
    return out


class LearnablePixelwiseAnisoJBU(nn.Module):
    """
    Modul UPA yang diadaptasi agar parameternya dapat dilatih end-to-end
    dan menerima input batch.
    """
    def __init__(
        self,
        Hl: int, # Height of LR feature map
        Wl: int, # Width of LR feature map
        scale: int, # Upsampling scale (Hh/Hl)
        feat_lr_channels: int, # Number of channels in LR feature map
        init_sigma: float = 16.0,
        init_sigma_r: float = 0.12,
        R_max: int = 8,
        alpha_dyn: float = 2.0,
        center_mode: str = "nearest",
        eval_C_chunk: int = 128,   
        eval_Nn_chunk: int = 49,   
        use_autocast: bool = True,
    ):
        super().__init__()
        self.scale = int(scale)
        self.R_max = int(R_max)
        self.alpha_dyn = float(alpha_dyn)
        self.center_mode = center_mode
        self.eval_C_chunk = int(eval_C_chunk)
        self.eval_Nn_chunk = int(eval_Nn_chunk)
        self.use_autocast = bool(use_autocast)

        # Parameter yang akan dilatih
        self.sx_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma)),   dtype=torch.float32))
        self.sy_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma)),   dtype=torch.float32))
        self.th_raw = nn.Parameter(torch.zeros( (1, 1, Hl, Wl),                             dtype=torch.float32))
        self.sr_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma_r)), dtype=torch.float32))

        self.feat_lr_channels = feat_lr_channels
        self.Hl = Hl
        self.Wl = Wl

    def forward(self, feat_lr: torch.Tensor, guide_hr: torch.Tensor):
        """
        feat_lr:  [B, C, Hl, Wl]  (LR feature map)
        guide_hr: [B, 3, Hh, Wh]  (HR RGB image, used as guidance)
        return:   [B, C, Hh, Wh] (Upsampled HR feature map)
        """
        # Expand parameters for batch
        B = feat_lr.shape[0]
        sigma_x_map = torch.exp(self.sx_raw).repeat(B, 1, 1, 1) # [B,1,Hl,Wl]
        sigma_y_map = torch.exp(self.sy_raw).repeat(B, 1, 1, 1) # [B,1,Hl,Wl]
        theta_map   = _tanh_bound_pi(self.th_raw).repeat(B, 1, 1, 1) # [B,1,Hl,Wl]
        sigma_r_map = torch.exp(self.sr_raw).repeat(B, 1, 1, 1) # [B,1,Hl,Wl]

        C_in_gs_jbu = feat_lr.shape[1] # Use actual feature map channels

        return gs_jbu_aniso_noparent(
            feat_lr, guide_hr, self.scale,
            sigma_x_map, sigma_y_map, theta_map, sigma_r_map,
            R_max=self.R_max, alpha_dyn=self.alpha_dyn,
            C_chunk=self.eval_C_chunk, Nn_chunk=self.eval_Nn_chunk,
            center_mode=self.center_mode,
            use_autocast=self.use_autocast,
        )


if __name__ == "__main__":
    # Test UPA module
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    B = 2 # Batch size
    Hl, Wl = 24, 24 # LR Feature map size (e.g., from ViT output)
    Hh, Wh = 336, 336 # HR Image size (e.g., 336x336 input to SAM3UNet)
    scale = Hh // Hl # Upsampling scale
    feat_lr_channels = 1024 # Channels of LR feature

    # Dummy LR feature and HR guide image
    feat_lr_test = torch.randn(B, feat_lr_channels, Hl, Wl, device=device, dtype=torch.float32)
    guide_hr_test = torch.randn(B, 3, Hh, Wh, device=device, dtype=torch.float32)

    # Initialize LearnablePixelwiseAnisoJBU
    upa_module = LearnablePixelwiseAnisoJBU(
        Hl=Hl, Wl=Wl, scale=scale, feat_lr_channels=feat_lr_channels
    ).to(device)

    # Test forward pass
    print(f"Input feat_lr shape: {feat_lr_test.shape}")
    print(f"Input guide_hr shape: {guide_hr_test.shape}")

    upa_module.train() # Set to train mode for parameters to be updated
    output_hr_feat = upa_module(feat_lr_test, guide_hr_test)

    print(f"Output hr_feat shape: {output_hr_feat.shape}")
    assert output_hr_feat.shape == (B, feat_lr_channels, Hh, Wh)
    print("LearnablePixelwiseAnisoJBU module test passed!")

    # Test with different channels
    feat_lr_channels_seg = 1 # For segmentation output
    upa_seg_module = LearnablePixelwiseAnisoJBU(
        Hl=Hl, Wl=Wl, scale=scale, feat_lr_channels=feat_lr_channels_seg
    ).to(device)
    feat_lr_seg_test = torch.randn(B, feat_lr_channels_seg, Hl, Wl, device=device, dtype=torch.float32)
    output_seg_feat = upa_seg_module(feat_lr_seg_test, guide_hr_test)
    print(f"Output seg_feat shape: {output_seg_feat.shape}")
    assert output_seg_feat.shape == (B, feat_lr_channels_seg, Hh, Wh)
    print("LearnablePixelwiseAnisoJBU (seg_output) module test passed!")