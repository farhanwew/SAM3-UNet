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
    map_lr: [B, C_map, Hl, Wl]
    Ui, Vi: [B, Bn_chunk, Hh, Wh] integer indices for LR grid
    return: [B, Bn_chunk, C_map, Hh, Wh] gathered values
    """
    B, C_map, Hl, Wl = map_lr.shape
    _, Bn_chunk, Hh, Wh = Ui.shape

    # map_lr_reshaped: [B, C_map, Hl*Wl]
    map_lr_reshaped = map_lr.view(B, C_map, Hl * Wl)
    
    # idx: [B, Bn_chunk * Hh * Wh]
    idx = (Ui.view(B, -1) * Wl + Vi.view(B, -1)).long()
    
    # idx_expanded: [B, C_map, Bn_chunk * Hh * Wh]
    idx_expanded = idx.unsqueeze(1).expand(-1, C_map, -1)

    # Gather values: [B, C_map, Bn_chunk * Hh * Wh]
    vals = torch.gather(map_lr_reshaped, 2, idx_expanded)
    
    # Reshape back to [B, C_map, Bn_chunk, Hh, Wh]
    vals = vals.view(B, C_map, Bn_chunk, Hh, Wh)
    
    # Return [B, Bn_chunk, C_map, Hh, Wh] for consistency with other tensors
    return vals.permute(0, 2, 1, 3, 4)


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
    dtype_acc = torch.float32 

    # HR grid coordinates
    y = torch.arange(Hh, device=dev, dtype=torch.float32)
    x = torch.arange(Wh, device=dev, dtype=torch.float32)
    Y, X = torch.meshgrid(y, x, indexing='ij')  # [Hh,Wh]

    # Map HR coordinates to LR grid
    u = (Y + 0.5) / scale - 0.5
    v = (X + 0.5) / scale - 0.5

    if center_mode == "nearest":
        uc = torch.round(u).clamp(0, Hl - 1).to(torch.long)
        vc = torch.round(v).clamp(0, Wl - 1).to(torch.long)
    elif center_mode == "floor":
        uc = torch.floor(u).clamp(0, Hl - 1).to(torch.long)
        vc = torch.floor(v).clamp(0, Wl - 1).to(torch.long)
    else:
        raise ValueError("center_mode must be 'nearest' or 'floor'")

    # dynamic radius
    sigma_eff = torch.maximum(sigma_x_map, sigma_y_map)  # [B,1,Hl,Wl]
    sigma_eff_hr = F.interpolate(sigma_eff, (Hh, Wh), mode='bilinear', align_corners=False)
    R_map = torch.ceil(alpha_dyn * sigma_eff_hr).clamp_(min=1, max=R_max).to(torch.int64).squeeze(1)  # [B,Hh,Wh]

    dY_all, dX_all = _build_offsets(R_max, dev)
    K = dY_all.numel()

    num_s = torch.zeros(B, C, Hh, Wh, device=dev, dtype=dtype_acc)
    den_s = torch.zeros(B,    Hh, Wh, device=dev, dtype=dtype_acc)
    m     = torch.full((B, Hh, Wh), float("-inf"), device=dev, dtype=dtype_acc)

    guide32 = guide_hr.to(torch.float32, copy=False)
    
    uc_b = uc.unsqueeze(0).expand(B, -1, -1) # [B, Hh, Wh]
    vc_b = vc.unsqueeze(0).expand(B, -1, -1) # [B, Hh, Wh]

    # feat_lr_flat: [B, C, Hl*Wl]
    feat_lr_flat = feat_lr.reshape(B, C, -1)

    guide_lr = F.interpolate(guide32, size=(Hl, Wl), mode='bilinear', align_corners=False)  # [B,3,Hl,Wl]
    
    try:
        autocast_ctx = torch.amp.autocast('cuda', enabled=use_autocast, dtype=torch.float16)
    except TypeError:
        autocast_ctx = torch.cuda.amp.autocast(enabled=use_autocast, dtype=torch.float16)

    with autocast_ctx:
        for n0 in range(0, K, Nn_chunk):
            n1 = min(n0 + Nn_chunk, K)
            dY = dY_all[n0:n1].view(1, -1, 1, 1)  # [1, Bn_chunk, 1, 1]
            dX = dX_all[n0:n1].view(1, -1, 1, 1)
            Bn_chunk = dY.shape[1]

            Ui_chunk = torch.clamp(uc_b.unsqueeze(1) + dY, 0, Hl - 1) # [B, Bn_chunk, Hh, Wh]
            Vi_chunk = torch.clamp(vc_b.unsqueeze(1) + dX, 0, Wl - 1)

            # mask for R_map (batch-wise)
            mask_b = ((dY ** 2 + dX ** 2) <= (R_map.unsqueeze(1) ** 2)) # [B, Bn_chunk, Hh, Wh]
            
            cy = (Ui_chunk.to(torch.float32) + 0.5) * scale - 0.5
            cx = (Vi_chunk.to(torch.float32) + 0.5) * scale - 0.5
            dx = X.view(1, 1, Hh, Wh) - cx # [B, Bn_chunk, Hh, Wh]
            dy = Y.view(1, 1, Hh, Wh) - cy

            sx = gather_lr_scalar_general(sigma_x_map, Ui_chunk, Vi_chunk).squeeze(2).clamp_min(1e-6) # [B, Bn_chunk, Hh, Wh]
            sy = gather_lr_scalar_general(sigma_y_map, Ui_chunk, Vi_chunk).squeeze(2).clamp_min(1e-6)
            th = gather_lr_scalar_general(theta_map,   Ui_chunk, Vi_chunk).squeeze(2)
            sr = gather_lr_scalar_general(sigma_r_map, Ui_chunk, Vi_chunk).squeeze(2).clamp_min(1e-6)

            cos_t, sin_t = torch.cos(th), torch.sin(th)
            x_p = dx * cos_t + dy * sin_t
            y_p = -dx * sin_t + dy * cos_t
            log_ws = -(x_p ** 2) / (2 * sx ** 2 + 1e-8) - (y_p ** 2) / (2 * sy ** 2 + 1e-8) 
            
            guide_gathered = gather_lr_scalar_general(guide_lr, Ui_chunk, Vi_chunk) # [B, Bn_chunk, 3, Hh, Wh]
            # guide32 is [B, 3, Hh, Wh]. guide_gathered is [B, Bn_chunk, 3, Hh, Wh]
            diff2 = (guide32.unsqueeze(1) - guide_gathered).pow(2).sum(dim=2) # [B, Bn_chunk, Hh, Wh]
            log_wr = -diff2 / (2.0 * sr * sr + 1e-8) 

            log_w = log_ws + log_wr
            log_w = torch.where(mask_b, log_w, torch.full_like(log_w, float("-inf")))

            m_chunk = torch.max(log_w, dim=1).values # [B, Hh, Wh]
            
            valid = torch.isfinite(m_chunk)
            if not valid.any():
                continue

            m_new = torch.where(valid, torch.maximum(m, m_chunk), m)

            delta = (m - m_new).clamp_max(0) 
            scale_old = torch.exp(delta) # [B, Hh, Wh]
            
            den_s.mul_(scale_old) 
            num_s.mul_(scale_old.unsqueeze(1)) 

            log_w_shift = log_w - m_new.unsqueeze(1) # [B, Bn_chunk, Hh, Wh]
            s = torch.exp(log_w_shift) 
            s = torch.where(mask_b, s, torch.zeros_like(s)) # Set non-mask to 0

            den_s.add_(s.sum(1)) # [B, Hh, Wh]

            # idx_flat: [B, Bn_chunk * Hh * Wh]
            idx_flat = (Ui_chunk.view(B, -1) * Wl + Vi_chunk.view(B, -1)).long()
            
            # Use chunks for channels if needed, but here C is usually manageable
            # feat_lr_flat: [B, C, Hl*Wl]. idx_flat: [B, Bn_chunk*Hh*Wh]
            # We want feat_sel: [B, C, Bn_chunk * Hh * Wh]
            feat_sel = torch.gather(feat_lr_flat, 2, idx_flat.unsqueeze(1).expand(-1, C, -1))
            feat_sel = feat_sel.view(B, C, Bn_chunk, Hh, Wh)

            # Accumulate: num_s [B, C, Hh, Wh] += sum over Bn_chunk (feat_sel * s)
            num_s.add_((feat_sel * s.unsqueeze(1)).sum(dim=2))

            m = m_new

    out_raw = (num_s / den_s.clamp_min(1e-8).unsqueeze(1)).to(dtype_feat) 
    fallback = F.interpolate(feat_lr, size=(Hh, Wh), mode='bilinear', align_corners=False)
    tiny = (den_s < 1e-6).unsqueeze(1) 
    out = torch.where(tiny, fallback, out_raw)
    return out


class LearnablePixelwiseAnisoJBU(nn.Module):
    def __init__(
        self,
        Hl: int,
        Wl: int,
        scale: int,
        feat_lr_channels: int,
        init_sigma: float = 16.0,
        init_sigma_r: float = 0.12,
        R_max: int = 8,
        alpha_dyn: float = 2.0,
        center_mode: str = "nearest",
        eval_C_chunk: int = 128,   
        eval_Nn_chunk: int = 49,
        train_Nn_chunk: int = 9,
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
        self.train_Nn_chunk = int(train_Nn_chunk)

        self.sx_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma)),   dtype=torch.float32))
        self.sy_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma)),   dtype=torch.float32))
        self.th_raw = nn.Parameter(torch.zeros( (1, 1, Hl, Wl),                             dtype=torch.float32))
        self.sr_raw = nn.Parameter(torch.full((1, 1, Hl, Wl), float(np.log(init_sigma_r)), dtype=torch.float32))

        self.feat_lr_channels = feat_lr_channels
        self.Hl = Hl
        self.Wl = Wl

    def forward(self, feat_lr: torch.Tensor, guide_hr: torch.Tensor):
        B = feat_lr.shape[0]
        # Parameters are [1, 1, Hl, Wl], need to expand to [B, 1, Hl, Wl]
        sigma_x_map = torch.exp(self.sx_raw).expand(B, -1, -1, -1)
        sigma_y_map = torch.exp(self.sy_raw).expand(B, -1, -1, -1)
        theta_map   = _tanh_bound_pi(self.th_raw).expand(B, -1, -1, -1)
        sigma_r_map = torch.exp(self.sr_raw).expand(B, -1, -1, -1)

        C = int(feat_lr.shape[1])
        K = int((2 * self.R_max + 1) * (2 * self.R_max + 1))
        if self.training:
            C_chunk = C
            Nn_chunk = min(self.train_Nn_chunk, K)
        else:
            C_chunk = min(self.eval_C_chunk, C)
            Nn_chunk = min(self.eval_Nn_chunk, K)

        return gs_jbu_aniso_noparent(
            feat_lr, guide_hr, self.scale,
            sigma_x_map, sigma_y_map, theta_map, sigma_r_map,
            R_max=self.R_max, alpha_dyn=self.alpha_dyn,
            C_chunk=C_chunk, Nn_chunk=Nn_chunk,
            center_mode=self.center_mode,
            use_autocast=self.use_autocast,
        )

# Backward-compatible alias (original UPA repo uses this name)
LearnablePixelwiseAnisoJBU_NoParent = LearnablePixelwiseAnisoJBU


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    B = 2 
    Hl, Wl = 16, 16 
    Hh, Wh = 512, 512 
    scale = Hh // Hl 
    feat_lr_channels = 128 

    feat_lr_test = torch.randn(B, feat_lr_channels, Hl, Wl, device=device, dtype=torch.float32)
    guide_hr_test = torch.randn(B, 3, Hh, Wh, device=device, dtype=torch.float32)

    upa_module = LearnablePixelwiseAnisoJBU(
        Hl=Hl, Wl=Wl, scale=scale, feat_lr_channels=feat_lr_channels
    ).to(device)

    print(f"Input feat_lr shape: {feat_lr_test.shape}")
    print(f"Input guide_hr shape: {guide_hr_test.shape}")

    upa_module.train()
    output_hr_feat = upa_module(feat_lr_test, guide_hr_test)

    print(f"Output hr_feat shape: {output_hr_feat.shape}")
    assert output_hr_feat.shape == (B, feat_lr_channels, Hh, Wh)
    print("LearnablePixelwiseAnisoJBU module test passed!")
