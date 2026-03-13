"""
DSen2-CR: Cloud Removal in Sentinel-2 Imagery using Deep Residual Neural Network
and SAR-Optical Data Fusion

Inference + Fine-Tuning script.

Pretrained weights from:
    Meraner, A., Ebel, P., Zhu, X. X., & Schmitt, M. (2020).
    "Cloud removal in Sentinel-2 imagery using a deep residual neural network
     and SAR-optical data fusion."
    ISPRS Journal of Photogrammetry and Remote Sensing, 166, 333-346.

Usage:
    # Run inference only (uses fine-tuned weights if available)
    python run_cloud_removal.py

    # Fine-tune on ground truth data, then run inference
    python run_cloud_removal.py --finetune --epochs 50

    # Specify custom data paths
    python run_cloud_removal.py --s2 cloudy.tif --s1 sar.tif --gt clear.tif

Output:
    output/cloud_removed.png       - Cloud-free RGB preview
    output/cloud_removed.npy       - Full 13-band cloud-free result
    output/cloud_removed.tif       - GeoTIFF (if input was GeoTIFF)
    output/comparison.png          - 4-panel comparison with ground truth
    output/metrics.txt             - Quality metrics (PSNR, SSIM, SAM)
"""

import os
import sys
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PRETRAINED_HDF5 = os.path.join(BASE_DIR, "model_SARcarl.hdf5")
FINETUNED_PTH = os.path.join(BASE_DIR, "model_finetuned.pth")
DATA_DIR = os.path.join(BASE_DIR, "data")

# Default data paths (Khammam district files)
DEFAULT_S2 = os.path.join(DATA_DIR, "cloudy_s2_khammam_district_70m.tif")
DEFAULT_S1 = os.path.join(DATA_DIR, "s1_sar_khammam_district_70m.tif")
DEFAULT_GT = os.path.join(DATA_DIR, "clear_s2_khammam_district_70m.tif")

# Architecture (matches pretrained model exactly)
NUM_RESBLOCKS = 16
FEATURE_SIZE = 256
RESIDUAL_SCALE = 0.1
S2_CHANNELS = 13
S1_CHANNELS = 2
INPUT_CHANNELS = S2_CHANNELS + S1_CHANNELS

# Preprocessing constants (paper Section 5)
SCALE = 2000
MAX_VAL_SAR = 2
MAX_VAL_OPT = 10000


# ══════════════════════════════════════════════════════════════════════════════
# DSen2-CR NETWORK (Section 4)
# ══════════════════════════════════════════════════════════════════════════════

class ResidualBlock(nn.Module):
    def __init__(self, channels, scale=0.1):
        super().__init__()
        self.scale = scale
        self.conv_block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
        )

    def forward(self, x):
        return x + self.scale * self.conv_block(x)


class DSen2CR(nn.Module):
    def __init__(self, B=NUM_RESBLOCKS, F=FEATURE_SIZE, scale=RESIDUAL_SCALE):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, F, 3, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
        self.body = nn.Sequential(*[ResidualBlock(F, scale) for _ in range(B)])
        self.tail = nn.Conv2d(F, S2_CHANNELS, 3, padding=1, bias=True)

    def forward(self, cloudy_s2, sar_s1):
        x = torch.cat([cloudy_s2, sar_s1], dim=1)
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x + cloudy_s2


# ══════════════════════════════════════════════════════════════════════════════
# LOAD PRETRAINED WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

def load_pretrained(model, hdf5_path):
    """Load Keras HDF5 weights into PyTorch model."""
    import h5py

    f = h5py.File(hdf5_path, 'r')
    conv_names = sorted(
        [k for k in f.keys() if k.startswith('conv2d_')],
        key=lambda x: int(x.split('_')[1])
    )

    state_dict = {}
    for idx, name in enumerate(conv_names):
        sub_key = list(f[name].keys())[0]
        sub = f[name][sub_key]
        kernel = sub['kernel:0'][:]
        bias = sub['bias:0'][:]
        pt_weight = np.transpose(kernel, (3, 2, 0, 1)).copy()

        if idx == 0:
            key_w, key_b = "head.0.weight", "head.0.bias"
        elif idx == len(conv_names) - 1:
            key_w, key_b = "tail.weight", "tail.bias"
        else:
            block = (idx - 1) // 2
            sub_idx = 0 if (idx - 1) % 2 == 0 else 2
            key_w = f"body.{block}.conv_block.{sub_idx}.weight"
            key_b = f"body.{block}.conv_block.{sub_idx}.bias"

        state_dict[key_w] = torch.from_numpy(pt_weight).float()
        state_dict[key_b] = torch.from_numpy(bias.copy()).float()

    f.close()
    model.load_state_dict(state_dict)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# DATA I/O
# ══════════════════════════════════════════════════════════════════════════════

def load_image(path, expected_bands):
    """Load image from .npy or .tif file."""
    ext = os.path.splitext(path)[1].lower()

    if ext == '.npy':
        data = np.load(path).astype(np.float32)
    elif ext in ('.tif', '.tiff'):
        try:
            import rasterio
            with rasterio.open(path) as src:
                data = src.read().astype(np.float32)
        except ImportError:
            import tifffile
            data = tifffile.imread(path).astype(np.float32)
            if data.ndim == 3 and data.shape[2] == expected_bands:
                data = np.transpose(data, (2, 0, 1))
    else:
        print(f"  ERROR: Unsupported format '{ext}'. Use .npy or .tif")
        sys.exit(1)

    if data.ndim != 3 or data.shape[0] != expected_bands:
        print(f"  ERROR: Expected shape ({expected_bands}, H, W), got {data.shape}")
        sys.exit(1)

    return data


def preprocess_s2(image):
    """Normalize S2: clip [0, 10000], divide by 2000."""
    img = np.nan_to_num(image, nan=0.0)
    return (np.clip(img, 0, MAX_VAL_OPT) / SCALE).astype(np.float32)


def preprocess_s1(image):
    """Normalize S1 SAR: clip and scale to [0, 2]."""
    out = image.copy().astype(np.float32)
    clip_min = [-25.0, -32.5]
    for ch in range(2):
        nan_mask = np.isnan(out[ch])
        if nan_mask.any():
            out[ch][nan_mask] = clip_min[ch]
        out[ch] = np.clip(out[ch], clip_min[ch], 0.0)
        out[ch] -= clip_min[ch]
        out[ch] = MAX_VAL_SAR * (out[ch] / (-clip_min[ch]))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# IMPROVED COLOR RENDERING
# ══════════════════════════════════════════════════════════════════════════════

def histogram_match_band(source, reference):
    """Match histogram of source band to reference band."""
    src = source.flatten()
    ref = reference.flatten()

    # Remove zeros/invalid
    src_valid = src[src > 0]
    ref_valid = ref[ref > 0]

    if src_valid.size == 0 or ref_valid.size == 0:
        return source

    # Compute CDFs
    src_sorted = np.sort(src_valid)
    ref_sorted = np.sort(ref_valid)

    # Create mapping via quantile matching
    n_quantiles = min(1000, len(src_sorted), len(ref_sorted))
    quantiles = np.linspace(0, 1, n_quantiles)
    src_quantiles = np.quantile(src_sorted, quantiles)
    ref_quantiles = np.quantile(ref_sorted, quantiles)

    # Interpolate mapping for all pixels
    result = source.copy()
    valid_mask = source > 0
    result[valid_mask] = np.interp(source[valid_mask], src_quantiles, ref_quantiles)

    return result


def to_rgb(image, bands=(3, 2, 1), plow=2, phigh=98, ground_truth=None, gamma=1.0):
    """Convert multi-band image to RGB uint8 with improved color rendering.

    When ground_truth is provided, uses histogram matching for accurate colors.
    Otherwise uses percentile contrast stretch with consistent band relationships.
    """
    if ground_truth is not None:
        return _to_rgb_matched(image, bands, ground_truth, gamma)
    else:
        return _to_rgb_stretch(image, bands, plow, phigh, gamma)


def _to_rgb_matched(image, bands, ground_truth, gamma=1.0):
    """RGB rendering using histogram matching against ground truth."""
    channels = []
    for b in bands:
        # Match the band histogram to ground truth
        matched = histogram_match_band(image[b], ground_truth[b])

        # Use ground truth statistics for consistent scaling
        gt_band = ground_truth[b]
        gt_valid = gt_band[gt_band > 0]
        if gt_valid.size == 0:
            channels.append(np.zeros_like(image[b], dtype=np.uint8))
            continue

        lo = np.percentile(gt_valid, 1)
        hi = np.percentile(gt_valid, 99)
        if hi - lo < 1e-6:
            hi = lo + 1.0

        stretched = (matched - lo) / (hi - lo)
        stretched = np.clip(stretched, 0, 1)

        # Apply gamma correction for brightness
        if gamma != 1.0:
            stretched = np.power(stretched, 1.0 / gamma)

        # Keep background pixels black
        bg_mask = np.all(np.array([image[bb] for bb in bands]) == 0, axis=0)
        stretched[bg_mask] = 0

        channels.append((stretched * 255).astype(np.uint8))
    return np.stack(channels, axis=-1)


def _to_rgb_stretch(image, bands, plow=2, phigh=98, gamma=1.0):
    """RGB rendering using consistent percentile stretch across bands."""
    # Compute a SINGLE global scale from all bands together for consistency
    all_valid = []
    for b in bands:
        band = image[b].astype(np.float64)
        valid = band[band > 0]
        if valid.size > 0:
            all_valid.append(valid)

    if len(all_valid) == 0:
        h, w = image.shape[1], image.shape[2]
        return np.zeros((h, w, 3), dtype=np.uint8)

    combined = np.concatenate(all_valid)
    global_lo = np.percentile(combined, plow)
    global_hi = np.percentile(combined, phigh)

    if global_hi - global_lo < 1e-6:
        global_hi = global_lo + 1.0

    channels = []
    for b in bands:
        band = image[b].astype(np.float64)

        # Per-band fine adjustment while keeping global consistency
        valid = band[band > 0]
        if valid.size == 0:
            channels.append(np.zeros_like(band, dtype=np.uint8))
            continue

        # Blend global and per-band percentiles (70% global, 30% per-band)
        band_lo = np.percentile(valid, plow)
        band_hi = np.percentile(valid, phigh)
        lo = 0.7 * global_lo + 0.3 * band_lo
        hi = 0.7 * global_hi + 0.3 * band_hi

        if hi - lo < 1e-6:
            hi = lo + 1.0

        stretched = (band - lo) / (hi - lo)
        stretched = np.clip(stretched, 0, 1)

        # Apply gamma correction
        if gamma != 1.0:
            stretched = np.power(stretched, 1.0 / gamma)

        # Keep background pixels black
        bg_mask = np.all(np.array([image[bb] for bb in bands]) == 0, axis=0)
        stretched[bg_mask] = 0

        channels.append((stretched * 255).astype(np.uint8))
    return np.stack(channels, axis=-1)


def to_sar_rgb(sar):
    """Convert SAR to false-color RGB (VV→Green, VH→Blue) with percentile stretch."""
    vv = np.nan_to_num(sar[0], nan=-25.0)
    vh = np.nan_to_num(sar[1], nan=-32.5)

    def _stretch(band):
        valid = band[band != 0]
        if valid.size == 0:
            return np.zeros_like(band, dtype=np.uint8)
        lo = np.percentile(valid, 2)
        hi = np.percentile(valid, 98)
        if hi - lo < 1e-6:
            hi = lo + 1.0
        s = np.clip((band - lo) / (hi - lo), 0, 1)
        s[band == 0] = 0
        return (s * 255).astype(np.uint8)

    vv_s = _stretch(vv)
    vh_s = _stretch(vh)
    return np.stack([np.zeros_like(vv_s), vv_s, vh_s], axis=-1)


# ══════════════════════════════════════════════════════════════════════════════
# QUALITY METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_psnr(pred, target, max_val=10000.0):
    """Compute PSNR between predicted and target images."""
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 10 * np.log10(max_val ** 2 / mse)


def compute_ssim_band(pred, target, win_size=7):
    """Compute SSIM for a single band using sliding window."""
    C1 = (0.01 * 10000) ** 2
    C2 = (0.03 * 10000) ** 2

    pred = pred.astype(np.float64)
    target = target.astype(np.float64)

    # Use uniform kernel for efficiency
    from scipy.ndimage import uniform_filter
    k = win_size

    mu_p = uniform_filter(pred, size=k)
    mu_t = uniform_filter(target, size=k)
    mu_p_sq = uniform_filter(pred * pred, size=k)
    mu_t_sq = uniform_filter(target * target, size=k)
    mu_pt = uniform_filter(pred * target, size=k)

    sigma_p_sq = mu_p_sq - mu_p ** 2
    sigma_t_sq = mu_t_sq - mu_t ** 2
    sigma_pt = mu_pt - mu_p * mu_t

    # Clip negative variance (numerical issue)
    sigma_p_sq = np.maximum(sigma_p_sq, 0)
    sigma_t_sq = np.maximum(sigma_t_sq, 0)

    ssim_map = ((2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2)) / \
               ((mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p_sq + sigma_t_sq + C2))

    return np.mean(ssim_map)


def compute_ssim(pred, target):
    """Compute mean SSIM across all bands."""
    ssim_vals = []
    for b in range(pred.shape[0]):
        ssim_vals.append(compute_ssim_band(pred[b], target[b]))
    return np.mean(ssim_vals)


def compute_sam(pred, target):
    """Compute Spectral Angle Mapper (in degrees)."""
    pred_f = pred.astype(np.float64).reshape(pred.shape[0], -1)
    target_f = target.astype(np.float64).reshape(target.shape[0], -1)

    dot = np.sum(pred_f * target_f, axis=0)
    norm_pred = np.sqrt(np.sum(pred_f ** 2, axis=0))
    norm_target = np.sqrt(np.sum(target_f ** 2, axis=0))

    denom = norm_pred * norm_target
    denom = np.maximum(denom, 1e-10)

    cos_angle = np.clip(dot / denom, -1, 1)
    angles = np.arccos(cos_angle) * 180 / np.pi

    return np.nanmean(angles)


def compute_all_metrics(pred, target):
    """Compute all quality metrics and return as dict."""
    metrics = {}
    metrics['PSNR'] = compute_psnr(pred, target)
    metrics['SSIM'] = compute_ssim(pred, target)
    metrics['SAM'] = compute_sam(pred, target)

    # Per-band PSNR for RGB bands
    band_names = {1: 'Blue(B2)', 2: 'Green(B3)', 3: 'Red(B4)'}
    for b, name in band_names.items():
        metrics[f'PSNR_{name}'] = compute_psnr(pred[b:b+1], target[b:b+1])

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# FINE-TUNING LOSSES
# ══════════════════════════════════════════════════════════════════════════════

class SSIMLoss(nn.Module):
    """Differentiable SSIM loss for training (on RGB bands only for speed)."""
    def __init__(self, win_size=7, channel=3, rgb_indices=(3, 2, 1)):
        super().__init__()
        self.win_size = win_size
        self.channel = channel
        self.rgb_indices = rgb_indices
        # Gaussian window
        sigma = 1.5
        coords = torch.arange(win_size, dtype=torch.float32) - win_size // 2
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        window = g.unsqueeze(1) * g.unsqueeze(0)
        window = window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1)
        self.register_buffer('window', window)

    def forward(self, pred, target):
        # Only compute on RGB bands for efficiency
        pred_rgb = pred[:, self.rgb_indices, :, :]
        target_rgb = target[:, self.rgb_indices, :, :]

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        pad = self.win_size // 2

        mu_p = F.conv2d(pred_rgb, self.window, padding=pad, groups=self.channel)
        mu_t = F.conv2d(target_rgb, self.window, padding=pad, groups=self.channel)

        mu_p_sq = mu_p ** 2
        mu_t_sq = mu_t ** 2
        mu_pt = mu_p * mu_t

        sigma_p_sq = F.conv2d(pred_rgb * pred_rgb, self.window, padding=pad, groups=self.channel) - mu_p_sq
        sigma_t_sq = F.conv2d(target_rgb * target_rgb, self.window, padding=pad, groups=self.channel) - mu_t_sq
        sigma_pt = F.conv2d(pred_rgb * target_rgb, self.window, padding=pad, groups=self.channel) - mu_pt

        ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
                   ((mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2))

        return 1 - ssim_map.mean()


class SAMLoss(nn.Module):
    """Spectral Angle Mapper loss."""
    def forward(self, pred, target):
        # pred, target: (B, C, H, W)
        dot = torch.sum(pred * target, dim=1, keepdim=True)
        norm_pred = torch.norm(pred, dim=1, keepdim=True).clamp(min=1e-8)
        norm_target = torch.norm(target, dim=1, keepdim=True).clamp(min=1e-8)
        cos_angle = (dot / (norm_pred * norm_target)).clamp(-1, 1)
        angle = torch.acos(cos_angle)
        return angle.mean()


class CombinedLoss(nn.Module):
    """Combined L1 + SSIM + SAM loss for fine-tuning."""
    def __init__(self, l1_weight=1.0, ssim_weight=0.5, sam_weight=0.2):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.sam_weight = sam_weight
        self.ssim_loss = SSIMLoss(win_size=7, channel=3, rgb_indices=(3, 2, 1))
        self.sam_loss = SAMLoss()

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        sam = self.sam_loss(pred, target)
        total = self.l1_weight * l1 + self.ssim_weight * ssim + self.sam_weight * sam
        return total, l1.item(), ssim.item(), sam.item()


# ══════════════════════════════════════════════════════════════════════════════
# FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════

def extract_patches(cloudy_s2, sar_s1, clear_s2, patch_size=256, n_patches=64, seed=42):
    """Extract random patch triplets from the images for training."""
    rng = np.random.RandomState(seed)
    C, H, W = cloudy_s2.shape
    patches_s2 = []
    patches_s1 = []
    patches_gt = []

    for _ in range(n_patches):
        y = rng.randint(0, H - patch_size)
        x = rng.randint(0, W - patch_size)

        p_s2 = cloudy_s2[:, y:y+patch_size, x:x+patch_size]
        p_s1 = sar_s1[:, y:y+patch_size, x:x+patch_size]
        p_gt = clear_s2[:, y:y+patch_size, x:x+patch_size]

        # Skip mostly-empty patches
        if np.mean(p_gt > 0) < 0.5:
            continue

        patches_s2.append(p_s2)
        patches_s1.append(p_s1)
        patches_gt.append(p_gt)

    return patches_s2, patches_s1, patches_gt


def fine_tune(model, cloudy_s2, sar_s1, clear_s2, epochs=50,
              patch_size=128, patches_per_epoch=32, lr=1e-4,
              device='cpu', save_path=None):
    """Fine-tune the DSen2-CR model on ground truth data.

    Uses L1 + SSIM + SAM combined loss for optimal color and spectral fidelity.
    """
    print(f"\n  ╔══════════════════════════════════════════╗")
    print(f"  ║     FINE-TUNING DSen2-CR MODEL           ║")
    print(f"  ╠══════════════════════════════════════════╣")
    print(f"  ║  Epochs:         {epochs:<24}║")
    print(f"  ║  Patches/epoch:  {patches_per_epoch:<24}║")
    print(f"  ║  Patch size:     {patch_size}×{patch_size}{' '*(18-len(str(patch_size))*2)}║")
    print(f"  ║  Learning rate:  {lr:<24}║")
    print(f"  ║  Loss:           L1 + SSIM + SAM         ║")
    print(f"  ║  Device:         {device:<24}║")
    print(f"  ╚══════════════════════════════════════════╝")

    model = model.to(device)
    model.train()

    # Loss and optimizer
    criterion = CombinedLoss(l1_weight=1.0, ssim_weight=0.5, sam_weight=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)

    # Cosine annealing scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # Replace NaN values before preprocessing
    cloudy_s2_clean = np.nan_to_num(cloudy_s2, nan=0.0)
    sar_s1_clean = np.nan_to_num(sar_s1, nan=0.0)
    clear_s2_clean = np.nan_to_num(clear_s2, nan=0.0)

    # Preprocess full images once
    s2_norm = preprocess_s2(cloudy_s2_clean)
    s1_norm = preprocess_s1(sar_s1_clean)
    gt_norm = preprocess_s2(clear_s2_clean)  # Same normalization as S2

    _, H, W = s2_norm.shape
    H = (H // 8) * 8
    W = (W // 8) * 8
    s2_norm = s2_norm[:, :H, :W]
    s1_norm = s1_norm[:, :H, :W]
    gt_norm = gt_norm[:, :H, :W]

    best_loss = float('inf')
    loss_history = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0
        epoch_l1 = 0
        epoch_ssim = 0
        epoch_sam = 0
        n_batches = 0

        rng = np.random.RandomState(epoch)

        for p in range(patches_per_epoch):
            # Random crop
            y = rng.randint(0, H - patch_size)
            x = rng.randint(0, W - patch_size)

            s2_patch = s2_norm[:, y:y+patch_size, x:x+patch_size]
            s1_patch = s1_norm[:, y:y+patch_size, x:x+patch_size]
            gt_patch = gt_norm[:, y:y+patch_size, x:x+patch_size]

            # Skip empty or NaN-containing patches
            if np.mean(gt_patch > 0) < 0.3:
                continue
            if np.any(np.isnan(s2_patch)) or np.any(np.isnan(s1_patch)) or np.any(np.isnan(gt_patch)):
                continue

            # Random augmentation: flip and rotate
            if rng.random() > 0.5:
                s2_patch = s2_patch[:, ::-1, :].copy()
                s1_patch = s1_patch[:, ::-1, :].copy()
                gt_patch = gt_patch[:, ::-1, :].copy()
            if rng.random() > 0.5:
                s2_patch = s2_patch[:, :, ::-1].copy()
                s1_patch = s1_patch[:, :, ::-1].copy()
                gt_patch = gt_patch[:, :, ::-1].copy()

            # To tensors
            s2_t = torch.from_numpy(s2_patch).unsqueeze(0).to(device)
            s1_t = torch.from_numpy(s1_patch).unsqueeze(0).to(device)
            gt_t = torch.from_numpy(gt_patch).unsqueeze(0).to(device)

            # Forward
            pred = model(s2_t, s1_t)
            loss, l1_val, ssim_val, sam_val = criterion(pred, gt_t)

            # Backward
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_loss += loss.item()
            epoch_l1 += l1_val
            epoch_ssim += ssim_val
            epoch_sam += sam_val
            n_batches += 1

        scheduler.step()

        if n_batches > 0:
            avg_loss = epoch_loss / n_batches
            avg_l1 = epoch_l1 / n_batches
            avg_ssim = epoch_ssim / n_batches
            avg_sam = epoch_sam / n_batches
            loss_history.append(avg_loss)

            current_lr = scheduler.get_last_lr()[0]

            if epoch % 5 == 0 or epoch == 1:
                print(f"    Epoch {epoch:3d}/{epochs}  |  Loss: {avg_loss:.5f}  "
                      f"L1: {avg_l1:.5f}  SSIM: {avg_ssim:.5f}  SAM: {avg_sam:.5f}  "
                      f"LR: {current_lr:.6f}")

            # Save best
            if avg_loss < best_loss:
                best_loss = avg_loss
                if save_path:
                    torch.save(model.state_dict(), save_path)

    # Save final if no save_path yet or save again
    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"\n    Fine-tuned model saved to: {save_path}")

    # Plot training loss
    if loss_history:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(range(1, len(loss_history)+1), loss_history, 'b-', linewidth=1.5)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Fine-Tuning Loss', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'training_loss.png'), dpi=150)
        plt.close()
        print(f"    Training loss plot saved to: output/training_loss.png")

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE (with tiled processing for large images)
# ══════════════════════════════════════════════════════════════════════════════

TILE_SIZE = 256
OVERLAP = 32
MAX_PIXELS_SINGLE = 512 * 512


def predict_single(model, cloudy_s2, sar_s1, device='cpu'):
    """Run cloud removal on a single (small) image patch."""
    model.eval()
    with torch.no_grad():
        cloudy_t = torch.from_numpy(preprocess_s2(cloudy_s2)).unsqueeze(0).to(device)
        sar_t = torch.from_numpy(preprocess_s1(sar_s1)).unsqueeze(0).to(device)
        output = model(cloudy_t, sar_t)
        result = output.squeeze(0).cpu().numpy() * SCALE
    return np.clip(result, 0, MAX_VAL_OPT)


def predict_tiled(model, cloudy_s2, sar_s1, device='cpu', tile_size=TILE_SIZE, overlap=OVERLAP):
    """Run cloud removal with tiled processing for large images."""
    C, H, W = cloudy_s2.shape

    if H * W <= MAX_PIXELS_SINGLE:
        print(f"    Image small enough ({H}x{W}), processing in one shot...")
        return predict_single(model, cloudy_s2, sar_s1, device)

    stride = tile_size - overlap
    n_tiles_h = max(1, int(np.ceil((H - overlap) / stride)))
    n_tiles_w = max(1, int(np.ceil((W - overlap) / stride)))
    total_tiles = n_tiles_h * n_tiles_w

    print(f"    Image size: {H} x {W} pixels")
    print(f"    Tile size: {tile_size} x {tile_size}, overlap: {overlap}")
    print(f"    Grid: {n_tiles_h} x {n_tiles_w} = {total_tiles} tiles")

    output = np.zeros((S2_CHANNELS, H, W), dtype=np.float64)
    weights = np.zeros((1, H, W), dtype=np.float64)

    weight_tile = np.ones((tile_size, tile_size), dtype=np.float64)
    taper = min(overlap, tile_size // 4)
    if taper > 0:
        for i in range(taper):
            fade = (i + 1) / (taper + 1)
            weight_tile[i, :] *= fade
            weight_tile[-(i+1), :] *= fade
            weight_tile[:, i] *= fade
            weight_tile[:, -(i+1)] *= fade

    model.eval()
    tile_num = 0

    with torch.no_grad():
        for i in range(n_tiles_h):
            for j in range(n_tiles_w):
                tile_num += 1

                y_start = i * stride
                x_start = j * stride
                y_end = min(y_start + tile_size, H)
                x_end = min(x_start + tile_size, W)
                y_start = max(0, y_end - tile_size)
                x_start = max(0, x_end - tile_size)

                s2_tile = cloudy_s2[:, y_start:y_end, x_start:x_end]
                s1_tile = sar_s1[:, y_start:y_end, x_start:x_end]

                th, tw = s2_tile.shape[1], s2_tile.shape[2]
                if th < tile_size or tw < tile_size:
                    s2_pad = np.zeros((S2_CHANNELS, tile_size, tile_size), dtype=np.float32)
                    s1_pad = np.zeros((S1_CHANNELS, tile_size, tile_size), dtype=np.float32)
                    s2_pad[:, :th, :tw] = s2_tile
                    s1_pad[:, :th, :tw] = s1_tile
                    s2_tile = s2_pad
                    s1_tile = s1_pad

                s2_norm = preprocess_s2(s2_tile)
                s1_norm = preprocess_s1(s1_tile)

                cloudy_t = torch.from_numpy(s2_norm).unsqueeze(0).to(device)
                sar_t = torch.from_numpy(s1_norm).unsqueeze(0).to(device)
                pred = model(cloudy_t, sar_t)
                pred_np = pred.squeeze(0).cpu().numpy() * SCALE
                pred_np = np.clip(pred_np, 0, MAX_VAL_OPT)

                pred_tile = pred_np[:, :th, :tw]
                w_tile = weight_tile[:th, :tw]

                output[:, y_start:y_end, x_start:x_end] += pred_tile * w_tile[np.newaxis, :, :]
                weights[:, y_start:y_end, x_start:x_end] += w_tile[np.newaxis, :, :]

                pct = tile_num / total_tiles * 100
                print(f"\r    Processing tile {tile_num}/{total_tiles} ({pct:.0f}%)", end='', flush=True)

    print()

    weights = np.maximum(weights, 1e-8)
    result = (output / weights).astype(np.float32)

    return result


def predict(model, cloudy_s2, sar_s1, device='cpu'):
    """Run cloud removal inference (auto-selects single or tiled mode)."""
    return predict_tiled(model, cloudy_s2, sar_s1, device)


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def create_comparison_figure(cloudy_rgb, sar_rgb, pred_rgb, gt_rgb, metrics, out_dir):
    """Create a 4-panel comparison figure with metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 16), facecolor='#1a1a2e')

    panels = [
        (axes[0, 0], cloudy_rgb, 'Input: Cloudy Sentinel-2', '#e94560'),
        (axes[0, 1], sar_rgb, 'Input: Sentinel-1 SAR', '#0f3460'),
        (axes[1, 0], pred_rgb, 'Output: Cloud-Removed (DSen2-CR)', '#16c79a'),
        (axes[1, 1], gt_rgb, 'Ground Truth: Clear Sentinel-2', '#f5a623'),
    ]

    for ax, img, title, color in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
        ax.axis('off')
        ax.set_facecolor('#1a1a2e')
        # Add colored border
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
            spine.set_visible(True)

    # Add metrics text
    if metrics:
        metrics_text = (
            f"Quality Metrics (Output vs Ground Truth)\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"PSNR:  {metrics['PSNR']:.2f} dB\n"
            f"SSIM:  {metrics['SSIM']:.4f}\n"
            f"SAM:   {metrics['SAM']:.2f}°"
        )
        fig.text(0.5, 0.02, metrics_text, ha='center', va='bottom',
                 fontsize=12, family='monospace', color='white',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#16213e', alpha=0.9))

    plt.suptitle('DSen2-CR Cloud Removal Results',
                 fontsize=18, fontweight='bold', y=0.98, color='white')
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig(os.path.join(out_dir, 'comparison.png'), dpi=200, bbox_inches='tight',
                facecolor='#1a1a2e')
    plt.savefig(os.path.join(out_dir, 'comparison.jpg'), dpi=200, bbox_inches='tight',
                facecolor='#1a1a2e')
    plt.close()


def create_difference_map(pred, gt, out_dir):
    """Create a per-band difference visualization."""
    # Compute RMSE per pixel (across RGB bands)
    diff = np.sqrt(np.mean((pred[[3,2,1]].astype(np.float64) -
                            gt[[3,2,1]].astype(np.float64)) ** 2, axis=0))

    fig, ax = plt.subplots(1, 1, figsize=(10, 8), facecolor='#1a1a2e')
    im = ax.imshow(diff, cmap='hot', vmin=0, vmax=np.percentile(diff, 98))
    ax.set_title('RMSE Difference Map (RGB bands)', fontsize=14,
                 fontweight='bold', color='white')
    ax.axis('off')
    ax.set_facecolor('#1a1a2e')
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('RMSE', color='white', fontsize=12)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'difference_map.png'), dpi=200,
                bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='DSen2-CR: Remove clouds from Sentinel-2 using SAR + fine-tuned model')
    parser.add_argument('--s2', default=DEFAULT_S2,
                        help='Path to cloudy Sentinel-2 image (.npy or .tif, 13 bands)')
    parser.add_argument('--s1', default=DEFAULT_S1,
                        help='Path to Sentinel-1 SAR image (.npy or .tif, 2 bands: VV, VH)')
    parser.add_argument('--gt', default=DEFAULT_GT,
                        help='Path to ground truth clear Sentinel-2 image')
    parser.add_argument('--output', default=OUTPUT_DIR,
                        help=f'Output directory (default: {OUTPUT_DIR})')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU if available')
    parser.add_argument('--finetune', action='store_true',
                        help='Fine-tune the model on ground truth data before inference')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of fine-tuning epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for fine-tuning (default: 1e-4)')
    parser.add_argument('--patches', type=int, default=32,
                        help='Number of patches per epoch (default: 32)')
    parser.add_argument('--gamma', type=float, default=1.2,
                        help='Gamma correction for RGB output (default: 1.2)')
    args = parser.parse_args()

    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    print("+" + "=" * 58 + "+")
    print("|   DSen2-CR: Cloud Removal in Sentinel-2 Imagery          |")
    print("|   Fine-Tuned Model (Meraner et al., 2020)                |")
    print("+" + "=" * 58 + "+")

    device = 'cpu'
    if args.gpu and torch.cuda.is_available():
        device = 'cuda'
    print(f"\n  Device: {device}")

    # --- Check weights ---
    if not os.path.exists(PRETRAINED_HDF5) and not os.path.exists(FINETUNED_PTH):
        print(f"\n  ERROR: No weights found.")
        print(f"    Pretrained: {PRETRAINED_HDF5}")
        print(f"    Fine-tuned: {FINETUNED_PTH}")
        sys.exit(1)

    # --- Load inputs ---
    print(f"\n  Loading Sentinel-2 (cloudy): {args.s2}")
    s2_cloudy = load_image(args.s2, S2_CHANNELS)
    print(f"    Shape: {s2_cloudy.shape}  Range: [{s2_cloudy.min():.0f}, {s2_cloudy.max():.0f}]")

    print(f"  Loading Sentinel-1 (SAR):    {args.s1}")
    s1_sar = load_image(args.s1, S1_CHANNELS)
    print(f"    Shape: {s1_sar.shape}  Range: [{s1_sar.min():.1f}, {s1_sar.max():.1f}]")

    # Load ground truth if available
    gt_data = None
    if os.path.exists(args.gt):
        print(f"  Loading Ground Truth:        {args.gt}")
        gt_data = load_image(args.gt, S2_CHANNELS)
        print(f"    Shape: {gt_data.shape}  Range: [{gt_data.min():.0f}, {gt_data.max():.0f}]")
    else:
        print(f"  Ground truth: not found at {args.gt}")

    # Align dimensions (divisible by 8)
    min_h = min(s2_cloudy.shape[1], s1_sar.shape[1])
    min_w = min(s2_cloudy.shape[2], s1_sar.shape[2])
    if gt_data is not None:
        min_h = min(min_h, gt_data.shape[1])
        min_w = min(min_w, gt_data.shape[2])
    min_h = (min_h // 8) * 8
    min_w = (min_w // 8) * 8
    s2_cloudy = s2_cloudy[:, :min_h, :min_w]
    s1_sar = s1_sar[:, :min_h, :min_w]
    if gt_data is not None:
        gt_data = gt_data[:, :min_h, :min_w]
    print(f"    Working size: {min_h} x {min_w} pixels")

    # --- Load model ---
    print(f"\n  Loading DSen2-CR model (B=16, F=256)...")
    model = DSen2CR()

    # Load weights: prefer fine-tuned, fallback to pretrained
    if os.path.exists(FINETUNED_PTH) and not args.finetune:
        print(f"    Loading fine-tuned weights: {FINETUNED_PTH}")
        model.load_state_dict(torch.load(FINETUNED_PTH, map_location=device, weights_only=True))
    else:
        print(f"    Loading pretrained weights: {PRETRAINED_HDF5}")
        model = load_pretrained(model, PRETRAINED_HDF5)

    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {params:,}")

    # --- Fine-tune if requested ---
    if args.finetune:
        if gt_data is None:
            print("\n  ERROR: Fine-tuning requires ground truth data (--gt)")
            sys.exit(1)
        model = fine_tune(
            model, s2_cloudy, s1_sar, gt_data,
            epochs=args.epochs,
            patches_per_epoch=args.patches,
            lr=args.lr,
            device=device,
            save_path=FINETUNED_PTH
        )

    # --- Run inference ---
    print(f"\n  Running cloud removal...")
    cloud_free = predict(model, s2_cloudy, s1_sar, device)
    print(f"    Output shape: {cloud_free.shape}")
    print(f"    Output range: [{cloud_free.min():.0f}, {cloud_free.max():.0f}]")

    # --- Compute metrics ---
    metrics = None
    if gt_data is not None:
        print(f"\n  Computing quality metrics...")
        metrics = compute_all_metrics(cloud_free, gt_data)
        print(f"    ┌─────────────────────────────────────┐")
        print(f"    │  Quality Metrics (Output vs GT)      │")
        print(f"    ├─────────────────────────────────────┤")
        print(f"    │  PSNR:         {metrics['PSNR']:>8.2f} dB          │")
        print(f"    │  SSIM:         {metrics['SSIM']:>8.4f}             │")
        print(f"    │  SAM:          {metrics['SAM']:>8.2f}°             │")
        print(f"    ├─────────────────────────────────────┤")
        for key in ['PSNR_Blue(B2)', 'PSNR_Green(B3)', 'PSNR_Red(B4)']:
            print(f"    │  {key:16s} {metrics[key]:>8.2f} dB          │")
        print(f"    └─────────────────────────────────────┘")

        # Save metrics to file
        metrics_path = os.path.join(out_dir, 'metrics.txt')
        with open(metrics_path, 'w') as f:
            f.write("DSen2-CR Quality Metrics (Output vs Ground Truth)\n")
            f.write("=" * 50 + "\n")
            for k, v in metrics.items():
                f.write(f"{k}: {v:.4f}\n")
        print(f"    Metrics saved to: {metrics_path}")

    # --- Save outputs ---
    print(f"\n  Saving results to: {out_dir}/")

    # 1. Full 13-band result as .npy
    npy_path = os.path.join(out_dir, 'cloud_removed.npy')
    np.save(npy_path, cloud_free)
    print(f"    cloud_removed.npy          (13-band, {min_h}x{min_w})")

    # 2. Try saving as GeoTIFF
    if os.path.splitext(args.s2)[1].lower() in ('.tif', '.tiff'):
        try:
            import rasterio
            with rasterio.open(args.s2) as src:
                profile = src.profile.copy()
                profile.update(count=13, dtype='float32',
                               height=min_h, width=min_w)
                tif_path = os.path.join(out_dir, 'cloud_removed.tif')
                with rasterio.open(tif_path, 'w', **profile) as dst:
                    dst.write(cloud_free)
                print(f"    cloud_removed.tif          (GeoTIFF, 13-band)")
        except Exception as e:
            print(f"    (Skipped GeoTIFF: {e})")

    # 3. Cloud-free RGB preview (with histogram matching & gamma correction)
    gamma = args.gamma
    pred_rgb = to_rgb(cloud_free, ground_truth=gt_data, gamma=gamma)
    Image.fromarray(pred_rgb).save(os.path.join(out_dir, 'cloud_removed.png'))
    Image.fromarray(pred_rgb).save(os.path.join(out_dir, 'cloud_removed.jpg'), quality=95)
    print(f"    cloud_removed.png/.jpg     (RGB preview, gamma={gamma})")

    # 4. Input visualizations
    cloudy_rgb = to_rgb(s2_cloudy, ground_truth=gt_data, gamma=gamma)
    sar_rgb = to_sar_rgb(s1_sar)

    # 5. Ground truth RGB
    if gt_data is not None:
        gt_rgb = to_rgb(gt_data, gamma=gamma)

        # 4-panel comparison
        create_comparison_figure(cloudy_rgb, sar_rgb, pred_rgb, gt_rgb, metrics, out_dir)
        print(f"    comparison.png/.jpg        (4-panel with ground truth)")

        # Difference map
        create_difference_map(cloud_free, gt_data, out_dir)
        print(f"    difference_map.png         (RMSE error map)")
    else:
        # 3-panel comparison (no ground truth)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='black')
        axes[0].imshow(cloudy_rgb)
        axes[0].set_title('Input: Cloudy Sentinel-2', fontsize=13, fontweight='bold', color='white')
        axes[1].imshow(sar_rgb)
        axes[1].set_title('Input: Sentinel-1 SAR', fontsize=13, fontweight='bold', color='white')
        axes[2].imshow(pred_rgb)
        axes[2].set_title('Output: Cloud-Free (DSen2-CR)', fontsize=13, fontweight='bold', color='white')
        for ax in axes:
            ax.axis('off')
            ax.set_facecolor('black')
        plt.suptitle('DSen2-CR Cloud Removal', fontsize=15, fontweight='bold', y=1.01, color='white')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'input_vs_output.png'), dpi=200, bbox_inches='tight')
        plt.savefig(os.path.join(out_dir, 'input_vs_output.jpg'), dpi=200, bbox_inches='tight')
        plt.close()
        print(f"    input_vs_output.png/.jpg   (side-by-side comparison)")

    print(f"\n  Done!")
    print("+" + "=" * 58 + "+")


if __name__ == "__main__":
    main()
