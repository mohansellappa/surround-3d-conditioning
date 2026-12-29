"""
Drop-in integration adapters for facebookresearch/surround (arXiv:2612.22924):
  1. SO-PCS point-cloud sparsification (replaces random subsampling & hard 10% drop)
  2. DC-Cov cosine-weighted patch coverage (replaces unweighted ERP coverage in
     Surround's AdaRMSNorm render adapter [Supp. A] and 5% clip filter [Supp. B])
  3. PA-3DM closed-loop provenance-aware 3D surfel memory for Surround-AR
  4. Sim(3) Umeyama trajectory alignment (matching Surround Table 3 / Supp. D)

Works out-of-the-box with NumPy; automatically supports PyTorch tensors for
dc_patch_coverage_torch() when torch is installed on GPU.
"""

from __future__ import annotations

import math
import sys
from typing import Optional, Sequence, Tuple

import numpy as np

import os
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOPCS_SRC = os.path.join(_ROOT, "so-pcs", "src")
PMEM_SRC = os.path.join(_ROOT, "pa-3dm", "src")
for p in (SOPCS_SRC, PMEM_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from memory_engine import MemoryConfig, ProvenanceMemory3D
from samplers import sample_sopcs_fib, sample_sopcs_hybrid, select_nbv_views
from spherical_math import (
    dc_coverage,
    dc_patch_coverage,
    erp_coverage,
    erp_row_weights,
    rotation_error_deg,
)


def dc_patch_coverage_torch(mask_bchw, patch_h: int = 16, patch_w: int = 16):
    """
    PyTorch drop-in replacement for unweighted patch coverage in Surround's
    AdaRMSNorm render adapter (Supp. A).

    Args:
        mask_bchw: torch.Tensor of shape (B, 1, H, W) or (B, H, W), values in [0, 1].
        patch_h, patch_w: latent/pixel patch dimensions matching the DiT patchifier.

    Returns:
        torch.Tensor of shape (B, 1, H // patch_h, W // patch_w) with cosine-latitude
        distortion-compensated patch coverage c_DC(p) in [0, 1].
    """
    import torch
    import torch.nn.functional as F

    if mask_bchw.ndim == 3:
        m = mask_bchw.unsqueeze(1).float()
    else:
        m = mask_bchw.float()
    _, _, H, W = m.shape
    device, dtype = m.device, m.dtype
    r = torch.arange(H, device=device, dtype=dtype)
    phi = 0.5 * math.pi - (r + 0.5) * (math.pi / H)
    w_row = torch.cos(phi).view(1, 1, H, 1).expand(1, 1, H, W)
    num = F.avg_pool2d(m * w_row, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
    den = F.avg_pool2d(w_row, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
    return num / den.clamp_min(1e-8)


def clip_passes_dc_filter(erp_mask: np.ndarray, min_dc_cov: float = 0.05) -> Tuple[bool, float, float]:
    """
    Drop-in replacement for Surround Supp. B's 5% unweighted ERP coverage clip filter.
    Returns (passes, dc_cov, erp_cov).
    """
    dcc = dc_coverage(erp_mask)
    erpc = erp_coverage(erp_mask)
    return (dcc >= min_dc_cov), dcc, erpc


def sparsify_for_surround(
    xyz: np.ndarray,
    rgb: np.ndarray,
    conf: np.ndarray,
    target_fraction: float,
    camera_positions: Sequence[np.ndarray],
    method: str = "sopcs_geo",
    conf_alpha: float = 0.25,
    max_poses: int = 5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Drop-in replacement for Surround's pre-splat random subsampling & hard 10% drop.
    Returns (xyz_sub, rgb_sub, conf_sub, selected_indices).
    """
    N = len(xyz)
    B = max(1, min(N, int(round(target_fraction * N))))
    if B >= N:
        idx = np.arange(N)
    else:
        pos_arr = [np.asarray(p, dtype=np.float64) for p in camera_positions]
        anchor = np.mean(np.stack(pos_arr, axis=0), axis=0)
        poses = [(np.eye(3), p) for p in pos_arr]
        if method == "sopcs_fib":
            idx = sample_sopcs_fib(xyz, conf, B, anchor, seed=seed, use_conf=True)
        elif method == "sopcs_geo":
            idx = sample_sopcs_hybrid(
                xyz, conf, B, anchor, seed=seed, poses=poses,
                use_conf=True, conf_alpha=conf_alpha, max_poses=max_poses,
            )
        elif method == "random":
            idx = np.random.default_rng(seed).choice(N, size=B, replace=False)
        else:
            raise ValueError(f"Unknown method: {method}")
    return xyz[idx], rgb[idx], conf[idx], idx


def create_pa3dm_streaming_memory(
    init_xyz: np.ndarray,
    init_rgb: np.ndarray,
    init_conf: np.ndarray,
    voxel_size: float = 0.22,
    lam_h: float = 0.65,
    max_surfels: Optional[int] = 100000,
    splat_radius_px: int = 1,
) -> ProvenanceMemory3D:
    """Instantiate PA-3DM memory for closed-loop Surround-AR chunk streaming."""
    cfg = MemoryConfig(
        mode="pa3dm",
        voxel_size=voxel_size,
        lam_h=lam_h,
        max_surfels=max_surfels,
        eviction="pa3dm",
        protect_anchors=True,
        use_hop_decay=True,
        use_ray_carving=True,
        use_hole_penalty=True,
        use_edge_gate=True,
        splat_radius_px=splat_radius_px,
    )
    return ProvenanceMemory3D(init_xyz, init_rgb, init_conf, cfg)


def umeyama_sim3_align(
    est_centers: np.ndarray,
    gt_centers: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """
    Exact Umeyama (1991) Sim(3) alignment of recovered camera centers to ground truth
    (matching Surround Table 3 / Supp. D ATE evaluation).
    Returns (scale, R_align, t_align, ate_pct_of_path_length).
    """
    X = np.asarray(est_centers, dtype=np.float64)
    Y = np.asarray(gt_centers, dtype=np.float64)
    assert X.shape == Y.shape and X.shape[1] == 3
    n = len(X)
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    cov = (Yc.T @ Xc) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_x = float(np.sum(Xc * Xc) / n)
    scale = float(np.trace(np.diag(D) @ S) / max(var_x, 1e-12))
    t = mu_y - scale * (R @ mu_x)
    X_aligned = (scale * (X @ R.T)) + t[None, :]
    rmse = float(np.sqrt(np.mean(np.sum((X_aligned - Y) ** 2, axis=1))))
    path_len = float(np.sum(np.linalg.norm(np.diff(Y, axis=0), axis=1)))
    ate_pct = 100.0 * rmse / max(path_len, 1e-6)
    return scale, R, t, ate_pct
