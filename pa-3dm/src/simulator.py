"""
Controlled Stochastic 360-deg Generator-and-Lifter Simulator for Closed-Loop Memory Evaluation.

Explicitly models the three physical mechanisms of autoregressive 360-deg generation:
  1. Conditioned pixels (mask=1): retain conditioning appearance/depth plus small re-encoding
     noise sigma_enc and optional systematic recursive drift bias b_gen (color/exposure/depth shift).
  2. Unconditioned holes (mask=0): filled with deterministic pull-push + an independent
     spatially correlated hallucination residual (modeling stochastic prior draws when a
     region has been forgotten outside the fixed KV cache — producing exact Surround Fig. S6
     revisit inconsistencies!).
  3. Lifting back to 3D: heteroscedastic depth noise (sigma_lift * z^1.3) + flying-pixel outliers.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

import os
SOPCS_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "so-pcs", "src"))
if SOPCS_SRC not in sys.path:
    sys.path.insert(0, SOPCS_SRC)

from scenes import Scene3D
from spherical_math import look_at_rotation, pull_push_fill_erp


@dataclass
class SimNoiseConfig:
    sigma_hall_rgb: float = 0.20     # stochastic prior hallucination amplitude inside holes (RGB)
    sigma_hall_dep: float = 0.45     # hallucinated depth std inside holes (m)
    sigma_enc_rgb: float = 0.015     # small VAE/diffusion re-encoding noise on covered pixels
    bias_rgb: float = 0.012          # systematic per-hop RGB drift bias (warm/exposure shift!)
    bias_dep: float = 0.035          # systematic per-hop depth scale/offset drift (m)
    sigma_lift_dep: float = 0.04     # heteroscedastic lifting depth noise coefficient
    outlier_frac: float = 0.03       # fraction of lifted pixels with large outlier depth error


def _smooth_spherical_field(rng: np.random.Generator, H: int, W: int, C: int = 3,
                            sigma_px: float = 7.0) -> np.ndarray:
    """Generate unit-variance spatially correlated random field with circular horizontal wrap."""
    raw = rng.normal(0.0, 1.0, size=(H, W, C)).astype(np.float32)
    out = np.empty_like(raw)
    for ch in range(C):
        f = gaussian_filter(raw[..., ch], sigma=sigma_px, mode=("nearest", "wrap"))
        s = float(np.std(f)) + 1e-6
        out[..., ch] = f / s
    return out


def synthesize_chunk(
    gt_rgb: np.ndarray,
    gt_dep: np.ndarray,
    cond_rgb: np.ndarray,
    cond_dep: np.ndarray,
    cond_msk: np.ndarray,
    noise_cfg: SimNoiseConfig,
    seed: int,
    scene_is_outdoor: bool = False,
    cond_rho: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate one autoregressive 360-deg generation + lifting step.
    Returns (gen_rgb [H,W,3], gen_dep [H,W]).
    """
    rng = np.random.default_rng(seed)
    H, W = gt_dep.shape

    # Smooth stochastic prior draw (fresh independent draw per unconditioned hole visit!)
    hall_rgb = _smooth_spherical_field(rng, H, W, C=3, sigma_px=6.5) * noise_cfg.sigma_hall_rgb
    hall_dep = _smooth_spherical_field(rng, H, W, C=1, sigma_px=5.5)[..., 0] * noise_cfg.sigma_hall_dep

    # For unconditioned holes: deterministic appearance proxy + independent hallucination draw
    # (models Surround Fig. S6 where unseen/forgotten regions are re-drawn from the prior!)
    if np.any(cond_msk):
        base_fill = pull_push_fill_erp(cond_rgb, cond_msk, levels=5)
        hole_rgb = np.clip(0.35 * gt_rgb + 0.65 * base_fill + hall_rgb, 0.0, 1.0)
    else:
        hole_rgb = np.clip(0.35 * gt_rgb + 0.30 + hall_rgb, 0.0, 1.0)

    # For conditioned pixels: follow conditioning render closely + small re-encoding noise & bias!
    # Grounded h=0 pixels (rho >= 0.99) stay anchored via the real view prefix (minimal drift!),
    # while ungrounded synthesized pixels (rho < 1) accumulate systematic drift bias!
    enc_rgb = rng.normal(0.0, noise_cfg.sigma_enc_rgb, size=(H, W, 3)).astype(np.float32)
    drift_vec = np.array([1.0, 0.55, -0.45], dtype=np.float32) * noise_cfg.bias_rgb
    if cond_rho is not None:
        drift_scale = np.clip(1.0 - 0.85 * (cond_rho >= 0.98).astype(np.float32), 0.15, 1.0)[..., None]
        cov_rgb = np.clip(cond_rgb + enc_rgb + drift_scale * drift_vec[None, None, :], 0.0, 1.0)
        d_bias = np.where(cond_rho >= 0.98, 0.0, noise_cfg.bias_dep).astype(np.float32)
    else:
        cov_rgb = np.clip(cond_rgb + enc_rgb + drift_vec[None, None, :], 0.0, 1.0)
        d_bias = noise_cfg.bias_dep
    gen_rgb = np.where(cond_msk[..., None], cov_rgb, hole_rgb).astype(np.float32)

    # Depth: conditioned pixels track conditioning depth + drift/noise; holes get noisy lifted GT depth
    lift_sigma = noise_cfg.sigma_lift_dep * (np.maximum(gt_dep, 0.5) ** 1.15) * (0.5 if scene_is_outdoor else 1.0)
    lift_noise = rng.normal(0.0, lift_sigma).astype(np.float32)
    cov_dep = np.maximum(0.25, cond_dep + d_bias + 0.35 * lift_noise)
    hole_dep = np.maximum(0.25, gt_dep + hall_dep + lift_noise)
    gen_dep = np.where(cond_msk, cov_dep, hole_dep).astype(np.float32)

    # Rare flying-pixel outliers during lifting back to 3D
    if noise_cfg.outlier_frac > 0.0:
        out_m = rng.random((H, W)) < noise_cfg.outlier_frac
        if np.any(out_m):
            mult = np.where(rng.random(int(np.sum(out_m))) < 0.5,
                            rng.uniform(0.35, 0.65, int(np.sum(out_m))),
                            rng.uniform(1.5, 2.5, int(np.sum(out_m))))
            gen_dep[out_m] *= mult.astype(np.float32)

    return gen_rgb, gen_dep


def build_multiloop_trajectory(
    scene: Scene3D,
    n_loops: int = 3,
    frames_per_loop: int = 12,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[int]]:
    """
    Build a long-horizon multi-loop trajectory (n_loops * frames_per_loop frames) that
    repeatedly revisits EXACT identical poses across rooms/corners/corridors!
    Returns (poses [(R, t), ...], loop_ids [0..n_loops-1]).
    """
    # Use the scene's off-path loop centers (which visit occluded & far regions!)
    base = scene.offpath_centers
    idxs = np.linspace(0, len(base) - 1, frames_per_loop, endpoint=False).astype(int)
    one_loop = []
    for k, idx in enumerate(idxs):
        pos = base[idx]
        # Look outward / tangentially along the loop so unseen walls & corners enter view!
        nxt = base[idxs[(k + 1) % frames_per_loop]]
        tangent = nxt - pos
        if np.linalg.norm(tangent) < 1e-4:
            tgt = scene.anchor_pos
        else:
            # Blend slight inward gaze with forward motion so both far walls & room interior appear
            tgt = 0.55 * (pos + 2.5 * tangent / np.linalg.norm(tangent)) + 0.45 * scene.anchor_pos
        R = look_at_rotation(pos, tgt)
        one_loop.append((R, pos))

    poses = []
    loop_ids = []
    for lp in range(n_loops):
        poses.extend(one_loop)
        loop_ids.extend([lp] * frames_per_loop)
    return poses, loop_ids
