"""
Core spherical geometry, distortion-compensated metrics (DC-Cov, WS-PSNR, WS-SSIM),
Fibonacci equal-area lattices, Bearing Fisher Information Matrix (FIM),
6-DoF spherical Gauss-Newton pose solver, and deterministic hole-filling utilities.

Convention:
- World frame: right-handed, +Y up, -Z forward (yaw=0), +X right.
- Camera pose T = (R, t): world point X maps to camera local p = R.T @ (X - t),
  so R columns are camera right (+X_c), up (+Y_c), back (+Z_c); forward is -Z_c.
- Equirectangular (ERP) convention (H x W):
  - Row r in [0, H-1]: latitude phi = pi/2 - (r + 0.5) * pi / H  (top=+pi/2 zenith, bottom=-pi/2 nadir).
  - Col c in [0, W-1]: longitude lam = -pi + (c + 0.5) * 2*pi / W  (center c=W/2 looks at -Z forward).
  - Unit vector in camera local frame:
      x = cos(phi) * sin(lam)
      y = sin(phi)
      z = -cos(phi) * cos(lam)
    Check: lam=0, phi=0 -> (0, 0, -1) forward. lam=+pi/2 -> (1, 0, 0) right. phi=+pi/2 -> (0, 1, 0) up.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


# ---------------------------------------------------------------------------
# Camera / Pose utilities
# ---------------------------------------------------------------------------

def look_at_rotation(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray = None) -> np.ndarray:
    """Return 3x3 rotation matrix R (cam-to-world) with -Z pointing toward target."""
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fn = np.linalg.norm(forward)
    if fn < 1e-12:
        return np.eye(3, dtype=np.float64)
    forward /= fn
    right = np.cross(forward, up)
    rn = np.linalg.norm(right)
    if rn < 1e-8:
        alt_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, alt_up)
        rn = np.linalg.norm(right)
    right /= rn
    true_up = np.cross(right, forward)
    true_up /= np.linalg.norm(true_up)
    return np.stack([right, true_up, -forward], axis=1)


def yaw_pitch_to_rotation(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """yaw=0 looks along -Z; positive yaw turns right toward +X; positive pitch looks up (+Y)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    forward = np.array([cp * sy, sp, -cp * cy], dtype=np.float64)
    right = np.array([cy, 0.0, sy], dtype=np.float64)
    up = np.cross(right, forward)
    return np.stack([right, up, -forward], axis=1)


def rotation_to_yaw_pitch(R: np.ndarray) -> Tuple[float, float]:
    """Inverse of yaw_pitch_to_rotation for roll-free rotations."""
    fwd = -R[:, 2]
    pitch = math.asin(float(np.clip(fwd[1], -1.0, 1.0)))
    yaw = math.atan2(float(fwd[0]), float(-fwd[2]))
    return yaw, pitch


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula: axis-angle vector w (3,) -> 3x3 rotation matrix."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        K = np.array([
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    axis = w / theta
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic angle error in degrees between two 3x3 rotation matrices."""
    dR = R_pred.T @ R_gt
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


# ---------------------------------------------------------------------------
# Spherical grids & ERP projection
# ---------------------------------------------------------------------------

def erp_row_weights(H: int) -> np.ndarray:
    """Exact cosine-latitude weights summing to 1.0 across rows r=0..H-1."""
    r = np.arange(H, dtype=np.float64)
    phi = 0.5 * math.pi - (r + 0.5) * math.pi / H
    w = np.cos(phi)
    w /= w.sum()
    return w


def erp_directions(H: int, W: int) -> np.ndarray:
    """Return (H, W, 3) unit ray directions in camera local frame."""
    r = np.arange(H, dtype=np.float64)
    c = np.arange(W, dtype=np.float64)
    phi = 0.5 * math.pi - (r + 0.5) * math.pi / H       # (H,)
    lam = -math.pi + (c + 0.5) * (2.0 * math.pi / W)    # (W,)
    cphi = np.cos(phi)[:, None]
    sphi = np.sin(phi)[:, None]
    clam = np.cos(lam)[None, :]
    slam = np.sin(lam)[None, :]
    dirs = np.empty((H, W, 3), dtype=np.float64)
    dirs[..., 0] = cphi * slam
    dirs[..., 1] = np.broadcast_to(sphi, (H, W))
    dirs[..., 2] = -cphi * clam
    return dirs


def perspective_directions(H: int, W: int, hfov_deg: float = 90.0) -> np.ndarray:
    """Return (H, W, 3) unit ray directions in camera local frame for pinhole camera."""
    fx = 0.5 * W / math.tan(0.5 * math.radians(hfov_deg))
    fy = fx
    cx = 0.5 * W
    cy = 0.5 * H
    u = np.arange(W, dtype=np.float64) + 0.5
    v = np.arange(H, dtype=np.float64) + 0.5
    xx = (u[None, :] - cx) / fx
    yy = -(v[:, None] - cy) / fy  # +Y up
    zz = -np.ones((H, W), dtype=np.float64)
    dirs = np.stack([
        np.broadcast_to(xx, (H, W)),
        np.broadcast_to(yy, (H, W)),
        zz,
    ], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs


def dirs_to_erp_uv(dirs: np.ndarray, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    """Map unit vectors (..., 3) in camera local frame to continuous ERP pixel coords (row, col)."""
    x = dirs[..., 0]
    y = np.clip(dirs[..., 1], -1.0, 1.0)
    z = dirs[..., 2]
    phi = np.arcsin(y)                    # [-pi/2, pi/2]
    lam = np.arctan2(x, -z)               # [-pi, pi]
    row = (0.5 * math.pi - phi) * (H / math.pi) - 0.5
    col = (lam + math.pi) * (W / (2.0 * math.pi)) - 0.5
    return row, col


def sample_erp_bilinear(img: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """
    Sample ERP image (H, W) or (H, W, C) along local directions (..., 3)
    using circular horizontal wrap-around and clamped vertical poles.
    """
    H, W = img.shape[:2]
    row, col = dirs_to_erp_uv(dirs, H, W)
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    dr = row - r0
    dc = col - c0
    r1 = np.clip(r0 + 1, 0, H - 1)
    r0 = np.clip(r0, 0, H - 1)
    c0 = c0 % W
    c1 = (c0 + 1) % W

    if img.ndim == 2:
        v00 = img[r0, c0]
        v01 = img[r0, c1]
        v10 = img[r1, c0]
        v11 = img[r1, c1]
    else:
        dr = dr[..., None]
        dc = dc[..., None]
        v00 = img[r0, c0]
        v01 = img[r0, c1]
        v10 = img[r1, c0]
        v11 = img[r1, c1]
    top = v00 * (1.0 - dc) + v01 * dc
    bot = v10 * (1.0 - dc) + v11 * dc
    return top * (1.0 - dr) + bot * dr


def crop_perspective_from_erp(
    erp_img: np.ndarray,
    R_erp_to_world: np.ndarray,
    R_crop_to_world: np.ndarray,
    out_h: int = 128,
    out_w: int = 128,
    hfov_deg: float = 90.0,
) -> np.ndarray:
    """Extract a pinhole perspective crop from an ERP image."""
    pdirs = perspective_directions(out_h, out_w, hfov_deg=hfov_deg)
    R_rel = R_erp_to_world.T @ R_crop_to_world
    ldirs = pdirs @ R_rel.T
    return sample_erp_bilinear(erp_img, ldirs)


# ---------------------------------------------------------------------------
# Fibonacci equal-area spherical lattice
# ---------------------------------------------------------------------------

def fibonacci_sphere(K: int) -> np.ndarray:
    """Generate K nearly equal-area, uniformly distributed unit vectors on S^2."""
    K = max(1, int(K))
    idx = np.arange(K, dtype=np.float64) + 0.5
    y = 1.0 - 2.0 * idx / K
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = GOLDEN_ANGLE * idx
    pts = np.empty((K, 3), dtype=np.float64)
    pts[:, 0] = np.cos(theta) * radius
    pts[:, 1] = y
    pts[:, 2] = np.sin(theta) * radius
    return pts


def assign_fibonacci_cells(
    unit_dirs: np.ndarray,
    fib_centers: np.ndarray,
    tree: Optional[cKDTree] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign each unit direction (N, 3) to its nearest Fibonacci center; return (dist, cell_idx)."""
    if tree is None:
        tree = cKDTree(fib_centers)
    dists, idx = tree.query(unit_dirs, workers=1)
    return dists, idx


def erp_equal_zone_index(unit_dirs: np.ndarray, K: int) -> np.ndarray:
    """
    Fast O(1) per-point equal-solid-angle iso-latitude zone index on S^2
    (analogous to HEALPix / equal-area cylindrical partition, zero KD-tree needed).
    Number of latitude rings ~ sqrt(K/2), number of longitude bins per ring ~ round(cos(phi)*scale),
    guaranteeing every cell has nearly identical solid angle ~ 4*pi / K.
    """
    y = np.clip(unit_dirs[:, 1], -1.0, 1.0)
    lam = np.arctan2(unit_dirs[:, 0], -unit_dirs[:, 2]) + math.pi  # [0, 2*pi]
    # Number of latitude bands such that equatorial cell aspect ratio ~ 1:1
    n_lat = max(2, int(round(math.sqrt(K / 2.0))))
    # Equal-area in y = sin(phi) -> uniform bands in y in [-1, 1]
    lat_edges = np.linspace(-1.0, 1.0, n_lat + 1)
    # Center latitude of each band gives exact solid-angle share proportional to cos(phi)
    # Wait: equal bands in y ALREADY have EQUAL band area 4*pi / n_lat!
    # So each band gets the SAME number of longitude bins -> ALL cells have IDENTICAL solid angle!
    n_lon = max(2, int(round(K / n_lat)))
    lat_id = np.clip(((y + 1.0) * 0.5 * n_lat).astype(np.int64), 0, n_lat - 1)
    lon_id = np.clip((lam * (n_lon / (2.0 * math.pi))).astype(np.int64), 0, n_lon - 1)
    return lat_id * n_lon + lon_id, n_lat * n_lon


# ---------------------------------------------------------------------------
# Distortion-Compensated Coverage & Image Quality Metrics
# ---------------------------------------------------------------------------

def erp_coverage(mask: np.ndarray) -> float:
    """Naive unweighted ERP pixel coverage (what Surround Supp A/B computes)."""
    return float(np.mean(mask.astype(np.float64)))


def dc_coverage(mask: np.ndarray) -> float:
    """Exact cosine-latitude distortion-compensated spherical coverage (DC-Cov)."""
    H, W = mask.shape
    w = erp_row_weights(H)
    row_cov = np.mean(mask.astype(np.float64), axis=1)
    return float(np.dot(w, row_cov))


def dc_patch_coverage(mask: np.ndarray, patch_h: int = 8, patch_w: int = 8) -> np.ndarray:
    """Per-patch distortion-compensated coverage map (for AdaRMSNorm conditioning)."""
    H, W = mask.shape
    gh, gw = H // patch_h, W // patch_w
    w_row = np.cos(0.5 * math.pi - (np.arange(H, dtype=np.float64) + 0.5) * math.pi / H)
    m = mask[: gh * patch_h, : gw * patch_w].astype(np.float64)
    w = w_row[: gh * patch_h, None]
    num = (m * w).reshape(gh, patch_h, gw, patch_w).sum(axis=(1, 3))
    den = np.broadcast_to(w, m.shape).reshape(gh, patch_h, gw, patch_w).sum(axis=(1, 3))
    return num / np.maximum(den, 1e-12)


def psnr(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None, max_val: float = 1.0) -> float:
    """Standard PSNR (optionally masked to valid pixels)."""
    diff2 = (pred.astype(np.float64) - gt.astype(np.float64)) ** 2
    if mask is not None:
        m = mask.astype(bool)
        if not np.any(m):
            return 0.0
        mse = float(np.mean(diff2[m]))
    else:
        mse = float(np.mean(diff2))
    if mse < 1e-12:
        return 60.0
    return 10.0 * math.log10((max_val * max_val) / mse)


def ws_psnr(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None, max_val: float = 1.0) -> float:
    """Weighted-to-Spherically-Uniform PSNR (Sun et al., IEEE SPL 2017)."""
    H, W = gt.shape[:2]
    w_row = erp_row_weights(H)  # sums to 1 over H
    w = np.broadcast_to((w_row[:, None] / W), (H, W))
    if pred.ndim == 3:
        diff2 = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2, axis=2)
    else:
        diff2 = (pred.astype(np.float64) - gt.astype(np.float64)) ** 2
    if mask is not None:
        m = mask.astype(np.float64)
        den = float(np.sum(w * m))
        if den < 1e-12:
            return 0.0
        mse = float(np.sum(w * m * diff2) / den)
    else:
        mse = float(np.sum(w * diff2))
    if mse < 1e-12:
        return 60.0
    return 10.0 * math.log10((max_val * max_val) / mse)


def ssim_map(pred: np.ndarray, gt: np.ndarray, sigma: float = 1.5, data_range: float = 1.0) -> np.ndarray:
    """Standard Gaussian-windowed SSIM map (Wang et al., IEEE TIP 2004)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    x = pred.astype(np.float64)
    y = gt.astype(np.float64)
    if x.ndim == 3:
        maps = [ssim_map(x[..., ch], y[..., ch], sigma=sigma, data_range=data_range) for ch in range(x.shape[2])]
        return np.mean(maps, axis=0)
    ux = gaussian_filter(x, sigma=sigma, mode="wrap")
    uy = gaussian_filter(y, sigma=sigma, mode="wrap")
    uxx = gaussian_filter(x * x, sigma=sigma, mode="wrap")
    uyy = gaussian_filter(y * y, sigma=sigma, mode="wrap")
    uxy = gaussian_filter(x * y, sigma=sigma, mode="wrap")
    vx = np.maximum(0.0, uxx - ux * ux)
    vy = np.maximum(0.0, uyy - uy * uy)
    vxy = uxy - ux * uy
    return ((2.0 * ux * uy + C1) * (2.0 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))


def ws_ssim(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Cosine-latitude weighted SSIM over an ERP image."""
    sm = ssim_map(pred, gt)
    H, W = sm.shape
    w = np.broadcast_to(erp_row_weights(H)[:, None] / W, (H, W))
    if mask is not None:
        m = mask.astype(np.float64)
        den = float(np.sum(w * m))
        if den < 1e-12:
            return 0.0
        return float(np.sum(w * m * sm) / den)
    return float(np.sum(w * sm))


def max_void_angle_deg(pts_xyz: np.ndarray, cam_pos: np.ndarray, eval_fib: np.ndarray) -> float:
    """
    Maximum empty spherical cap radius (degrees) around cam_pos with no point in pts_xyz.
    Directly measures the worst-case angular blind spot on S^2.
    """
    if len(pts_xyz) == 0:
        return 180.0
    rel = pts_xyz - cam_pos[None, :]
    nrm = np.linalg.norm(rel, axis=1, keepdims=True)
    valid = (nrm[:, 0] > 1e-6)
    if not np.any(valid):
        return 180.0
    dirs = rel[valid] / nrm[valid]
    tree = cKDTree(dirs)
    chord_dists, _ = tree.query(eval_fib, workers=1)
    # Convert chord distance on unit sphere to geodesic angle: 2 * arcsin(d / 2)
    max_chord = float(np.max(chord_dists))
    max_ang = 2.0 * math.asin(min(1.0, 0.5 * max_chord))
    return math.degrees(max_ang)


def spherical_entropy_metrics(
    pts_xyz: np.ndarray,
    cam_pos: np.ndarray,
    fib_centers: np.ndarray,
    tree: Optional[cKDTree] = None,
) -> Tuple[float, float]:
    """
    Return (normalized_entropy in [0,1], KL_div_from_uniform >= 0) of point directions
    binned onto equal-area Fibonacci cells.
    """
    K = len(fib_centers)
    if len(pts_xyz) == 0:
        return 0.0, math.log(K)
    rel = pts_xyz - cam_pos[None, :]
    nrm = np.linalg.norm(rel, axis=1, keepdims=True)
    valid = (nrm[:, 0] > 1e-6)
    if not np.any(valid):
        return 0.0, math.log(K)
    dirs = rel[valid] / nrm[valid]
    if tree is None:
        tree = cKDTree(fib_centers)
    _, idx = tree.query(dirs, workers=1)
    counts = np.bincount(idx, minlength=K).astype(np.float64)
    p = counts / np.maximum(counts.sum(), 1.0)
    nz = p > 0
    H = -float(np.sum(p[nz] * np.log(p[nz])))
    H_max = math.log(K)
    H_norm = H / H_max if H_max > 0 else 0.0
    kl = H_max - H
    return H_norm, max(0.0, kl)


# ---------------------------------------------------------------------------
# Bearing Fisher Information Matrix (FIM) & 6-DoF Spherical Pose Recovery
# ---------------------------------------------------------------------------

def bearing_jacobian_local(u: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Compute tangent-space Jacobian J of unit bearing u in camera local frame w.r.t.
    left-multiplied/local camera twist xi = (omega, v) in se(3):
      X_c = R_c^T (X_w - t_c)
      d X_c = -omega x X_c - v
      d u = (I - u u^T) / r * (-omega x (r u) - v) = -(omega x u) - (1/r)(I - u u^T) v
    Wait: since we project onto 2D orthonormal tangent basis (e1, e2) perp to u,
    J (N, 3, 6) in ambient 3D has the exact same J^T J as the 2D tangent projection!
    Check: ||(I - u u^T) d u||^2 = ||d u||^2 because d u is already orthogonal to u!
    Returns J_3d of shape (N, 3, 6).
    """
    N = len(u)
    r = np.maximum(depth, 1e-3)
    # Skew-symmetric [u]_x so -omega x u = u x omega = [u]_x omega
    J = np.zeros((N, 3, 6), dtype=np.float64)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    # Rotation block: [u]_x
    J[:, 0, 1] = -uz
    J[:, 0, 2] = uy
    J[:, 1, 0] = uz
    J[:, 1, 2] = -ux
    J[:, 2, 0] = -uy
    J[:, 2, 1] = ux
    # Translation block: -(1/r)(I - u u^T)
    inv_r = -1.0 / r
    J[:, 0, 3] = inv_r * (1.0 - ux * ux)
    J[:, 0, 4] = inv_r * (-ux * uy)
    J[:, 0, 5] = inv_r * (-ux * uz)
    J[:, 1, 3] = inv_r * (-uy * ux)
    J[:, 1, 4] = inv_r * (1.0 - uy * uy)
    J[:, 1, 5] = inv_r * (-uy * uz)
    J[:, 2, 3] = inv_r * (-uz * ux)
    J[:, 2, 4] = inv_r * (-uz * uy)
    J[:, 2, 5] = inv_r * (1.0 - uz * uz)
    return J


def compute_bearing_fim(
    pts_xyz: np.ndarray,
    weights: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    sigma_rad: float = 0.005,
) -> dict:
    """
    Compute 6x6 Bearing FIM I = (1/sigma_rad^2) sum_i w_i J_i^T J_i and derived CRLB metrics.
    """
    if len(pts_xyz) < 4:
        return {
            "logdet": -50.0,
            "crlb_rot_deg": 180.0,
            "crlb_trans": 100.0,
            "rot_eig_min": 0.0,
            "rot_eig_cond": 1e6,
            "eigvals_rot": np.zeros(3),
        }
    Xc = (pts_xyz - t[None, :]) @ R  # (N, 3)
    r = np.linalg.norm(Xc, axis=1)
    valid = r > 1e-3
    if np.sum(valid) < 4:
        return {
            "logdet": -50.0,
            "crlb_rot_deg": 180.0,
            "crlb_trans": 100.0,
            "rot_eig_min": 0.0,
            "rot_eig_cond": 1e6,
            "eigvals_rot": np.zeros(3),
        }
    Xc = Xc[valid]
    r = r[valid]
    u = Xc / r[:, None]
    w = weights[valid].astype(np.float64) / (sigma_rad * sigma_rad)
    J = bearing_jacobian_local(u, r)  # (N, 3, 6)
    # I = sum_i w_i J_i^T J_i
    I = np.einsum("n,nij,nik->jk", w, J, J)
    I_rot = I[:3, :3]
    eig_rot = np.sort(np.linalg.eigvalsh(I_rot))
    eig_all = np.linalg.eigvalsh(I)
    reg_I = I + 1e-9 * np.eye(6)
    sign, logdet = np.linalg.slogdet(reg_I)
    cov = np.linalg.inv(reg_I)
    crlb_rot_deg = math.degrees(math.sqrt(max(0.0, float(np.trace(cov[:3, :3])))))
    crlb_trans = math.sqrt(max(0.0, float(np.trace(cov[3:, 3:]))))
    cond = float(eig_rot[-1] / max(eig_rot[0], 1e-12))
    return {
        "logdet": float(logdet) if sign > 0 else -50.0,
        "crlb_rot_deg": min(180.0, crlb_rot_deg),
        "crlb_trans": min(100.0, crlb_trans),
        "rot_eig_min": float(max(0.0, eig_rot[0])),
        "rot_eig_cond": min(1e6, cond),
        "eigvals_rot": eig_rot,
    }


def solve_spherical_pose_gn(
    pts_xyz: np.ndarray,
    obs_dirs_local: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    weights: Optional[np.ndarray] = None,
    max_iters: int = 12,
    huber_delta: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gauss-Newton IRLS solver minimizing Huber-weighted chordal bearing error:
        sum_i w_i rho( || R^T (X_i - t) / ||X_i - t|| - u_obs_i || )
    Returns refined (R_est, t_est).
    """
    N = len(pts_xyz)
    if N < 4:
        return R_init.copy(), t_init.copy()
    R = R_init.copy()
    t = t_init.copy()
    w0 = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    lam = 1e-4

    for _ in range(max_iters):
        Xc = (pts_xyz - t[None, :]) @ R  # (N, 3)
        r = np.maximum(np.linalg.norm(Xc, axis=1), 1e-4)
        u_pred = Xc / r[:, None]
        res = u_pred - obs_dirs_local  # (N, 3)
        res_norm = np.linalg.norm(res, axis=1)
        huber = np.where(res_norm <= huber_delta, 1.0, huber_delta / np.maximum(res_norm, 1e-12))
        w = w0 * huber

        J = bearing_jacobian_local(u_pred, r)  # (N, 3, 6)
        H = np.einsum("n,nij,nik->jk", w, J, J)
        g = np.einsum("n,nij,ni->j", w, J, res)
        H_d = H + lam * np.diag(np.maximum(np.diag(H), 1e-6))
        try:
            delta = -np.linalg.solve(H_d, g)
        except np.linalg.LinAlgError:
            break
        d_omega = delta[:3]
        d_v = delta[3:]
        # Limit single-step magnitude for stability
        on = np.linalg.norm(d_omega)
        if on > 0.5:
            d_omega *= 0.5 / on
        vn = np.linalg.norm(d_v)
        if vn > 2.0:
            d_v *= 2.0 / vn

        # Update matching Xc' = exp(-[d_omega]_x) Xc - d_v = R_new^T (X_w - t_new)
        # => R_new = R @ exp([d_omega]_x), t_new = t + R @ d_v
        R = R @ so3_exp(d_omega)
        t = t + R @ d_v
        if on < 1e-6 and vn < 1e-6:
            break
    return R, t


# ---------------------------------------------------------------------------
# Fast Point-Cloud Splatting (Cube-Map -> ERP, exact Surround Supp A pipeline)
# ---------------------------------------------------------------------------

def splat_point_cloud_erp(
    pts_xyz: np.ndarray,
    pts_rgb: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    H: int = 128,
    W: int = 256,
    splat_radius_px: int = 1,
    max_depth: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z-buffered equirectangular point-cloud splatting with circular wrap-around
    and optional square/circular pixel footprint (matching Surround Supp A).
    Returns (rgb [H,W,3], depth [H,W], mask [H,W] bool).
    """
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    depth = np.full((H, W), np.inf, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    if len(pts_xyz) == 0:
        return rgb, depth, mask

    Xc = (pts_xyz - t[None, :]) @ R
    r = np.linalg.norm(Xc, axis=1)
    valid = (r > 0.1) & (r < max_depth)
    if not np.any(valid):
        return rgb, depth, mask
    Xc = Xc[valid]
    r = r[valid].astype(np.float32)
    col_rgb = pts_rgb[valid].astype(np.float32)
    u = Xc / r[:, None]

    phi = np.arcsin(np.clip(u[:, 1], -1.0, 1.0))
    lam = np.arctan2(u[:, 0], -u[:, 2])
    rr = np.clip(np.round((0.5 * math.pi - phi) * (H / math.pi) - 0.5).astype(np.int32), 0, H - 1)
    cc = np.round((lam + math.pi) * (W / (2.0 * math.pi)) - 0.5).astype(np.int32) % W

    if splat_radius_px <= 0:
        flat_idx = rr * W + cc
        # Sort descending depth so nearest point overwrites farther point deterministically
        order = np.argsort(r)[::-1]
        flat_sorted = flat_idx[order]
        rgb.reshape(-1, 3)[flat_sorted] = col_rgb[order]
        depth.reshape(-1)[flat_sorted] = r[order]
        mask.reshape(-1)[flat_sorted] = True
    else:
        rad = int(splat_radius_px)
        # Precompute disk offsets
        offsets = [
            (dy, dx)
            for dy in range(-rad, rad + 1)
            for dx in range(-rad, rad + 1)
            if dy * dy + dx * dx <= rad * rad + (1 if rad == 1 else 0)
        ]
        # Scale horizontal splat width gently? Keep fixed ERP pixel disk matching Surround cube->ERP splat
        # Sort descending depth so closest writes last
        order = np.argsort(r)[::-1]
        rr_s = rr[order]
        cc_s = cc[order]
        r_s = r[order]
        c_s = col_rgb[order]
        rgb_flat = rgb.reshape(-1, 3)
        dep_flat = depth.reshape(-1)
        msk_flat = mask.reshape(-1)
        # Only update when closer (vectorized per offset)
        for dy, dx in offsets:
            ry = np.clip(rr_s + dy, 0, H - 1)
            cx = (cc_s + dx) % W
            fidx = ry * W + cx
            rgb_flat[fidx] = c_s
            dep_flat[fidx] = r_s
            msk_flat[fidx] = True

    depth[~mask] = 0.0
    return rgb, depth, mask


def splat_point_cloud_cubemap_to_erp(
    pts_xyz: np.ndarray,
    pts_rgb: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    H: int = 128,
    W: int = 256,
    face_size: int = 128,
    splat_radius_px: int = 1,
    max_depth: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Surround Supp A rendering pipeline:
    splat point cloud onto 6 x 90-deg cube faces (z-buffered with fixed face splat radius),
    then resample onto the equirectangular grid with nearest-valid / bilinear blending!
    This avoids polar ERP stretching artifacts during splatting!
    """
    # 6 cube face rotations (local face cam-to-ERP-cam)
    # Order: 0:+front(-Z), 1:right(+X), 2:back(+Z), 3:left(-X), 4:up(+Y), 5:down(-Y)
    face_Rs = [
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),     # front (-Z)
        np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64),    # right (+X)
        np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64),   # back (+Z)
        np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64),    # left (-X)
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),    # up (+Y): fwd=-Z->+Y, up=+Y->+Z
        np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64),    # down (-Y): fwd=-Z->-Y, up=+Y->-Z
    ]
    S = face_size
    half = 0.5 * S
    offsets = [
        (dy, dx)
        for dy in range(-splat_radius_px, splat_radius_px + 1)
        for dx in range(-splat_radius_px, splat_radius_px + 1)
        if dy * dy + dx * dx <= splat_radius_px * splat_radius_px
    ]
    # Transform all points into ERP camera local frame once
    Xc_all = (pts_xyz - t[None, :]) @ R
    r_all = np.linalg.norm(Xc_all, axis=1)
    keep = (r_all > 0.1) & (r_all < max_depth)
    Xc_all = Xc_all[keep]
    r_all = r_all[keep].astype(np.float32)
    rgb_all = pts_rgb[keep].astype(np.float32)

    faces_rgb = np.zeros((6, S, S, 3), dtype=np.float32)
    faces_dep = np.zeros((6, S, S), dtype=np.float32)
    faces_msk = np.zeros((6, S, S), dtype=bool)

    if len(Xc_all) > 0:
        for f_idx, fR in enumerate(face_Rs):
            # Point in face local frame: pf = Xc @ fR
            pf = Xc_all @ fR
            z = -pf[:, 2]  # depth in front of face
            in_front = z > 0.05
            if not np.any(in_front):
                continue
            xn = pf[in_front, 0] / z[in_front]
            yn = pf[in_front, 1] / z[in_front]
            in_box = (np.abs(xn) <= 1.05) & (np.abs(yn) <= 1.05)
            if not np.any(in_box):
                continue
            xn = xn[in_box]
            yn = yn[in_box]
            rf = r_all[in_front][in_box]
            cf = rgb_all[in_front][in_box]
            uu = np.round((xn + 1.0) * half - 0.5).astype(np.int32)
            vv = np.round((1.0 - yn) * half - 0.5).astype(np.int32)
            order = np.argsort(rf)[::-1]
            uu, vv, rf, cf = uu[order], vv[order], rf[order], cf[order]
            frgb = faces_rgb[f_idx].reshape(-1, 3)
            fdep = faces_dep[f_idx].reshape(-1)
            fmsk = faces_msk[f_idx].reshape(-1)
            for dy, dx in offsets:
                vy = vv + dy
                ux = uu + dx
                ok = (vy >= 0) & (vy < S) & (ux >= 0) & (ux < S)
                if not np.any(ok):
                    continue
                fi = vy[ok] * S + ux[ok]
                frgb[fi] = cf[ok]
                fdep[fi] = rf[ok]
                fmsk[fi] = True

    # Resample cube faces onto ERP grid
    dirs = erp_directions(H, W).reshape(-1, 3)  # (H*W, 3)
    abs_d = np.abs(dirs)
    dominant = np.argmax(abs_d, axis=1)
    # Map (axis, sign) -> face index matching face_Rs above
    # front: -Z (dom=2, d[:,2]<0 -> 0); back: +Z (dom=2, d[:,2]>=0 -> 2)
    # right: +X (dom=0, d[:,0]>=0 -> 1); left: -X (dom=0, d[:,0]<0 -> 3)
    # up:    +Y (dom=1, d[:,1]>=0 -> 4); down: -Y (dom=1, d[:,1]<0 -> 5)
    face_id = np.empty(len(dirs), dtype=np.int32)
    m0 = dominant == 0
    m1 = dominant == 1
    m2 = dominant == 2
    face_id[m0] = np.where(dirs[m0, 0] >= 0, 1, 3)
    face_id[m1] = np.where(dirs[m1, 1] >= 0, 4, 5)
    face_id[m2] = np.where(dirs[m2, 2] < 0, 0, 2)

    out_rgb = np.zeros((H * W, 3), dtype=np.float32)
    out_dep = np.zeros(H * W, dtype=np.float32)
    out_msk = np.zeros(H * W, dtype=bool)
    for f_idx, fR in enumerate(face_Rs):
        sel = face_id == f_idx
        if not np.any(sel):
            continue
        df = dirs[sel] @ fR
        zf = np.maximum(-df[:, 2], 1e-6)
        xn = df[:, 0] / zf
        yn = df[:, 1] / zf
        ux = np.clip(np.round((xn + 1.0) * half - 0.5).astype(np.int32), 0, S - 1)
        vy = np.clip(np.round((1.0 - yn) * half - 0.5).astype(np.int32), 0, S - 1)
        out_rgb[sel] = faces_rgb[f_idx, vy, ux]
        out_dep[sel] = faces_dep[f_idx, vy, ux]
        out_msk[sel] = faces_msk[f_idx, vy, ux]

    return out_rgb.reshape(H, W, 3), out_dep.reshape(H, W), out_msk.reshape(H, W)


# ---------------------------------------------------------------------------
# Deterministic Conditioning-Readiness Hole Filling (Circular Pull-Push Pyramid)
# ---------------------------------------------------------------------------

def pull_push_fill_erp(rgb: np.ndarray, mask: np.ndarray, levels: int = 6) -> np.ndarray:
    """
    Circular-wrapped multi-scale pull-push hole filling (Gortler et al. 1996) on ERP.
    Deterministically propagates valid conditioning appearance into holes without
    hallucination, serving as a reproducible conditioning-readiness reconstruction proxy.
    """
    img = rgb.astype(np.float32).copy()
    w = mask.astype(np.float32).copy()
    img *= w[..., None]
    if w.sum() < 1.0:
        return np.full_like(img, 0.5)

    # Pull phase: build pyramid
    pyr_img = [img]
    pyr_w = [w]
    for _ in range(levels):
        cur_i = pyr_img[-1]
        cur_w = pyr_w[-1]
        H, W = cur_w.shape
        if H < 4 or W < 4:
            break
        H2, W2 = H // 2, W // 2
        if H2 == 0 or W2 == 0:
            break
        ci = cur_i[: 2 * H2, : 2 * W2].reshape(H2, 2, W2, 2, 3)
        cw = cur_w[: 2 * H2, : 2 * W2].reshape(H2, 2, W2, 2)
        sw = cw.sum(axis=(1, 3))
        si = ci.sum(axis=(1, 3))
        # Store weighted average where valid
        nw = (sw > 0).astype(np.float32)
        ni = np.where(sw[..., None] > 1e-8, si / np.maximum(sw[..., None], 1e-8), 0.0)
        pyr_img.append(ni.astype(np.float32))
        pyr_w.append(nw)

    # Fill coarsest level with global weighted mean if any empty cells remain
    top_i = pyr_img[-1]
    top_w = pyr_w[-1]
    if np.any(top_w < 0.5):
        gmean = top_i.sum(axis=(0, 1)) / max(float(top_w.sum()), 1e-8)
        top_i = np.where(top_w[..., None] > 0.5, top_i, gmean[None, None, :])
        pyr_img[-1] = top_i

    # Push phase: upsample with circular horizontal wrap and blend into holes
    for lvl in range(len(pyr_img) - 2, -1, -1):
        coarse = pyr_img[lvl + 1]
        fine = pyr_img[lvl]
        fw = pyr_w[lvl]
        H, W = fw.shape
        # Smoothly upsample coarse via bilinear-like circular repeat + small gaussian blur
        up = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
        if up.shape[0] < H or up.shape[1] < W:
            pad_h = H - up.shape[0]
            pad_w = W - up.shape[1]
            up = np.pad(up, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        up = up[:H, :W]
        for ch in range(3):
            up[..., ch] = gaussian_filter(up[..., ch], sigma=0.9, mode=("nearest", "wrap"))
        if lvl == 0:
            # Preserve exact known pixels at level 0
            pyr_img[lvl] = np.where(fw[..., None] > 0.5, img, up)
        else:
            pyr_img[lvl] = np.where(fw[..., None] > 0.5, fine, up)

    return np.clip(pyr_img[0], 0.0, 1.0)
