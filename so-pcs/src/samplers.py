"""
Point-cloud sparsification algorithms and active next-best-view (NBV) selectors.

Baselines:
- random       : Uniform random subsampling (Surround Table 8 baseline)
- conf_topk    : Highest-confidence top-B selection
- invdepth_rand: Importance sampling proportional to r_i^2 (compensates distance density only)
- voxel_3d     : 3D cubic voxel-grid downsampling (binary-searched voxel size for exact budget B)
- fps_3d       : Euclidean 3D Farthest Point Sampling (Eldar et al. 1997 / PointNet++)
- fps_sph      : Geodesic spherical Farthest Point Sampling on S^2 at anchor pose
- erp_grid     : Naive equirectangular (lat-lon) grid stratification (polar-biased ablation)

Proposed (SO-PCS family):
- sopcs_fib    : Fast O(N) equal-solid-angle Fibonacci/iso-latitude stratified selection with
                 confidence-weighted utility and multi-layer refill
- sopcs_multi  : Trajectory-aware submodular Lazy-Greedy (CELF) maximizing expected
                 confidence-weighted spherical coverage across trajectory poses T
                 (with (1 - 1/e) Nemhauser-Wolsey-Fisher approximation guarantee)
- sopcs_hybrid : Scalable two-stage SO-PCS: multi-anchor equal-solid-angle pre-stratification
                 followed by trajectory-aware submodular refinement (CELF)

Active Next-Best-View (SO-NBV):
- nbv_random, nbv_uniform_yaw, nbv_max_dist, nbv_erp_cov, nbv_so (submodular DC-Cov + FIM)
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from spherical_math import (
    compute_bearing_fim,
    dc_coverage,
    erp_coverage,
    erp_equal_zone_index,
    fibonacci_sphere,
    look_at_rotation,
    splat_point_cloud_erp,
)


def _ensure_exact_budget(selected: np.ndarray, N: int, B: int, rng: np.random.Generator) -> np.ndarray:
    if len(selected) > B:
        return selected[:B]
    if len(selected) < B:
        mask = np.ones(N, dtype=bool)
        mask[selected] = False
        rem = np.where(mask)[0]
        extra = rng.choice(rem, size=min(B - len(selected), len(rem)), replace=False)
        return np.concatenate([selected, extra])
    return selected


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def sample_random(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                  seed: int = 0, **kwargs) -> np.ndarray:
    N = len(xyz)
    B = min(B, N)
    rng = np.random.default_rng(seed)
    return rng.choice(N, size=B, replace=False)


def sample_conf_topk(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                     seed: int = 0, **kwargs) -> np.ndarray:
    N = len(xyz)
    B = min(B, N)
    return np.argpartition(conf, -B)[-B:]


def sample_invdepth_rand(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                         seed: int = 0, **kwargs) -> np.ndarray:
    """Importance sampling with probability proportional to r^2 (clipped for outliers)."""
    N = len(xyz)
    B = min(B, N)
    rng = np.random.default_rng(seed)
    r = np.linalg.norm(xyz - anchor[None, :], axis=1)
    r_clip = np.clip(r, 0.25, np.percentile(r, 98.0) + 1e-6)
    p = r_clip * r_clip
    p /= p.sum()
    return rng.choice(N, size=B, replace=False, p=p)


def sample_voxel_3d(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                    seed: int = 0, **kwargs) -> np.ndarray:
    """
    3D cubic voxel-grid downsampling with binary search on voxel edge length so the
    number of occupied voxels closely matches B (picks highest-confidence point per voxel).
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    lo_b = xyz.min(axis=0)
    hi_b = xyz.max(axis=0)
    extent = float(np.max(hi_b - lo_b))
    if extent < 1e-6:
        return rng.choice(N, size=B, replace=False)

    # Order points by descending confidence so first occurrence in np.unique is highest conf
    order = np.argsort(conf)[::-1]
    xs = xyz[order] - lo_b[None, :]

    def count_and_pick(vsize: float):
        q = np.floor(xs / vsize).astype(np.int64)
        # Pack into unique 1D hash safely using structured or linear key
        mx = np.maximum(q.max(axis=0) + 1, 1)
        # Avoid int64 overflow if voxel grid is very fine
        if float(mx[0]) * float(mx[1]) * float(mx[2]) < 1e15:
            keys = (q[:, 0] * mx[1] + q[:, 1]) * mx[2] + q[:, 2]
            _, first_idx = np.unique(keys, return_index=True)
        else:
            _, first_idx = np.unique(q, axis=0, return_index=True)
        return first_idx

    # Binary search voxel size
    lo_v = extent / 500.0
    hi_v = extent * 1.1
    best_idx = None
    best_diff = N + 1
    for _ in range(18):
        mid = math.sqrt(lo_v * hi_v)
        fidx = count_and_pick(mid)
        cnt = len(fidx)
        diff = abs(cnt - B)
        if diff < best_diff:
            best_diff = diff
            best_idx = fidx
        if cnt == B:
            break
        if cnt > B:
            lo_v = mid
        else:
            hi_v = mid

    sel = order[best_idx]
    if len(sel) > B:
        # Keep highest-confidence subset
        top = np.argsort(conf[sel])[::-1][:B]
        sel = sel[top]
    return _ensure_exact_budget(sel, N, B, rng)


def sample_fps_3d(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                  seed: int = 0, max_pool: int = 6000, **kwargs) -> np.ndarray:
    """
    Euclidean 3D Farthest Point Sampling (Eldar et al. 1997 / PointNet++).
    For scalability on very large clouds, pre-pools randomly to max(max_pool, 3*B) if N exceeds it.
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    pool_limit = max(max_pool, 3 * B)
    if N > pool_limit:
        pool_idx = rng.choice(N, size=pool_limit, replace=False)
        pts = xyz[pool_idx].astype(np.float64)
    else:
        pool_idx = np.arange(N)
        pts = xyz.astype(np.float64)

    M = len(pts)
    selected_local = np.empty(B, dtype=np.int64)
    first = int(rng.integers(0, M))
    selected_local[0] = first
    dists = np.sum((pts - pts[first]) ** 2, axis=1)
    dists[first] = -1.0
    for k in range(1, B):
        nxt = int(np.argmax(dists))
        selected_local[k] = nxt
        nd = np.sum((pts - pts[nxt]) ** 2, axis=1)
        dists = np.minimum(dists, nd)
        dists[nxt] = -1.0
    return pool_idx[selected_local]


def sample_fps_sph(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                   seed: int = 0, max_pool: int = 6000, **kwargs) -> np.ndarray:
    """
    Geodesic spherical Farthest Point Sampling on S^2 centered at anchor.
    Maximizes minimum chordal/angular distance on the unit sphere (no confidence/trajectory).
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    pool_limit = max(max_pool, 3 * B)
    if N > pool_limit:
        pool_idx = rng.choice(N, size=pool_limit, replace=False)
        rel = xyz[pool_idx] - anchor[None, :]
    else:
        pool_idx = np.arange(N)
        rel = xyz - anchor[None, :]

    nrm = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
    u = rel / nrm
    M = len(u)
    selected_local = np.empty(B, dtype=np.int64)
    first = int(rng.integers(0, M))
    selected_local[0] = first
    # Squared chord distance = 2 - 2 (u . u_k), maximizing chord = minimizing dot
    max_dot = u @ u[first]
    max_dot[first] = 2.0
    for k in range(1, B):
        nxt = int(np.argmin(max_dot))
        selected_local[k] = nxt
        dots = u @ u[nxt]
        max_dot = np.maximum(max_dot, dots)
        max_dot[nxt] = 2.0
    return pool_idx[selected_local]


def sample_erp_grid(xyz: np.ndarray, conf: np.ndarray, B: int, anchor: np.ndarray,
                    seed: int = 0, **kwargs) -> np.ndarray:
    """
    Naive equirectangular (uniform lat-lon) grid stratification at anchor pose.
    Directly ablates why uniform ERP binning over-allocates points to stretched polar regions
    compared to equal-solid-angle Fibonacci/iso-latitude stratification!
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    rel = xyz - anchor[None, :]
    r = np.maximum(np.linalg.norm(rel, axis=1), 1e-6)
    u = rel / r[:, None]
    phi = np.arcsin(np.clip(u[:, 1], -1.0, 1.0))      # [-pi/2, pi/2]
    lam = np.arctan2(u[:, 0], -u[:, 2]) + math.pi     # [0, 2*pi]

    n_lat = max(2, int(round(math.sqrt(B / 2.0))))
    n_lon = max(2, int(round(2.0 * n_lat)))
    lat_id = np.clip(((0.5 * math.pi - phi) / math.pi * n_lat).astype(np.int64), 0, n_lat - 1)
    lon_id = np.clip((lam / (2.0 * math.pi) * n_lon).astype(np.int64), 0, n_lon - 1)
    cell = lat_id * n_lon + lon_id

    # Multi-pass pick: sort by descending confidence within each cell (rank 0, 1, 2, ...)
    order = np.argsort(conf)[::-1]
    cell_sorted = cell[order]
    # Compute rank within each cell using stable sort by cell
    stab = np.argsort(cell_sorted, kind="mergesort")
    c_grp = cell_sorted[stab]
    ord_grp = order[stab]
    # Rank within group
    starts = np.empty(len(c_grp), dtype=bool)
    starts[0] = True
    starts[1:] = c_grp[1:] != c_grp[:-1]
    group_idx = np.cumsum(starts) - 1
    first_pos = np.where(starts)[0]
    rank = np.arange(len(c_grp)) - first_pos[group_idx]
    # Select smallest ranks first (round-robin across occupied ERP cells, best confidence first)
    # Break ties by confidence
    score = rank.astype(np.float64) - 0.5 * conf[ord_grp]
    pick = np.argpartition(score, B)[:B]
    return ord_grp[pick]


# ---------------------------------------------------------------------------
# Proposed SO-PCS Family
# ---------------------------------------------------------------------------

def _hierarchical_eqarea_select(
    u: np.ndarray,
    util: np.ndarray,
    B: int,
    max_levels: int = 5,
) -> np.ndarray:
    """
    Coarse-to-fine adaptive equal-area hierarchical selection on S^2 (exact O(N log B)):
      Level l has n_lat = 2^(l+1), n_lon = 2^(l+2) equal-solid-angle cells (uniform in sin(phi)
      and longitude lambda). At each level we pick the highest-utility point in every
      occupied cell that does NOT already contain a selected point, stopping exactly at B!
    Unlike fixed-K binning (which either wastes points on duplicates when K<<B or degenerates
    to density-biased sampling when K>>B), this guarantees progressive blue-noise coverage
    across arbitrarily skewed multi-view point clouds.
    """
    N = len(u)
    if B >= N:
        return np.arange(N)

    # Precompute unit-square equal-area coordinates: sy in [0, 1), sl in [0, 1)
    y = np.clip(u[:, 1], -1.0, 1.0)
    sy = np.clip((y + 1.0) * 0.5, 0.0, 1.0 - 1e-12)
    lam = np.arctan2(u[:, 0], -u[:, 2]) + math.pi
    sl = np.clip(lam / (2.0 * math.pi), 0.0, 1.0 - 1e-12)

    # Sort once globally by descending utility so first occurrence per cell is always highest utility
    order = np.argsort(util)[::-1]
    sy_s = sy[order]
    sl_s = sl[order]

    selected_pos = np.zeros(N, dtype=bool)
    picked_list = []
    remaining = B

    # Start at coarse level covering ~64 equal-area cells (n_lat=8, n_lon=16 -> 128 cells),
    # or coarser when B is tiny
    start_pow = 2 if B < 100 else 3
    for p in range(start_pow, start_pow + max_levels + 2):
        if remaining <= 0:
            break
        n_lat = 1 << p
        n_lon = 1 << (p + 1)
        cy = np.floor(sy_s * n_lat).astype(np.int64)
        cx = np.floor(sl_s * n_lon).astype(np.int64)
        keys = cy * n_lon + cx

        # Identify cells already occupied by a previously selected point
        if np.any(selected_pos):
            occ_keys = np.unique(keys[selected_pos])
            # Candidate positions: not yet selected and cell not yet occupied
            cand_mask = ~selected_pos
            cand_idx = np.where(cand_mask)[0]
            ck = keys[cand_idx]
            already = np.isin(ck, occ_keys, assume_unique=False)
            cand_idx = cand_idx[~already]
            ck = ck[~already]
        else:
            cand_idx = np.arange(N)
            ck = keys

        if len(cand_idx) == 0:
            continue

        # Since order is already sorted by descending utility, first occurrence gives best per cell!
        _, first_rel = np.unique(ck, return_index=True)
        chosen_pos = cand_idx[first_rel]
        if len(chosen_pos) > remaining:
            # Break tie across cells by global utility (smaller pos = higher utility)
            chosen_pos = np.sort(chosen_pos)[:remaining]
        selected_pos[chosen_pos] = True
        picked_list.append(order[chosen_pos])
        remaining -= len(chosen_pos)

    if remaining > 0:
        leftover = order[~selected_pos][:remaining]
        picked_list.append(leftover)

    return np.concatenate(picked_list)[:B]


def sample_sopcs_fib(
    xyz: np.ndarray,
    conf: np.ndarray,
    B: int,
    anchor: np.ndarray,
    seed: int = 0,
    use_conf: bool = True,
    use_zone_mode: str = "hier_eqarea",   # "hier_eqarea", "fibonacci", or "iso_eqarea"
    oversample_factor: float = 1.0,
    **kwargs,
) -> np.ndarray:
    """
    Fast Equal-Solid-Angle Spherical-Optimal Point-Cloud Sparsification (SO-PCS-Fib).

    Supports three zone modes (used in ablations):
      - "hier_eqarea" (default): Coarse-to-fine adaptive equal-area hierarchy (O(N log B))
      - "fibonacci"            : Fixed-K Fibonacci lattice cell assignment + round-robin
      - "iso_eqarea"           : Fixed-K iso-latitude equal-area partition + round-robin
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)

    rel = xyz - anchor[None, :]
    r = np.maximum(np.linalg.norm(rel, axis=1), 1e-6)
    u = rel / r[:, None]

    if use_zone_mode == "hier_eqarea":
        if use_conf:
            util = conf.astype(np.float64)
        else:
            util = np.random.default_rng(seed).random(N)
        return _hierarchical_eqarea_select(u, util, B, max_levels=6)

    K = max(8, int(round(oversample_factor * B)))
    if use_zone_mode == "iso_eqarea":
        cell, _ = erp_equal_zone_index(u, K)
        dists = None
    else:
        fib = fibonacci_sphere(K)
        tree = cKDTree(fib)
        dists, cell = tree.query(u, workers=1)

    if use_conf:
        if dists is None:
            util = conf.astype(np.float64)
        else:
            ang_prox = np.clip(1.0 - 0.35 * (dists / (np.median(dists) + 1e-6)), 0.5, 1.0)
            util = conf.astype(np.float64) * ang_prox
    else:
        util = np.ones(N, dtype=np.float64) + 1e-6 * np.random.default_rng(seed).random(N)

    order = np.argsort(util)[::-1]
    c_sorted = cell[order]
    stab = np.argsort(c_sorted, kind="mergesort")
    c_grp = c_sorted[stab]
    ord_grp = order[stab]

    starts = np.empty(len(c_grp), dtype=bool)
    starts[0] = True
    starts[1:] = c_grp[1:] != c_grp[:-1]
    g_id = np.cumsum(starts) - 1
    first_pos = np.where(starts)[0]
    rank = np.arange(len(c_grp)) - first_pos[g_id]

    norm_u = (util[ord_grp] - util[ord_grp].min()) / (np.ptp(util[ord_grp]) + 1e-12)
    key = rank.astype(np.float64) - 0.5 * norm_u
    pick = np.argpartition(key, B)[:B]
    return ord_grp[pick]


def _build_trajectory_cell_weights(
    xyz: np.ndarray,
    conf: np.ndarray,
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_cells: int = 256,
    use_conf: bool = True,
    depth_decay: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each candidate point i in 0..N-1 and each pose t in 0..T-1, compute:
      cell_id[i, t] in [0, n_cells-1]  (equal-area iso-latitude cell index)
      weight[i, t] in [0, 1]           (confidence * optional depth reliability)
    """
    N = len(xyz)
    T = len(poses)
    # Use fast O(1) equal-solid-angle iso-latitude partition for vectorized speed
    n_lat = max(2, int(round(math.sqrt(n_cells / 2.0))))
    n_lon = max(2, int(round(n_cells / n_lat)))
    K = n_lat * n_lon
    cell_ids = np.empty((T, N), dtype=np.int32)
    weights = np.empty((T, N), dtype=np.float32)

    base_w = conf.astype(np.float32) if use_conf else np.ones(N, dtype=np.float32)

    for t_idx, (_, pos) in enumerate(poses):
        rel = xyz - pos[None, :]
        r = np.maximum(np.linalg.norm(rel, axis=1), 1e-4)
        u = rel / r[:, None]
        y = np.clip(u[:, 1], -1.0, 1.0)
        lam = np.arctan2(u[:, 0], -u[:, 2]) + math.pi
        lat_id = np.clip(((y + 1.0) * 0.5 * n_lat).astype(np.int32), 0, n_lat - 1)
        lon_id = np.clip((lam * (n_lon / (2.0 * math.pi))).astype(np.int32), 0, n_lon - 1)
        cell_ids[t_idx] = lat_id * n_lon + lon_id
        if depth_decay > 0.0:
            w_t = base_w * np.exp(-depth_decay * r.astype(np.float32))
        else:
            w_t = base_w
        weights[t_idx] = np.clip(w_t, 0.0, 0.9999)

    # Return flattened global cell id (t * K + cell) so every (pose, cell) is one slot
    global_cells = cell_ids + (np.arange(T, dtype=np.int32)[:, None] * K)
    return global_cells, weights, T * K


def _celf_submodular_select(
    global_cells: np.ndarray,
    weights: np.ndarray,
    total_slots: int,
    B: int,
    mode: str = "max",  # "max" (exact coverage max) or "sat" (probabilistic survival 1 - prod(1-w))
) -> np.ndarray:
    """
    Exact Lazy-Greedy (CELF) maximization of monotone submodular trajectory coverage:
      - mode="max": F(S) = sum_{(t,j)} max_{i in S} w_{t,i} * 1[cell(t,i)=j]
      - mode="sat": F(S) = sum_{(t,j)} (1 - prod_{i in S: cell(t,i)=j} (1 - w_{t,i}))
    Guaranteed (1 - 1/e) * OPT by Nemhauser-Wolsey-Fisher (1978).
    """
    T, N = global_cells.shape
    B = min(B, N)
    # Transpose for fast per-point row access
    gc_T = np.ascontiguousarray(global_cells.T)  # (N, T)
    wt_T = np.ascontiguousarray(weights.T)       # (N, T)

    if mode == "sat":
        # Maintain remaining failure probability q[slot] = prod_{i in S} (1 - w_i)
        q = np.ones(total_slots, dtype=np.float32)
        # Initial marginal gain for each point i: sum_t q[gc[i,t]] * wt[i,t]
        init_gains = np.sum(wt_T, axis=1).astype(np.float64)
        heap = [(-init_gains[i], i, 0) for i in range(N)]
        heapq.heapify(heap)
        selected = np.empty(B, dtype=np.int64)
        chosen = np.zeros(N, dtype=bool)
        for step in range(B):
            while True:
                neg_g, idx, last_it = heapq.heappop(heap)
                if chosen[idx]:
                    continue
                if last_it == step:
                    selected[step] = idx
                    chosen[idx] = True
                    slots = gc_T[idx]
                    ws = wt_T[idx]
                    # Update q[slots] *= (1 - ws) (handle duplicate slots safely via loop of length T)
                    for t in range(T):
                        s = slots[t]
                        q[s] *= (1.0 - ws[t])
                    break
                slots = gc_T[idx]
                ws = wt_T[idx]
                gain = float(np.sum(q[slots] * ws))
                heapq.heappush(heap, (-gain, idx, step))
        return selected
    else:
        cur_max = np.zeros(total_slots, dtype=np.float32)
        init_gains = np.sum(wt_T, axis=1).astype(np.float64)
        heap = [(-init_gains[i], i, 0) for i in range(N)]
        heapq.heapify(heap)
        selected = np.empty(B, dtype=np.int64)
        chosen = np.zeros(N, dtype=bool)
        for step in range(B):
            while True:
                neg_g, idx, last_it = heapq.heappop(heap)
                if chosen[idx]:
                    continue
                if last_it == step:
                    selected[step] = idx
                    chosen[idx] = True
                    slots = gc_T[idx]
                    ws = wt_T[idx]
                    for t in range(T):
                        s = slots[t]
                        if ws[t] > cur_max[s]:
                            cur_max[s] = ws[t]
                    break
                slots = gc_T[idx]
                ws = wt_T[idx]
                diff = ws - cur_max[slots]
                gain = float(np.sum(diff[diff > 0.0]))
                heapq.heappush(heap, (-gain, idx, step))
        return selected


def sample_sopcs_multi(
    xyz: np.ndarray,
    conf: np.ndarray,
    B: int,
    anchor: np.ndarray,
    seed: int = 0,
    poses: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    n_cells: int = 2048,
    use_conf: bool = True,
    mode: str = "max",
    max_poses: int = 5,
    pool_limit: int = 6000,
    depth_decay: float = 0.0,
    **kwargs,
) -> np.ndarray:
    """
    Trajectory-Aware Submodular SO-PCS (CELF Lazy Greedy, (1-1/e) approximation guarantee).
    Default mode="max" maximizes binary equal-area spherical coverage across trajectory poses
    first (with confidence as tie-breaker / reliability weight in soft variants) so empty
    cells are never starved in favor of high-confidence duplicates.
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)
    if poses is None or len(poses) == 0:
        poses = [(np.eye(3), anchor)]
    elif len(poses) > max_poses:
        idxs = np.linspace(0, len(poses) - 1, max_poses).astype(int)
        poses = [poses[i] for i in idxs]

    # Scale equal-area cell count with budget to prevent premature cell saturation
    eff_cells = max(128, min(n_cells, int(round(2.5 * B))))

    pl = max(pool_limit, 3 * B)
    if N > pl:
        rng = np.random.default_rng(seed)
        pool_idx = rng.choice(N, size=pl, replace=False)
    else:
        pool_idx = np.arange(N)

    # For pure max-coverage without starving low-confidence empty cells, map confidence gently
    # into [0.75, 1.0] when mode=="max" (preserves full coverage while preferring reliable pts!)
    eff_conf = conf[pool_idx].astype(np.float64)
    if use_conf and mode == "max":
        eff_conf = 0.75 + 0.25 * eff_conf
    gc, wt, total_slots = _build_trajectory_cell_weights(
        xyz[pool_idx], eff_conf, poses, n_cells=eff_cells, use_conf=use_conf, depth_decay=depth_decay
    )
    sel_local = _celf_submodular_select(gc, wt, total_slots, B, mode=mode)
    return pool_idx[sel_local]


def sample_sopcs_hybrid(
    xyz: np.ndarray,
    conf: np.ndarray,
    B: int,
    anchor: np.ndarray,
    seed: int = 0,
    poses: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    use_conf: bool = True,
    conf_alpha: float = 0.25,
    max_poses: int = 5,
    pool_limit: int = 6000,
    mode: str = "mean",   # "mean" or "min" angular clearance across poses
    **kwargs,
) -> np.ndarray:
    """
    Proposed Multi-Pose Reliability-Modulated Geodesic Spherical Packing (SO-PCS-Geo / Hybrid).

    Eliminates both cell-boundary collisions (of grid-based samplers) and confidence
    cannibalization of empty cells (of additive saturation objectives). At each step k,
    it selects the point maximizing:
        score(i) = g(w_i) * Aggregate_{t in T} [ arccos/chord_gap(u_{i,t}, S) ]
    where chord_gap(u, S) = sqrt(max(0, 2 - 2 * max_{j in S} u . u_j)),
    and g(w_i) = ((1 - conf_alpha) + conf_alpha * w_i) modulates reliability smoothly
    without discarding low-confidence regions when they are uniquely uncovered!

    Stage 1 pre-pools large clouds using fast O(N log B) hierarchical equal-area
    stratification centered at the trajectory midpoint so candidate support stays uniform.
    """
    N = len(xyz)
    B = min(B, N)
    if B >= N:
        return np.arange(N)

    if poses is None or len(poses) == 0:
        pose_pos = [anchor]
    else:
        if len(poses) > max_poses:
            idxs = np.linspace(0, len(poses) - 1, max_poses).astype(int)
            pose_pos = [poses[i][1] for i in idxs]
        else:
            pose_pos = [p[1] for p in poses]
    T = len(pose_pos)
    mean_pos = np.mean(np.array(pose_pos, dtype=np.float64), axis=0)

    pl = max(pool_limit, int(round(2.5 * B)))
    if N > pl:
        # Equal-area hierarchical pre-pooling (NOT random!) preserves full angular support
        pool_idx = sample_sopcs_fib(
            xyz, conf, pl, mean_pos, seed=seed,
            use_conf=use_conf, use_zone_mode="hier_eqarea",
        )
    else:
        pool_idx = np.arange(N)

    M = len(pool_idx)
    pxyz = xyz[pool_idx].astype(np.float32)
    pconf = np.clip(conf[pool_idx].astype(np.float32), 0.0, 1.0)
    # Soft reliability gate: smoothly penalizes low-conf outliers while preserving coverage
    gate = ((1.0 - conf_alpha) + conf_alpha * pconf) if use_conf else np.ones(M, dtype=np.float32)

    # Precompute unit bearings at each sampled trajectory pose: U shape (T, M, 3)
    U = np.empty((T, M, 3), dtype=np.float32)
    for t_idx, ppos in enumerate(pose_pos):
        rel = pxyz - ppos.astype(np.float32)[None, :]
        nrm = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        U[t_idx] = rel / nrm

    selected_local = np.empty(B, dtype=np.int64)
    # Seed with highest-confidence point closest to median angle (deterministic!)
    first = int(np.argmax(pconf)) if use_conf else 0
    selected_local[0] = first
    # Track max cosine similarity to already-selected set per pose: (T, M)
    max_dot = np.empty((T, M), dtype=np.float32)
    for t_idx in range(T):
        max_dot[t_idx] = U[t_idx] @ U[t_idx, first]
    chosen = np.zeros(M, dtype=bool)
    chosen[first] = True

    for k in range(1, B):
        # Chord gap sqrt(2 - 2 * max_dot) in [0, 2]; strictly monotonic in geodesic angle!
        gap = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * max_dot))
        if mode == "min":
            agg = np.min(gap, axis=0)
        else:
            agg = np.mean(gap, axis=0)
        score = agg * gate
        score[chosen] = -1.0
        nxt = int(np.argmax(score))
        selected_local[k] = nxt
        chosen[nxt] = True
        for t_idx in range(T):
            dots = U[t_idx] @ U[t_idx, nxt]
            np.maximum(max_dot[t_idx], dots, out=max_dot[t_idx])

    return pool_idx[selected_local]


SAMPLERS = {
    "random": sample_random,
    "conf_topk": sample_conf_topk,
    "invdepth_rand": sample_invdepth_rand,
    "voxel_3d": sample_voxel_3d,
    "fps_3d": sample_fps_3d,
    "fps_sph": sample_fps_sph,
    "erp_grid": sample_erp_grid,
    "sopcs_fib": sample_sopcs_fib,
    "sopcs_multi": sample_sopcs_multi,
    "sopcs_hybrid": sample_sopcs_hybrid,
}


# ---------------------------------------------------------------------------
# Active Next-Best-View (SO-NBV) Selection
# ---------------------------------------------------------------------------

def _view_cell_masks(
    view_clouds: List[dict],
    eval_poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_lat: int = 12,
    n_lon: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute binary equal-area spherical cell occupancy (T, K) AND unweighted ERP
    occupancy (T, K) for each candidate view v in 0..V-1.
    """
    V = len(view_clouds)
    T = len(eval_poses)
    K = n_lat * n_lon
    eq_occ = np.zeros((V, T * K), dtype=bool)
    erp_occ = np.zeros((V, T * K), dtype=bool)

    for v_idx, vc in enumerate(view_clouds):
        xyz = vc["xyz"]
        # Subsample mildly for fast NBV planning matrix construction
        if len(xyz) > 4000:
            step = max(1, len(xyz) // 4000)
            xyz = xyz[::step]
        for t_idx, (_, pos) in enumerate(eval_poses):
            rel = xyz - pos[None, :]
            r = np.maximum(np.linalg.norm(rel, axis=1), 1e-4)
            u = rel / r[:, None]
            y = np.clip(u[:, 1], -1.0, 1.0)
            phi = np.arcsin(y)
            lam = np.arctan2(u[:, 0], -u[:, 2]) + math.pi
            # Equal-area iso-latitude cell (uniform in sin(phi))
            lat_eq = np.clip(((y + 1.0) * 0.5 * n_lat).astype(np.int32), 0, n_lat - 1)
            lon_id = np.clip((lam * (n_lon / (2.0 * math.pi))).astype(np.int32), 0, n_lon - 1)
            eq_occ[v_idx, t_idx * K + lat_eq * n_lon + lon_id] = True
            # Naive ERP cell (uniform in phi -> polar bias!)
            lat_erp = np.clip(((0.5 * math.pi - phi) / math.pi * n_lat).astype(np.int32), 0, n_lat - 1)
            erp_occ[v_idx, t_idx * K + lat_erp * n_lon + lon_id] = True

    return eq_occ, erp_occ


def select_nbv_views(
    method: str,
    candidate_views: List[Tuple[np.ndarray, np.ndarray]],
    view_clouds: List[dict],
    eval_poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    M: int,
    seed: int = 0,
    anchor: Optional[np.ndarray] = None,
) -> List[int]:
    """Select M view indices from candidate_views using the specified NBV strategy."""
    V = len(candidate_views)
    M = min(M, V)
    rng = np.random.default_rng(seed)

    if method == "nbv_random":
        return list(rng.choice(V, size=M, replace=False).astype(int))

    if method == "nbv_uniform_yaw":
        if anchor is None:
            anchor = np.mean([p for p, _ in candidate_views], axis=0)
        yaws = np.array([math.atan2(tgt[0] - pos[0], -(tgt[2] - pos[2])) for pos, tgt in candidate_views])
        target_yaws = np.linspace(-math.pi, math.pi, M, endpoint=False) + rng.uniform(0, 2 * math.pi / M)
        chosen = []
        avail = set(range(V))
        for ty in target_yaws:
            best_v = min(avail, key=lambda v: abs((yaws[v] - ty + math.pi) % (2 * math.pi) - math.pi))
            chosen.append(best_v)
            avail.remove(best_v)
        return chosen

    if method == "nbv_max_dist":
        # Greedy Euclidean camera-position farthest-point selection
        pos_arr = np.array([p for p, _ in candidate_views], dtype=np.float64)
        first = int(rng.integers(0, V))
        chosen = [first]
        d = np.linalg.norm(pos_arr - pos_arr[first], axis=1)
        d[first] = -1.0
        for _ in range(1, M):
            nxt = int(np.argmax(d))
            chosen.append(nxt)
            d = np.minimum(d, np.linalg.norm(pos_arr - pos_arr[nxt], axis=1))
            d[nxt] = -1.0
        return chosen

    eq_occ, erp_occ = _view_cell_masks(view_clouds, eval_poses, n_lat=12, n_lon=24)

    if method == "nbv_erp_cov":
        # Greedy maximizing naive unweighted ERP coverage (polar-biased baseline!)
        covered = np.zeros(erp_occ.shape[1], dtype=bool)
        chosen = []
        avail = set(range(V))
        for _ in range(M):
            best_v, best_g = -1, -1
            for v in avail:
                g = int(np.sum(erp_occ[v] & ~covered))
                if g > best_g:
                    best_g, best_v = g, v
            chosen.append(best_v)
            covered |= erp_occ[best_v]
            avail.remove(best_v)
        return chosen

    if method == "nbv_so":
        # Proposed SO-NBV: Submodular greedy maximizing equal-solid-angle coverage +
        # mild D-optimal Bearing FIM tie-breaker across eval_poses!
        covered = np.zeros(eq_occ.shape[1], dtype=bool)
        chosen = []
        avail = set(range(V))
        # Precompute per-view centroid FIM bonus (fast approximation)
        fim_bonus = np.zeros(V, dtype=np.float64)
        if eval_poses:
            mid_R, mid_t = eval_poses[len(eval_poses) // 2]
            for v in range(V):
                pts = view_clouds[v]["xyz"]
                if len(pts) > 200:
                    pts = pts[:: max(1, len(pts) // 200)]
                w = np.ones(len(pts))
                fim_bonus[v] = compute_bearing_fim(pts, w, mid_R, mid_t)["logdet"]
            fb_min, fb_max = float(fim_bonus.min()), float(fim_bonus.max())
            if fb_max > fb_min:
                fim_bonus = (fim_bonus - fb_min) / (fb_max - fb_min)
            else:
                fim_bonus[:] = 0.0

        for _ in range(M):
            best_v, best_g = -1, -1.0
            for v in avail:
                gain = float(np.sum(eq_occ[v] & ~covered)) + 0.02 * eq_occ.shape[1] * fim_bonus[v] / M
                if gain > best_g:
                    best_g, best_v = gain, v
            chosen.append(best_v)
            covered |= eq_occ[best_v]
            avail.remove(best_v)
        return chosen

    raise ValueError(f"Unknown NBV method: {method}")
