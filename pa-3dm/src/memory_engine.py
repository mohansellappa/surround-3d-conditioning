"""
Provenance-Aware Closed-Loop 3D Surfel Memory (PA-3DM) and all memory baselines.

Every surfel m_i tracks explicit epistemic provenance:
  - xyz      : 3D position (float32)
  - rgb      : appearance color in [0, 1] (float32)
  - var_z    : depth/position variance proxy (float32)
  - hop      : continuous effective generation hop count h_i >= 0 (0 = real input anchor)
  - rho      : provenance reliability weight exp(-lam_h * hop) * (var0 / (var0 + var_z))
  - is_anchor: bool (True strictly for initial grounded real input views, h = 0)
  - last_step: integer chunk/frame index when last observed/updated
  - hits     : observation count eta_i
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter

import os
SOPCS_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "so-pcs", "src"))
if SOPCS_SRC not in sys.path:
    sys.path.insert(0, SOPCS_SRC)

from spherical_math import erp_directions


@dataclass
class MemoryConfig:
    mode: str = "pa3dm"            # open_loop, kv_cache, naive_overwrite, naive_ema, naive_kalman, pa3dm
    voxel_size: float = 0.22       # spatial fusion resolution (m) — scaled per scene
    lam_h: float = 0.65            # exponential provenance decay rate
    ema_alpha: float = 0.35        # constant weight for naive_ema
    var0: float = 0.04             # baseline grounded observation variance
    sigma_gen: float = 0.08        # assumed per-hop generation noise std
    rho_min_admit: float = 0.03    # minimum reliability to admit new synthesized surfel
    hole_dist_penalty: float = 0.06  # extra hop penalty per normalized hole-distance unit
    protect_anchors: bool = True   # hard invariant: never overwrite/evict h=0 real anchors
    use_hop_decay: bool = True     # weight fusion precision by exp(-lam_h * hop)
    use_ray_carving: bool = True   # downweight/prune high-hop floating ghosts seen through by low-hop rays
    use_hole_penalty: bool = True  # increment hop by hole distance transform
    use_edge_gate: bool = True     # reject flying-pixel depth discontinuities when lifting into PA-3DM
    edge_grad_thresh: float = 0.14 # relative |d - median_3x3| / d threshold for outlier rejection
    carve_margin: float = 0.45     # depth margin (m) for conflict-aware ray carving
    carve_decay: float = 0.45      # multiplicative reliability drop per conflict
    kv_window: int = 2             # cache size for kv_cache mode (includes sink chunk 0)
    max_surfels: Optional[int] = None   # bounded memory cap B_max (None = unbounded)
    eviction: str = "pa3dm"        # pa3dm, fifo, lru, random, conf_only
    tau_stale: float = 12.0        # staleness decay constant for PA-3DM eviction
    splat_radius_px: int = 1


def _pack_voxel_keys(xyz: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """Map 3D coordinates to deterministic int64 voxel hash keys (safe offset)."""
    q = np.floor(xyz / voxel_size).astype(np.int64)
    # Offset by +500000 so keys stay non-negative (supports +/- 100 km at 0.2 m voxels!)
    qx = np.clip(q[:, 0] + 500000, 0, 999999)
    qy = np.clip(q[:, 1] + 500000, 0, 999999)
    qz = np.clip(q[:, 2] + 500000, 0, 999999)
    # Use structured 64-bit packing: 20 bits per axis (0..1,048,575)
    keys = (qx << 40) | (qy << 20) | qz
    return keys, q


class ProvenanceMemory3D:
    """Persistent voxel-hashed 3D surfel memory with epistemic provenance tracking."""

    def __init__(self, init_xyz: np.ndarray, init_rgb: np.ndarray, init_conf: np.ndarray,
                 cfg: MemoryConfig):
        self.cfg = cfg
        # Quantize initial real-view point cloud into grounded h=0 anchor surfels
        vsz = cfg.voxel_size
        keys, _ = _pack_voxel_keys(init_xyz, vsz)
        # Keep highest-confidence point per voxel for clean initial anchor map
        order = np.argsort(init_conf)[::-1]
        k_ord = keys[order]
        _, first = np.unique(k_ord, return_index=True)
        idx = order[first]

        M = len(idx)
        self.xyz = init_xyz[idx].astype(np.float32).copy()
        self.rgb = np.clip(init_rgb[idx].astype(np.float32), 0.0, 1.0).copy()
        c0 = np.clip(init_conf[idx].astype(np.float32), 0.05, 1.0)
        self.var_z = (cfg.var0 / np.maximum(c0, 0.1)).astype(np.float32)
        self.hop = np.zeros(M, dtype=np.float32)            # h = 0 for all grounded real views!
        self.rho = np.ones(M, dtype=np.float32)             # max reliability for real anchors!
        self.is_anchor = np.ones(M, dtype=bool)
        self.last_step = np.zeros(M, dtype=np.int32)
        self.created_step = np.zeros(M, dtype=np.int32)
        self.hits = np.ones(M, dtype=np.float32)
        self.keys = keys[idx].astype(np.int64)
        self._key_to_idx: Dict[int, int] = {int(k): i for i, k in enumerate(self.keys)}
        self.n_anchors = M

        # For KV-cache baseline (stores recent lifted frames + sink chunk 0)
        self.kv_sink: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.kv_recent: deque = deque(maxlen=max(1, cfg.kv_window - 1))

        # Bookkeeping statistics
        self.stats_evicted = 0
        self.stats_carved = 0
        self.stats_anchors_overwritten = 0

    def __len__(self) -> int:
        return len(self.xyz)

    def _recompute_rho_vec(self, hop: np.ndarray, var_z: np.ndarray) -> np.ndarray:
        decay = np.exp(-self.cfg.lam_h * hop) if self.cfg.use_hop_decay else np.ones_like(hop)
        prec_term = self.cfg.var0 / (self.cfg.var0 + np.maximum(var_z, 1e-5))
        return np.clip(decay * prec_term, 0.0, 1.0).astype(np.float32)

    def render_erp(
        self,
        R: np.ndarray,
        t: np.ndarray,
        H: int = 96,
        W: int = 192,
        max_depth: float = 100.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Z-buffered ERP rendering returning:
          (rgb [H,W,3], depth [H,W], mask [H,W] bool, rho_map [H,W], hop_map [H,W]).
        For kv_cache mode, composites static P0 anchors + cached chunk 0 (sink) + recent chunks.
        """
        if self.cfg.mode == "kv_cache":
            parts_x = [self.xyz]
            parts_c = [self.rgb]
            parts_r = [self.rho]
            parts_h = [self.hop]
            if self.kv_sink is not None:
                sx, sc, sh = self.kv_sink
                parts_x.append(sx); parts_c.append(sc)
                parts_r.append(np.full(len(sx), 0.7, dtype=np.float32))
                parts_h.append(sh)
            for rx, rc, rh in self.kv_recent:
                parts_x.append(rx); parts_c.append(rc)
                parts_r.append(np.full(len(rx), 0.75, dtype=np.float32))
                parts_h.append(rh)
            xyz = np.concatenate(parts_x, axis=0)
            rgb_src = np.concatenate(parts_c, axis=0)
            rho_src = np.concatenate(parts_r, axis=0)
            hop_src = np.concatenate(parts_h, axis=0)
        else:
            xyz, rgb_src, rho_src, hop_src = self.xyz, self.rgb, self.rho, self.hop

        rgb = np.zeros((H, W, 3), dtype=np.float32)
        dep = np.zeros((H, W), dtype=np.float32)
        msk = np.zeros((H, W), dtype=bool)
        rho_map = np.zeros((H, W), dtype=np.float32)
        hop_map = np.full((H, W), 99.0, dtype=np.float32)
        if len(xyz) == 0:
            return rgb, dep, msk, rho_map, hop_map

        Xc = (xyz.astype(np.float64) - t[None, :]) @ R
        r = np.linalg.norm(Xc, axis=1)
        valid = (r > 0.15) & (r < max_depth)
        if not np.any(valid):
            return rgb, dep, msk, rho_map, hop_map
        Xc = Xc[valid]
        rv = r[valid].astype(np.float32)
        cv = rgb_src[valid]
        rhv = rho_src[valid]
        hpv = hop_src[valid]
        u = Xc / rv[:, None]

        phi = np.arcsin(np.clip(u[:, 1], -1.0, 1.0))
        lam = np.arctan2(u[:, 0], -u[:, 2])
        rr = np.clip(np.round((0.5 * math.pi - phi) * (H / math.pi) - 0.5).astype(np.int32), 0, H - 1)
        cc = np.round((lam + math.pi) * (W / (2.0 * math.pi)) - 0.5).astype(np.int32) % W

        # Only render reliable surfels in PA-3DM (suppresses low-rho decaying ghosts!)
        if self.cfg.mode == "pa3dm":
            keep_r = self.is_anchor | (self.rho >= 0.08)
            if not np.all(keep_r):
                xyz, rgb_src, rho_src, hop_src = xyz[keep_r], rgb_src[keep_r], rho_src[keep_r], hop_src[keep_r]

        # Painter's algorithm: farthest first so nearest writes last; break ties by higher reliability!
        score_order = rv - 0.02 * rhv
        order = np.argsort(score_order)[::-1]
        rr_s, cc_s = rr[order], cc[order]
        r_s, c_s, rh_s, hp_s = rv[order], cv[order], rhv[order], hpv[order]

        rad = self.cfg.splat_radius_px
        offsets = [
            (dy, dx)
            for dy in range(-rad, rad + 1)
            for dx in range(-rad, rad + 1)
            if dy * dy + dx * dx <= rad * rad + (1 if rad == 1 else 0)
        ]
        rgb_f = rgb.reshape(-1, 3)
        dep_f = dep.reshape(-1)
        msk_f = msk.reshape(-1)
        rho_f = rho_map.reshape(-1)
        hop_f = hop_map.reshape(-1)

        for dy, dx in offsets:
            ry = np.clip(rr_s + dy, 0, H - 1)
            cx = (cc_s + dx) % W
            fi = ry * W + cx
            rgb_f[fi] = c_s
            dep_f[fi] = r_s
            msk_f[fi] = True
            rho_f[fi] = rh_s
            hop_f[fi] = hp_s

        return rgb, dep, msk, rho_map, hop_map

    def _carve_ghosts(
        self,
        R: np.ndarray,
        t: np.ndarray,
        obs_dep: np.ndarray,
        obs_hop: np.ndarray,
    ) -> None:
        """
        Conflict-aware ray carving: if a reliable low-hop observation sees strictly
        BEHIND an existing high-hop non-anchor surfel (z_obs > z_surfel + margin),
        decay that floating hallucinated surfel's reliability (and prune if dead).
        """
        if len(self.xyz) == 0:
            return
        H, W = obs_dep.shape
        cand = (~self.is_anchor) & (self.hop > 0.75)
        if not np.any(cand):
            return
        ci = np.where(cand)[0]
        Xc = (self.xyz[ci].astype(np.float64) - t[None, :]) @ R
        r = np.linalg.norm(Xc, axis=1)
        in_rng = (r > 0.3) & (r < 60.0)
        if not np.any(in_rng):
            return
        ci = ci[in_rng]
        Xc = Xc[in_rng]
        r = r[in_rng]
        u = Xc / r[:, None]
        phi = np.arcsin(np.clip(u[:, 1], -1.0, 1.0))
        lam = np.arctan2(u[:, 0], -u[:, 2])
        rr = np.clip(np.round((0.5 * math.pi - phi) * (H / math.pi) - 0.5).astype(np.int32), 0, H - 1)
        cc = np.round((lam + math.pi) * (W / (2.0 * math.pi)) - 0.5).astype(np.int32) % W

        z_seen = obs_dep[rr, cc]
        h_seen = obs_hop[rr, cc]
        # Free-space violation: ray passed clearly past surfel with LOWER hop!
        conflict = (z_seen > r + self.cfg.carve_margin) & (h_seen < self.hop[ci] - 0.25)
        if np.any(conflict):
            bad_idx = ci[conflict]
            self.rho[bad_idx] *= self.cfg.carve_decay
            self.var_z[bad_idx] *= (1.0 / max(self.cfg.carve_decay, 0.05))
            self.stats_carved += int(len(bad_idx))

    def _evict_if_needed(self, step: int) -> None:
        cap = self.cfg.max_surfels
        if cap is None or len(self.xyz) <= cap:
            return
        n_remove = len(self.xyz) - cap
        ev = self.cfg.eviction
        N = len(self.xyz)

        if ev == "pa3dm":
            # Never evict grounded h=0 real anchors (priority = +inf)!
            age = np.maximum(0.0, float(step) - self.last_step.astype(np.float32))
            prio = self.rho * (1.0 + 0.4 * np.log1p(self.hits)) * np.exp(-age / self.cfg.tau_stale)
            if self.cfg.protect_anchors:
                prio = np.where(self.is_anchor, np.inf, prio)
        elif ev == "lru":
            prio = self.last_step.astype(np.float32)
        elif ev == "fifo":
            prio = self.created_step.astype(np.float32)
        elif ev == "conf_only":
            prio = self.rho.astype(np.float32)
        elif ev == "random":
            prio = np.random.default_rng(step + 17).random(N).astype(np.float32)
        else:
            raise ValueError(f"Unknown eviction policy: {ev}")

        # Evict lowest-priority surfels (cannot remove infinite-priority anchors unless N_anchors > cap)
        keep_mask = np.ones(N, dtype=bool)
        if n_remove < N:
            drop_idx = np.argpartition(prio, n_remove)[:n_remove]
            # Safety: if finite check leaves anchors, cap drops strictly to non-anchors
            if ev == "pa3dm" and self.cfg.protect_anchors:
                finite_idx = np.where(~self.is_anchor)[0]
                if len(finite_idx) > 0:
                    k_drop = min(n_remove, len(finite_idx))
                    sub_drop = np.argpartition(prio[finite_idx], k_drop - 1)[:k_drop]
                    drop_idx = finite_idx[sub_drop]
                else:
                    return
            keep_mask[drop_idx] = False
        self._apply_keep_mask(keep_mask)
        self.stats_evicted += int(np.sum(~keep_mask))

    def _apply_keep_mask(self, keep: np.ndarray) -> None:
        self.xyz = self.xyz[keep]
        self.rgb = self.rgb[keep]
        self.var_z = self.var_z[keep]
        self.hop = self.hop[keep]
        self.rho = self.rho[keep]
        self.is_anchor = self.is_anchor[keep]
        self.last_step = self.last_step[keep]
        self.created_step = self.created_step[keep]
        self.hits = self.hits[keep]
        self.keys = self.keys[keep]
        self._key_to_idx = {int(k): i for i, k in enumerate(self.keys)}

    def update(
        self,
        step: int,
        R: np.ndarray,
        t: np.ndarray,
        gen_rgb: np.ndarray,
        gen_dep: np.ndarray,
        cond_mask: np.ndarray,
        cond_hop: np.ndarray,
        stride: int = 2,
        max_depth: float = 55.0,
    ) -> None:
        """
        Lift synthesized 360-deg frame (gen_rgb, gen_dep) back to 3D and fuse into memory.
        """
        mode = self.cfg.mode
        if mode == "open_loop":
            return

        H, W = gen_dep.shape
        dirs_local = erp_directions(H, W)
        dirs_world = dirs_local @ R.T

        # Compute per-pixel effective provenance hop count h_new
        if self.cfg.use_hole_penalty:
            # Distance (in pixels) from nearest valid conditioning pixel, circular horizontally
            pad_w = 16
            m_pad = np.pad(cond_mask.astype(np.uint8), ((0, 0), (pad_w, pad_w)), mode="wrap")
            dist_pad = distance_transform_edt(m_pad == 0)
            hole_dist = dist_pad[:, pad_w:-pad_w].astype(np.float32)
            # Covered h=0 pixels anchor cleanly with tiny increment; any h>0 synthesized
            # pixel generates a correlated recursive child (hop += 1.0 per loop, matching Thm. 1!)
            parent_h = np.where(cond_mask, cond_hop, 0.0).astype(np.float32)
            is_real_parent = cond_mask & (parent_h < 0.05)
            h_new_full = np.where(
                is_real_parent,
                0.35,
                np.where(
                    cond_mask,
                    parent_h + 1.0,
                    1.0 + self.cfg.hole_dist_penalty * hole_dist,
                ),
            ).astype(np.float32)
        else:
            h_new_full = np.where(cond_mask, cond_hop + 0.12, 1.0).astype(np.float32)

        # Compute per-pixel flying-pixel discontinuity mask (classic 3x3 median depth gate)
        if mode == "pa3dm" and self.cfg.use_edge_gate:
            pad_d = np.pad(gen_dep, ((0, 0), (1, 1)), mode="wrap")
            med_d = median_filter(pad_d, size=3)[:, 1:-1]
            rel_jump = np.abs(gen_dep - med_d) / np.maximum(med_d, 0.25)
            clean_lift = rel_jump <= self.cfg.edge_grad_thresh
        else:
            clean_lift = np.ones((H, W), dtype=bool)

        # Optional conflict-aware ray carving BEFORE adding new surfels (use clean pixels only!)
        if mode == "pa3dm" and self.cfg.use_ray_carving:
            carve_dep = np.where(clean_lift, gen_dep, 0.0).astype(np.float32)
            self._carve_ghosts(R, t, carve_dep, h_new_full)
            # Prune dead non-anchor surfels
            alive = self.is_anchor | (self.rho >= 0.015)
            if not np.all(alive):
                self._apply_keep_mask(alive)

        # Stride-sample pixels to lift back into 3D (balanced density & CPU speed)
        ys = np.arange(0, H, stride)
        xs = np.arange(0, W, stride)
        d_sub = gen_dep[np.ix_(ys, xs)].astype(np.float32)
        c_sub = np.clip(gen_rgb[np.ix_(ys, xs)].astype(np.float32), 0.0, 1.0)
        h_sub = h_new_full[np.ix_(ys, xs)].astype(np.float32)
        cl_sub = clean_lift[np.ix_(ys, xs)]
        wdir_sub = dirs_world[np.ix_(ys, xs)].astype(np.float32)

        valid = (d_sub > 0.25) & (d_sub < max_depth) & cl_sub
        if not np.any(valid):
            return
        dv = d_sub[valid]
        cv = c_sub[valid]
        hv = h_sub[valid]
        wdv = wdir_sub[valid]
        xv = t.astype(np.float32)[None, :] + dv[:, None] * wdv

        # Handle fixed KV-cache baseline (stores lifted frame in FIFO ring buffer + chunk 0 sink)
        if mode == "kv_cache":
            entry = (xv, cv, hv)
            if self.kv_sink is None:
                self.kv_sink = entry
            else:
                self.kv_recent.append(entry)
            return

        # Quantize lifted pixels into voxel keys (keep lowest-hop pixel per voxel in this frame!)
        keys_new, _ = _pack_voxel_keys(xv, self.cfg.voxel_size)
        ord_h = np.argsort(hv)
        _, first_u = np.unique(keys_new[ord_h], return_index=True)
        sel = ord_h[first_u]
        xv, cv, hv, kv = xv[sel], cv[sel], hv[sel], keys_new[sel]
        var_new = (self.cfg.sigma_gen ** 2) * (1.0 + 0.5 * hv) + 0.002 * (dv[sel] ** 2)
        rho_new = self._recompute_rho_vec(hv, var_new) if mode == "pa3dm" else np.ones(len(hv), dtype=np.float32)

        new_x, new_c, new_v, new_h, new_r, new_k = [], [], [], [], [], []

        for i in range(len(kv)):
            k_int = int(kv[i])
            if k_int in self._key_to_idx:
                j = self._key_to_idx[k_int]
                # Hard anchor invariant in PA-3DM!
                if mode == "pa3dm" and self.cfg.protect_anchors and self.is_anchor[j]:
                    self.last_step[j] = step
                    self.hits[j] += 1.0
                    continue

                if mode == "naive_overwrite":
                    if self.is_anchor[j]:
                        self.stats_anchors_overwritten += 1
                    self.xyz[j] = xv[i]
                    self.rgb[j] = cv[i]
                    self.var_z[j] = var_new[i]
                    self.hop[j] = hv[i]
                    self.rho[j] = rho_new[i]
                    self.is_anchor[j] = False
                elif mode == "naive_ema":
                    if self.is_anchor[j]:
                        self.stats_anchors_overwritten += 1
                    a = self.cfg.ema_alpha
                    self.xyz[j] = (1.0 - a) * self.xyz[j] + a * xv[i]
                    self.rgb[j] = (1.0 - a) * self.rgb[j] + a * cv[i]
                    self.var_z[j] = (1.0 - a) * self.var_z[j] + a * var_new[i]
                    self.hop[j] = (1.0 - a) * self.hop[j] + a * hv[i]
                    self.is_anchor[j] = False
                elif mode == "naive_kalman":
                    if self.is_anchor[j]:
                        self.stats_anchors_overwritten += 1
                    # Running-average fusion ignoring correlation & hop provenance!
                    n_old = self.hits[j]
                    a = 1.0 / (n_old + 1.0)
                    self.xyz[j] = (1.0 - a) * self.xyz[j] + a * xv[i]
                    self.rgb[j] = (1.0 - a) * self.rgb[j] + a * cv[i]
                    self.var_z[j] = (1.0 - a) * self.var_z[j] + a * var_new[i]
                    self.hop[j] = (1.0 - a) * self.hop[j] + a * hv[i]
                    self.is_anchor[j] = False
                else:
                    # PA-3DM provenance-weighted Bayesian/Kalman fusion (Theorem 1 exact form):
                    # Self-referential re-observations of h>0 surfels decay exponentially by
                    # exp(-lam_h * hop_delta), bounding both recursive bias and variance to O(1)!
                    hop_delta = max(0.0, float(hv[i]) - float(self.hop[j]))
                    if self.cfg.use_hop_decay:
                        decay_step = math.exp(-self.cfg.lam_h * hop_delta)
                        # Cap fusion weight by exponential hop decay on recursive generations
                        p_old = 1.0 / max(float(self.var_z[j]), 1e-4)
                        p_new = decay_step / max(float(var_new[i]), 1e-4)
                        # Never let a strictly higher-hop observation overwrite > decay_step of low-hop!
                        w_new = min(p_new / max(p_old + p_new, 1e-8), decay_step * 0.25)
                    else:
                        p_old = 1.0 / max(float(self.var_z[j]), 1e-4)
                        p_new = 1.0 / max(float(var_new[i]), 1e-4)
                        w_new = p_new / max(p_old + p_new, 1e-8)

                    # Only accept geometry update if consistent with existing surfel (soft depth gate)
                    if float(np.linalg.norm(xv[i] - self.xyz[j])) < 2.2 * self.cfg.voxel_size or not self.cfg.use_hop_decay:
                        self.xyz[j] = (1.0 - w_new) * self.xyz[j] + w_new * xv[i]
                        self.rgb[j] = (1.0 - w_new) * self.rgb[j] + w_new * cv[i]
                        self.hop[j] = min(float(self.hop[j]), float(hv[i]))
                        self.var_z[j] = float(self.var_z[j]) * (1.0 - 0.5 * w_new)
                        self.rho[j] = float(self._recompute_rho_vec(
                            np.array([self.hop[j]], dtype=np.float32),
                            np.array([self.var_z[j]], dtype=np.float32),
                        )[0])
                self.last_step[j] = step
                self.hits[j] += 1.0
            else:
                # Admit new surfel if reliable enough
                if mode == "pa3dm" and rho_new[i] < self.cfg.rho_min_admit:
                    continue
                new_x.append(xv[i]); new_c.append(cv[i]); new_v.append(var_new[i])
                new_h.append(hv[i]); new_r.append(rho_new[i]); new_k.append(k_int)

        if new_x:
            base = len(self.xyz)
            nx = np.array(new_x, dtype=np.float32)
            nc = np.array(new_c, dtype=np.float32)
            nv = np.array(new_v, dtype=np.float32)
            nh = np.array(new_h, dtype=np.float32)
            nr = np.array(new_r, dtype=np.float32)
            nk = np.array(new_k, dtype=np.int64)
            m = len(nx)
            self.xyz = np.concatenate([self.xyz, nx], axis=0)
            self.rgb = np.concatenate([self.rgb, nc], axis=0)
            self.var_z = np.concatenate([self.var_z, nv], axis=0)
            self.hop = np.concatenate([self.hop, nh], axis=0)
            self.rho = np.concatenate([self.rho, nr], axis=0)
            self.is_anchor = np.concatenate([self.is_anchor, np.zeros(m, dtype=bool)], axis=0)
            self.last_step = np.concatenate([self.last_step, np.full(m, step, dtype=np.int32)], axis=0)
            self.created_step = np.concatenate([self.created_step, np.full(m, step, dtype=np.int32)], axis=0)
            self.hits = np.concatenate([self.hits, np.ones(m, dtype=np.float32)], axis=0)
            self.keys = np.concatenate([self.keys, nk], axis=0)
            for idx_off, k_int in enumerate(new_k):
                self._key_to_idx[k_int] = base + idx_off

        if mode == "pa3dm" or self.cfg.max_surfels is not None:
            self._evict_if_needed(step)
