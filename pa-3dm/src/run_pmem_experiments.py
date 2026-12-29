"""
Complete reproducible 6-experiment benchmark suite for Avenue B:
  "Provenance-Aware Closed-Loop 3D Memory for Long-Horizon
   Occlusion-Persistent 360-deg Video Generation" (PA-3DM)

Experiments:
  Exp 1: Exact Theory Verification (Thm 1 recursive variance/bias curves + Prop 1 trade-off)
  Exp 2: 8-Scene Multi-Loop Streaming (3 loops x 12 frames = 36 steps, 7 methods, Wilcoxon tests)
  Exp 3: Generator Drift Bias & Lifting-Noise Stress Test (4 regimes)
  Exp 4: Occlusion-Gap Horizon Sweep (Delta k = 2..18 chunks)
  Exp 5: Bounded-Memory Cap & Eviction Policy Ablation (B_max in {6k, 10k, 16k, None})
  Exp 6: Component Ablations (-Anchors, -HopDecay, -RayCarving, -HolePenalty, -EdgeGate) + lambda_h sweep
  Qual : High-res (144x288 ERP) Visit 1 vs Visit 3, |V3-V1| diff maps, and hop-count map
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SOPCS_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "so-pcs", "src"))
for p in (HERE, SOPCS_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from memory_engine import MemoryConfig, ProvenanceMemory3D
from scenes import build_sparse_view_point_cloud, get_all_scenes, render_erp
from simulator import SimNoiseConfig, build_multiloop_trajectory, synthesize_chunk
from spherical_math import dc_coverage, ws_psnr, ws_ssim

OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(OUT_DIR, exist_ok=True)


def _scene_voxel_size(scene) -> float:
    return 0.55 if scene.is_outdoor else 0.22


def _make_standard_configs(vsz: float) -> Dict[str, MemoryConfig]:
    return {
        "open_loop":       MemoryConfig(mode="open_loop", voxel_size=vsz),
        "kv_w2":           MemoryConfig(mode="kv_cache", kv_window=2, voxel_size=vsz),
        "kv_w5":           MemoryConfig(mode="kv_cache", kv_window=5, voxel_size=vsz),
        "naive_overwrite": MemoryConfig(mode="naive_overwrite", voxel_size=vsz),
        "naive_ema":       MemoryConfig(mode="naive_ema", ema_alpha=0.35, voxel_size=vsz),
        "naive_kalman":    MemoryConfig(mode="naive_kalman", voxel_size=vsz),
        "pa3dm":           MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65),
    }


def _run_rollout(
    scene,
    pc: dict,
    poses: list,
    gt_frames: list,
    cfg: MemoryConfig,
    ncfg: SimNoiseConfig,
    seed: int = 0,
    H: int = 96,
    W: int = 192,
    p0_holes: list = None,
    compute_ssim: bool = True,
) -> dict:
    t0 = time.perf_counter()
    mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfg)
    n_init_anchors = mem.n_anchors
    gen_rgbs, gen_deps, dccs, gt_psnrs, d_errs = [], [], [], [], []
    per_frame_ms = []
    out_holes = [] if p0_holes is None else None

    for k, (R, t) in enumerate(poses):
        gt_r, gt_d = gt_frames[k]
        tf = time.perf_counter()
        cr, cd, cm, crho, chop = mem.render_erp(R, t, H=H, W=W)
        if out_holes is not None:
            out_holes.append(~cm)
        gr, gd = synthesize_chunk(
            gt_r, gt_d, cr, cd, cm, ncfg,
            seed=seed * 1000 + k,
            scene_is_outdoor=scene.is_outdoor,
            cond_rho=crho,
        )
        mem.update(k, R, t, gr, gd, cm, chop, stride=2, max_depth=60.0 if scene.is_outdoor else 30.0)
        per_frame_ms.append(1000.0 * (time.perf_counter() - tf))
        gen_rgbs.append(gr); gen_deps.append(gd)
        dccs.append(dc_coverage(cm))
        gt_psnrs.append(ws_psnr(gr, gt_r))
        d_errs.append(float(np.mean(np.abs(gd - gt_d))))

    dt_ms = 1000.0 * (time.perf_counter() - t0)
    holes = p0_holes if p0_holes is not None else out_holes
    anchor_ret = 100.0 * float(np.sum(mem.is_anchor)) / max(1, n_init_anchors)
    return {
        "gen_rgbs": gen_rgbs,
        "gen_deps": gen_deps,
        "dccs": dccs,
        "gt_psnrs": gt_psnrs,
        "d_errs": d_errs,
        "p0_holes": holes,
        "n_surfels": len(mem),
        "n_anchors_kept": int(np.sum(mem.is_anchor)),
        "anchor_retention_pct": anchor_ret,
        "anchors_overwritten": mem.stats_anchors_overwritten,
        "evicted": mem.stats_evicted,
        "carved": mem.stats_carved,
        "total_ms": dt_ms,
        "ms_per_step": float(np.mean(per_frame_ms)),
    }


def _score_rollout_loops(res: dict, fpl: int, compute_ssim: bool = True) -> dict:
    rg = res["gen_rgbs"]
    hl = res["p0_holes"]
    lc12 = float(np.mean([ws_psnr(rg[fpl + i], rg[i]) for i in range(fpl)]))
    lc13 = float(np.mean([ws_psnr(rg[2 * fpl + i], rg[i]) for i in range(fpl)]))
    lc23 = float(np.mean([ws_psnr(rg[2 * fpl + i], rg[fpl + i]) for i in range(fpl)]))
    hlc12 = float(np.mean([ws_psnr(rg[fpl + i], rg[i], mask=hl[i]) for i in range(fpl)]))
    hlc13 = float(np.mean([ws_psnr(rg[2 * fpl + i], rg[i], mask=hl[i]) for i in range(fpl)]))
    ssim13 = float(np.mean([ws_ssim(rg[2 * fpl + i], rg[i]) for i in range(fpl)])) if compute_ssim else 0.0
    hssim13 = float(np.mean([ws_ssim(rg[2 * fpl + i], rg[i], mask=hl[i]) for i in range(fpl)])) if compute_ssim else 0.0
    return {
        "lc12_psnr": lc12,
        "lc13_psnr": lc13,
        "lc23_psnr": lc23,
        "hlc12_psnr": hlc12,
        "hlc13_psnr": hlc13,
        "lc13_ssim": ssim13,
        "hlc13_ssim": hssim13,
        "gt_l1": float(np.mean(res["gt_psnrs"][:fpl])),
        "gt_l2": float(np.mean(res["gt_psnrs"][fpl:2 * fpl])),
        "gt_l3": float(np.mean(res["gt_psnrs"][2 * fpl:])),
        "gt_drift": float(np.mean(res["gt_psnrs"][2 * fpl:]) - np.mean(res["gt_psnrs"][:fpl])),
        "derr_l1": float(np.mean(res["d_errs"][:fpl])),
        "derr_l2": float(np.mean(res["d_errs"][fpl:2 * fpl])),
        "derr_l3": float(np.mean(res["d_errs"][2 * fpl:])),
        "dc_l1": float(np.mean(res["dccs"][:fpl])),
        "dc_l3": float(np.mean(res["dccs"][2 * fpl:])),
        "n_surfels": res["n_surfels"],
        "anchor_retention_pct": res["anchor_retention_pct"],
        "anchors_overwritten": res["anchors_overwritten"],
        "carved": res["carved"],
        "evicted": res["evicted"],
        "ms_per_step": res["ms_per_step"],
    }


def run_exp1_theory():
    """Exact numerical verification of Theorem 1 (bias & variance scaling over K=1..60 loops)."""
    print("\n[Exp 1] Theory Verification (Thm 1 Drift Stability & Prop 1 Trade-off)...")
    t0 = time.perf_counter()
    K = 60
    n_trials = 2000
    sigma0 = 0.08
    sigma_eps = 0.12
    b = 0.06
    alpha_ema = 0.35
    alpha0 = 0.65
    lam_h = 0.65

    rng = np.random.default_rng(42)
    x_ow = rng.normal(0.0, sigma0, n_trials)
    x_ema = x_ow.copy()
    x_kal = x_ow.copy()
    x_pa = x_ow.copy()
    x_anc = x_ow.copy()  # h=0 real anchor

    curves = {m: {"bias_mc": [], "var_mc": [], "bias_th": [], "var_th": []}
              for m in ["overwrite", "ema", "kalman", "pa3dm", "anchor_h0"]}

    sum_h = 0.0
    sum_h2 = 0.0
    sum_pa = 0.0
    sum_pa2 = 0.0

    for k in range(1, K + 1):
        eps = rng.normal(0.0, sigma_eps, n_trials)
        # Correlated recursive generation observation: y_k = x_{k-1} + b + eps_k
        x_ow = x_ow + b + eps
        x_ema = x_ema + alpha_ema * (b + eps)
        a_kal = 1.0 / (k + 1.0)
        x_kal = x_kal + a_kal * (b + eps)
        a_pa = alpha0 * math.exp(-lam_h * k)
        x_pa = x_pa + a_pa * (b + eps)

        sum_h += a_kal
        sum_h2 += a_kal * a_kal
        sum_pa += a_pa
        sum_pa2 += a_pa * a_pa

        for m, arr, bt, vt in [
            ("overwrite", x_ow, k * b, sigma0**2 + k * sigma_eps**2),
            ("ema", x_ema, k * alpha_ema * b, sigma0**2 + k * (alpha_ema**2) * sigma_eps**2),
            ("kalman", x_kal, b * sum_h, sigma0**2 + (sigma_eps**2) * sum_h2),
            ("pa3dm", x_pa, b * sum_pa, sigma0**2 + (sigma_eps**2) * sum_pa2),
            ("anchor_h0", x_anc, 0.0, sigma0**2),
        ]:
            curves[m]["bias_mc"].append(float(np.mean(arr)))
            curves[m]["var_mc"].append(float(np.var(arr)))
            curves[m]["bias_th"].append(float(bt))
            curves[m]["var_th"].append(float(vt))

    # Prop 1 asymptotic bias vs 1-hop admission reliability exp(-lam_h)
    prop1 = []
    for lh in np.linspace(0.15, 2.5, 20):
        asymp_bias = float(abs(b) * alpha0 / (math.exp(lh) - 1.0))
        asymp_var = float(sigma0**2 + (sigma_eps**2 * alpha0**2) / (math.exp(2.0 * lh) - 1.0))
        admit_rel = float(math.exp(-lh))
        prop1.append({"lam_h": float(lh), "asymp_bias": asymp_bias,
                      "asymp_var": asymp_var, "one_hop_rel": admit_rel})

    out = {"K": K, "n_trials": n_trials, "sigma0": sigma0, "sigma_eps": sigma_eps,
           "b": b, "lam_h": lam_h, "alpha0": alpha0, "alpha_ema": alpha_ema,
           "pa3dm_bias_bound": float(abs(b) * alpha0 / (math.exp(lam_h) - 1.0)),
           "pa3dm_var_bound": float(sigma0**2 + (sigma_eps**2 * alpha0**2) / (math.exp(2.0 * lam_h) - 1.0)),
           "kalman_var_bound": float(sigma0**2 + (sigma_eps**2) * (math.pi**2 / 6.0 - 1.0)),
           "curves": curves, "prop1_pareto": prop1}
    with open(os.path.join(OUT_DIR, "exp1_theory.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 1] Done in {time.perf_counter()-t0:.2f}s | PA-3DM K=60 bias={curves['pa3dm']['bias_mc'][-1]:.4f} (bound {out['pa3dm_bias_bound']:.4f}) vs OW={curves['overwrite']['bias_mc'][-1]:.2f}")
    return out


def run_exp2_multiloop(scenes, precomp):
    """Core 8-scene x 3-loop x 12-frame (36 steps) benchmark across all 7 methods (3 seeds each)."""
    print("\n[Exp 2] 8-Scene Multi-Loop Occlusion-Persistent Streaming...")
    t0 = time.perf_counter()
    ncfg = SimNoiseConfig(sigma_hall_rgb=0.20, sigma_hall_dep=0.45, sigma_enc_rgb=0.015,
                          bias_rgb=0.012, bias_dep=0.035, sigma_lift_dep=0.04, outlier_frac=0.03)
    methods = ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_ema", "naive_kalman", "pa3dm"]
    records = []
    per_loop_curves = {m: {"gt_psnr": np.zeros(36), "d_err": np.zeros(36), "dc_cov": np.zeros(36)} for m in methods}

    n_seeds = 3
    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        poses = precomp[s.name]["poses"]
        gt_frames = precomp[s.name]["gt_frames"]
        cfgs = _make_standard_configs(_scene_voxel_size(s))

        # Reference open_loop hole masks (deterministic given P0)
        ref_ol = _run_rollout(s, pc, poses, gt_frames, cfgs["open_loop"], ncfg, seed=0, compute_ssim=False)
        p0_holes = ref_ol["p0_holes"]

        for m in methods:
            seed_scores = []
            for sd in range(n_seeds):
                res = _run_rollout(s, pc, poses, gt_frames, cfgs[m], ncfg,
                                   seed=sd + 10 * s_idx, p0_holes=p0_holes, compute_ssim=(sd == 0))
                sc = _score_rollout_loops(res, fpl=12, compute_ssim=(sd == 0))
                seed_scores.append(sc)
                per_loop_curves[m]["gt_psnr"] += np.array(res["gt_psnrs"]) / (len(scenes) * n_seeds)
                per_loop_curves[m]["d_err"] += np.array(res["d_errs"]) / (len(scenes) * n_seeds)
                per_loop_curves[m]["dc_cov"] += np.array(res["dccs"]) / (len(scenes) * n_seeds)

            avg = {k: float(np.mean([x[k] for x in seed_scores])) for k in seed_scores[0]}
            # Keep SSIM from seed 0 (exact)
            avg["lc13_ssim"] = seed_scores[0]["lc13_ssim"]
            avg["hlc13_ssim"] = seed_scores[0]["hlc13_ssim"]
            avg.update({"scene": s.name, "method": m})
            records.append(avg)
        print(f"  done scene {s_idx+1}/{len(scenes)}: {s.name}", flush=True)

    # Exact paired Wilcoxon signed-rank tests: PA-3DM vs every baseline on hLC(1,3), LC(1,3), dErr-L3
    stat_tests = {}
    ref = {r["scene"]: r for r in records if r["method"] == "pa3dm"}
    sc_names = sorted(ref.keys())
    for base in methods:
        if base == "pa3dm": continue
        br = {r["scene"]: r for r in records if r["method"] == base}
        stat_tests[base] = {}
        for metric in ["hlc13_psnr", "lc13_psnr", "derr_l3", "gt_drift", "dc_l3"]:
            a = np.array([ref[k][metric] for k in sc_names])
            b = np.array([br[k][metric] for k in sc_names])
            try:
                _, p = stats.wilcoxon(a, b)
            except Exception:
                p = 1.0
            stat_tests[base][metric] = {"diff": float(np.mean(a - b)), "wilcoxon_p": float(p)}

    curves_json = {m: {k: [float(x) for x in v] for k, v in d.items()} for m, d in per_loop_curves.items()}
    out = {"methods": methods, "records": records, "stat_tests": stat_tests, "step_curves": curves_json}
    with open(os.path.join(OUT_DIR, "exp2_multiloop.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 2] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def run_exp3_noise_drift(scenes, precomp):
    """4 drift/noise regimes across all 8 scenes."""
    print("\n[Exp 3] Recursive Drift Bias & Lifting-Noise Stress Test...")
    t0 = time.perf_counter()
    regimes = [
        ("clean",    SimNoiseConfig(0.20, 0.45, 0.005, 0.000, 0.000, 0.010, 0.00)),
        ("mild",     SimNoiseConfig(0.20, 0.45, 0.010, 0.008, 0.020, 0.030, 0.02)),
        ("moderate", SimNoiseConfig(0.20, 0.45, 0.018, 0.016, 0.050, 0.055, 0.05)),
        ("severe",   SimNoiseConfig(0.22, 0.55, 0.025, 0.026, 0.085, 0.085, 0.09)),
    ]
    methods = ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_ema", "naive_kalman", "pa3dm"]
    records = []
    for rname, ncfg in regimes:
        for s_idx, s in enumerate(scenes):
            pc = precomp[s.name]["pc"]
            poses = precomp[s.name]["poses"]
            gt_frames = precomp[s.name]["gt_frames"]
            cfgs = _make_standard_configs(_scene_voxel_size(s))
            p0_h = _run_rollout(s, pc, poses, gt_frames, cfgs["open_loop"], ncfg, seed=s_idx, compute_ssim=False)["p0_holes"]
            for m in methods:
                res = _run_rollout(s, pc, poses, gt_frames, cfgs[m], ncfg, seed=s_idx, p0_holes=p0_h, compute_ssim=False)
                sc = _score_rollout_loops(res, fpl=12, compute_ssim=False)
                sc.update({"regime": rname, "scene": s.name, "method": m})
                records.append(sc)
    out = {"regimes": [r[0] for r in regimes], "methods": methods, "records": records}
    with open(os.path.join(OUT_DIR, "exp3_noise_drift.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 3] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def run_exp4_occlusion_gap(scenes, precomp):
    """
    Occlusion-Gap Horizon Sweep: Visit A (chunk 0) -> travel away for Delta k chunks ->
    revisit exact same pose A at chunk Delta k (measuring revisit hLC & depth error!).
    Uses a true multi-view-occluded trajectory where chunks 1..Delta k-1 look away/elsewhere.
    """
    print("\n[Exp 4] Occlusion-Gap Horizon Sweep (Delta k = 2..18)...")
    t0 = time.perf_counter()
    gaps = [2, 4, 6, 10, 14, 18]
    methods = ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_kalman", "pa3dm"]
    ncfg = SimNoiseConfig(sigma_hall_rgb=0.22, sigma_hall_dep=0.45, sigma_enc_rgb=0.015,
                          bias_rgb=0.012, bias_dep=0.035, sigma_lift_dep=0.04, outlier_frac=0.03)
    records = []

    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        # Base 12-pose loop; start at frame 0, then advance around the loop, and force revisit of pose 6 (opposite side of scene!)
        one_loop, _ = build_multiloop_trajectory(s, n_loops=1, frames_per_loop=12)
        pose_target = one_loop[6]  # Far opposite occluded region!
        vsz = _scene_voxel_size(s)

        for dk in gaps:
            # Build path: frame 0..5 (away), frame 6 = pose_target (VISIT 1), frames 7..7+dk-2 (away!), last = pose_target (VISIT 2)
            away = [one_loop[(7 + j) % 12] for j in range(dk - 1)]
            seq = one_loop[:6] + [pose_target] + away + [pose_target]
            gt_f = [render_erp(s, R, t, H=96, W=192)[:2] for R, t in seq]
            v1_idx = 6
            v2_idx = len(seq) - 1
            cfgs = _make_standard_configs(vsz)
            ol_res = _run_rollout(s, pc, seq, gt_f, cfgs["open_loop"], ncfg, seed=s_idx, compute_ssim=False)
            p0_h = ol_res["p0_holes"]

            for m in methods:
                res = _run_rollout(s, pc, seq, gt_f, cfgs[m], ncfg, seed=s_idx, p0_holes=p0_h, compute_ssim=False)
                hlc = ws_psnr(res["gen_rgbs"][v2_idx], res["gen_rgbs"][v1_idx], mask=p0_h[v1_idx])
                lc = ws_psnr(res["gen_rgbs"][v2_idx], res["gen_rgbs"][v1_idx])
                derr = float(np.mean(np.abs(res["gen_deps"][v2_idx] - gt_f[v2_idx][1])))
                dc = res["dccs"][v2_idx]
                records.append({"scene": s.name, "gap": dk, "method": m,
                                "hlc_psnr": hlc, "lc_psnr": lc, "derr": derr, "dc_cov": dc})
    out = {"gaps": gaps, "methods": methods, "records": records}
    with open(os.path.join(OUT_DIR, "exp4_occlusion_gap.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 4] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def run_exp5_bounded_memory(scenes, precomp):
    """Bounded Memory Cap & Eviction Policy Ablation (B_max in {6000, 10000, 16000, None})."""
    print("\n[Exp 5] Bounded-Memory Budget & Eviction Policy Ablation...")
    t0 = time.perf_counter()
    caps = [6000, 10000, 16000, None]
    policies = ["fifo", "lru", "random", "conf_only", "pa3dm"]
    ncfg = SimNoiseConfig(sigma_hall_rgb=0.20, sigma_hall_dep=0.45, sigma_enc_rgb=0.015,
                          bias_rgb=0.012, bias_dep=0.035, sigma_lift_dep=0.04, outlier_frac=0.03)
    records = []

    for cap in caps:
        for s_idx, s in enumerate(scenes):
            pc = precomp[s.name]["pc"]
            poses = precomp[s.name]["poses"]
            gt_frames = precomp[s.name]["gt_frames"]
            vsz = _scene_voxel_size(s)
            p0_h = _run_rollout(s, pc, poses, gt_frames, MemoryConfig(mode="open_loop", voxel_size=vsz),
                                ncfg, seed=s_idx, compute_ssim=False)["p0_holes"]
            for pol in policies:
                cfg = MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65,
                                   max_surfels=cap, eviction=pol,
                                   protect_anchors=(pol == "pa3dm"))
                res = _run_rollout(s, pc, poses, gt_frames, cfg, ncfg, seed=s_idx, p0_holes=p0_h, compute_ssim=False)
                sc = _score_rollout_loops(res, fpl=12, compute_ssim=False)
                sc.update({"cap": -1 if cap is None else cap, "policy": pol, "scene": s.name})
                records.append(sc)
    out = {"caps": [-1 if c is None else c for c in caps], "policies": policies, "records": records}
    with open(os.path.join(OUT_DIR, "exp5_bounded_memory.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 5] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def run_exp6_ablations(scenes, precomp):
    """Leave-one-out PA-3DM component ablations + lambda_h sweep."""
    print("\n[Exp 6] Component Ablations & lambda_h Sensitivity Sweep...")
    t0 = time.perf_counter()
    ncfg = SimNoiseConfig(sigma_hall_rgb=0.20, sigma_hall_dep=0.45, sigma_enc_rgb=0.015,
                          bias_rgb=0.012, bias_dep=0.035, sigma_lift_dep=0.04, outlier_frac=0.03)
    ab_records = []
    lam_records = []

    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        poses = precomp[s.name]["poses"]
        gt_frames = precomp[s.name]["gt_frames"]
        vsz = _scene_voxel_size(s)
        p0_h = _run_rollout(s, pc, poses, gt_frames, MemoryConfig(mode="open_loop", voxel_size=vsz),
                            ncfg, seed=s_idx, compute_ssim=False)["p0_holes"]

        variants = {
            "Full PA-3DM":   MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65),
            "-Anchors":      MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, protect_anchors=False),
            "-HopDecay":     MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, use_hop_decay=False),
            "-RayCarving":   MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, use_ray_carving=False),
            "-HolePenalty":  MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, use_hole_penalty=False),
            "-EdgeGate":     MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, use_edge_gate=False),
        }
        for vname, cfg in variants.items():
            res = _run_rollout(s, pc, poses, gt_frames, cfg, ncfg, seed=s_idx, p0_holes=p0_h, compute_ssim=False)
            sc = _score_rollout_loops(res, fpl=12, compute_ssim=False)
            sc.update({"variant": vname, "scene": s.name})
            ab_records.append(sc)

        for lh in [0.0, 0.2, 0.4, 0.65, 1.0, 1.5, 2.5]:
            cfg = MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=lh)
            res = _run_rollout(s, pc, poses, gt_frames, cfg, ncfg, seed=s_idx, p0_holes=p0_h, compute_ssim=False)
            sc = _score_rollout_loops(res, fpl=12, compute_ssim=False)
            sc.update({"lam_h": lh, "scene": s.name})
            lam_records.append(sc)

    out = {"ablations": ab_records, "lambda_sweep": lam_records}
    with open(os.path.join(OUT_DIR, "exp6_ablations.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 6] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def save_qualitative(scenes):
    """Save crisp higher-res Visit 1 vs Visit 3, |V3-V1| diff heatmaps, and provenance hop map."""
    print("\n[Qual] Rendering qualitative closed-loop revisit bundle...")
    t0 = time.perf_counter()
    H, W = 128, 256
    ncfg = SimNoiseConfig(sigma_hall_rgb=0.22, sigma_hall_dep=0.45, sigma_enc_rgb=0.012,
                          bias_rgb=0.016, bias_dep=0.045, sigma_lift_dep=0.045, outlier_frac=0.04)
    s = [sc for sc in scenes if sc.name == "MultiRoom"][0]
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=112, hfov_deg=90.0)
    poses, _ = build_multiloop_trajectory(s, n_loops=3, frames_per_loop=12)
    gt_frames = [render_erp(s, R, t, H=H, W=W)[:2] for R, t in poses]
    cfgs = _make_standard_configs(0.22)
    focus_i = 6  # Opposite occluded side of MultiRoom!

    bundle = {"gt": gt_frames[focus_i][0]}
    for m in ["open_loop", "naive_overwrite", "naive_kalman", "pa3dm"]:
        mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfgs[m])
        rgbs = []
        last_hop = None
        last_rho = None
        for k, (R, t) in enumerate(poses):
            gt_r, gt_d = gt_frames[k]
            cr, cd, cm, crho, chop = mem.render_erp(R, t, H=H, W=W)
            gr, gd = synthesize_chunk(gt_r, gt_d, cr, cd, cm, ncfg, seed=200 + k,
                                      scene_is_outdoor=s.is_outdoor, cond_rho=crho)
            mem.update(k, R, t, gr, gd, cm, chop, stride=2)
            rgbs.append(gr)
            if k == 24 + focus_i:
                last_hop = np.clip(chop, 0.0, 5.0)
                last_rho = crho
        bundle[f"{m}_v1"] = rgbs[focus_i]
        bundle[f"{m}_v3"] = rgbs[24 + focus_i]
        bundle[f"{m}_diff"] = np.mean(np.abs(rgbs[24 + focus_i] - rgbs[focus_i]), axis=2)
        bundle[f"{m}_lc"] = np.array([ws_psnr(rgbs[24 + focus_i], rgbs[focus_i])])
        bundle[f"{m}_derr"] = np.array([float(np.mean(np.abs(gd - gt_frames[-1][1])))])
        if m == "pa3dm":
            bundle["pa3dm_hop"] = last_hop
            bundle["pa3dm_rho"] = last_rho

    np.savez_compressed(os.path.join(OUT_DIR, "qualitative_pmem.npz"), **bundle)
    print(f"  [Qual] Complete in {time.perf_counter()-t0:.1f}s")


def main():
    t_all = time.perf_counter()
    scenes = get_all_scenes()
    print(f"Precomputing 8 scenes x 36-step multi-loop GT ERP frames...")
    precomp = {}
    for s in scenes:
        pc = build_sparse_view_point_cloud(s, s.input_views, img_size=80, hfov_deg=90.0)
        poses, loop_ids = build_multiloop_trajectory(s, n_loops=3, frames_per_loop=12)
        # Render the 12 unique loop poses once and tile x3 for exact loop closure & speed!
        unique_gt = [render_erp(s, R, t, H=96, W=192)[:2] for R, t in poses[:12]]
        gt_frames = unique_gt * 3
        precomp[s.name] = {"pc": pc, "poses": poses, "gt_frames": gt_frames}

    print("Precompute done! Starting experiments...")
    run_exp1_theory()
    run_exp2_multiloop(scenes, precomp)
    run_exp3_noise_drift(scenes, precomp)
    run_exp4_occlusion_gap(scenes, precomp)
    run_exp5_bounded_memory(scenes, precomp)
    run_exp6_ablations(scenes, precomp)
    save_qualitative(scenes)
    print(f"\nALL AVENUE B EXPERIMENTS FINISHED in {(time.perf_counter()-t_all)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
