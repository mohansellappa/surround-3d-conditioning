"""
Comprehensive, reproducible CPU experiment suite for:
  "Spherical-Optimal Point-Cloud Sparsification and Distortion-Compensated
   Conditioning for Camera-Controllable 360-deg Video Generation"

Runs 6 quantitative experiments + high-resolution qualitative renders:
  Exp 1: Sparsity sweep (0.5%-50% + 100% ref) x 8 scenes x 10 methods x 4 path types
  Exp 2: Exact theory verification (Proposition 1 ERP polar bias + Theorem 1 Jensen gap & scaling)
  Exp 3: Depth noise, outliers & hard-10%-drop vs soft reliability gating (Table 7 analog)
  Exp 4: Bearing FIM, CRLB & actual 6-DoF spherical Gauss-Newton pose recovery (Table 3/8 analog)
  Exp 5: Active Next-Best-View (SO-NBV) selection across M={2,3,4,6} views
  Exp 6: Ablations (zone scheme, conf_alpha, pose count, splat radius, latitude profile) + runtime/bandwidth
  Qual : High-res (192x384 ERP + 160x160 perspective crops) visual comparison bundle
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

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from samplers import (
    SAMPLERS,
    sample_sopcs_fib,
    sample_sopcs_hybrid,
    sample_sopcs_multi,
    select_nbv_views,
)
from scenes import (
    build_sparse_view_point_cloud,
    build_test_paths,
    get_all_scenes,
    render_erp,
)
from spherical_math import (
    compute_bearing_fim,
    crop_perspective_from_erp,
    dc_coverage,
    erp_coverage,
    erp_directions,
    erp_row_weights,
    fibonacci_sphere,
    max_void_angle_deg,
    psnr,
    pull_push_fill_erp,
    rotation_error_deg,
    so3_exp,
    solve_spherical_pose_gn,
    spherical_entropy_metrics,
    splat_point_cloud_cubemap_to_erp,
    ws_psnr,
    ws_ssim,
)

OUT_DIR = os.path.abspath(os.path.join(SRC_DIR, "..", "results"))
os.makedirs(OUT_DIR, exist_ok=True)


def _eval_subset_on_path(
    xyz_s: np.ndarray,
    rgb_s: np.ndarray,
    conf_s: np.ndarray,
    eval_poses: list,
    gt_cache: list,
    eval_fib: np.ndarray,
    ent_fib: np.ndarray,
    H: int = 96,
    W: int = 192,
    face_size: int = 80,
    splat_radius_px: int = 1,
    compute_ssim: bool = True,
) -> dict:
    dccs, erpcs, wpsnr_pp, wssim_pp, p_psnr, voids, hns, kls, dep_mae = (
        [], [], [], [], [], [], [], [], []
    )
    for (R, pos), (gt_rgb, gt_dep) in zip(eval_poses, gt_cache):
        rnd_rgb, rnd_dep, msk = splat_point_cloud_cubemap_to_erp(
            xyz_s, rgb_s, R, pos, H=H, W=W, face_size=face_size, splat_radius_px=splat_radius_px
        )
        dcc = dc_coverage(msk)
        erpc = erp_coverage(msk)
        dccs.append(dcc)
        erpcs.append(erpc)

        pp = pull_push_fill_erp(rnd_rgb, msk, levels=5)
        wpsnr_pp.append(ws_psnr(pp, gt_rgb))
        if compute_ssim:
            wssim_pp.append(ws_ssim(pp, gt_rgb))
        # Perspective 90-deg forward crop PSNR (matching Surround Table 1 / Table S2 crop eval!)
        gt_crop = crop_perspective_from_erp(gt_rgb, R, R, out_h=96, out_w=96, hfov_deg=90.0)
        pp_crop = crop_perspective_from_erp(pp, R, R, out_h=96, out_w=96, hfov_deg=90.0)
        p_psnr.append(psnr(pp_crop, gt_crop))

        if np.any(msk):
            dep_mae.append(float(np.mean(np.abs(rnd_dep[msk] - gt_dep[msk]))))
        else:
            dep_mae.append(float("nan"))

        voids.append(max_void_angle_deg(xyz_s, pos, eval_fib))
        hn, kl = spherical_entropy_metrics(xyz_s, pos, ent_fib)
        hns.append(hn)
        kls.append(kl)

    return {
        "dc_cov": float(np.mean(dccs)),
        "erp_cov": float(np.mean(erpcs)),
        "erp_bias": float(np.mean(np.abs(np.array(erpcs) - np.array(dccs)))),
        "ws_psnr_pp": float(np.mean(wpsnr_pp)),
        "ws_ssim_pp": float(np.mean(wssim_pp)) if compute_ssim else 0.0,
        "persp_psnr_pp": float(np.mean(p_psnr)),
        "void_deg": float(np.mean(voids)),
        "h_norm": float(np.mean(hns)),
        "kl_div": float(np.mean(kls)),
        "depth_mae": float(np.nanmean(dep_mae)) if not np.all(np.isnan(dep_mae)) else 10.0,
        "mean_conf": float(np.mean(conf_s)) if len(conf_s) else 0.0,
    }


def run_exp1_sparsity_and_paths(scenes, precomp):
    """
    Exp 1: Core Sparsity Sweep (0.5%-50% + 100%) + Path-Type Breakdown (linear, turn90, turn135, offpath).
    Deterministic methods run 1 seed; stochastic methods run 3 seeds and average per scene.
    """
    print("\n[Exp 1] Sparsity Sweep & Path-Type Breakdown...")
    t_start = time.perf_counter()
    eval_fib = fibonacci_sphere(1024)
    ent_fib = fibonacci_sphere(256)

    methods = [
        "random", "conf_topk", "invdepth_rand", "voxel_3d",
        "fps_3d", "fps_sph", "erp_grid", "sopcs_fib", "sopcs_multi", "sopcs_hybrid"
    ]
    stochastic = {"random", "invdepth_rand", "fps_3d", "fps_sph"}
    budgets = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    path_types = ["linear", "turn90", "turn135", "offpath"]

    # Store per-scene results for exact paired statistical tests!
    records = []
    full_refs = {}

    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        paths = precomp[s.name]["paths"]
        gt_erp = precomp[s.name]["gt_erp"]
        N = len(pc["xyz"])
        full_refs[s.name] = {}

        # 100% reference on each path type
        for pt in path_types:
            full_refs[s.name][pt] = _eval_subset_on_path(
                pc["xyz"], pc["rgb"], pc["conf"],
                precomp[s.name]["eval_poses"][pt], gt_erp[pt],
                eval_fib, ent_fib, H=96, W=192, face_size=80, splat_radius_px=1,
            )

        for pt in path_types:
            # For linear/turn90/offpath evaluate budgets [0.01, 0.02, 0.05, 0.10, 0.20];
            # for turn135 (flagship hard benchmark!) evaluate ALL 7 budgets!
            pts_budgets = budgets if pt == "turn135" else [0.01, 0.02, 0.05, 0.10, 0.20]
            tpath = paths[pt]
            eposes = precomp[s.name]["eval_poses"][pt]
            gt_c = gt_erp[pt]
            mean_pos = np.mean([p[1] for p in tpath], axis=0)

            for frac in pts_budgets:
                B = max(16, int(round(frac * N)))
                for m in methods:
                    # Skip slow CELF/FPS at 50% (keep clean, run sopcs_multi up to 20%!)
                    if m == "sopcs_multi" and frac >= 0.50:
                        continue
                    n_seeds = 3 if (m in stochastic and frac <= 0.20) else 1
                    seed_metrics = []
                    seed_times = []
                    for sd in range(n_seeds):
                        t0 = time.perf_counter()
                        idx = SAMPLERS[m](
                            pc["xyz"], pc["conf"], B, mean_pos,
                            seed=sd + 100 * s_idx, poses=tpath
                        )
                        dt_ms = 1000.0 * (time.perf_counter() - t0)
                        met = _eval_subset_on_path(
                            pc["xyz"][idx], pc["rgb"][idx], pc["conf"][idx],
                            eposes, gt_c, eval_fib, ent_fib,
                            H=96, W=192, face_size=80, splat_radius_px=1,
                            compute_ssim=(pt == "turn135" or frac == 0.05),
                        )
                        seed_metrics.append(met)
                        seed_times.append(dt_ms)

                    avg_m = {k: float(np.mean([sm[k] for sm in seed_metrics])) for k in seed_metrics[0]}
                    avg_m["runtime_ms"] = float(np.mean(seed_times))
                    avg_m.update({"scene": s.name, "path": pt, "frac": frac, "B": B, "N": N, "method": m})
                    records.append(avg_m)
        print(f"  done scene {s_idx+1}/{len(scenes)}: {s.name} (N={N})", flush=True)

    # Paired statistical significance tests (SO-PCS-Geo = sopcs_hybrid vs baselines on turn135, B=2% & 5%)
    stat_tests = {}
    for frac in (0.01, 0.02, 0.05, 0.10):
        stat_tests[str(frac)] = {}
        ref_vals = {
            r["scene"]: r["dc_cov"]
            for r in records
            if r["path"] == "turn135" and r["frac"] == frac and r["method"] == "sopcs_hybrid"
        }
        ref_void = {
            r["scene"]: r["void_deg"]
            for r in records
            if r["path"] == "turn135" and r["frac"] == frac and r["method"] == "sopcs_hybrid"
        }
        for base in ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib"]:
            b_vals = {
                r["scene"]: r["dc_cov"]
                for r in records
                if r["path"] == "turn135" and r["frac"] == frac and r["method"] == base
            }
            b_void = {
                r["scene"]: r["void_deg"]
                for r in records
                if r["path"] == "turn135" and r["frac"] == frac and r["method"] == base
            }
            sc_list = sorted(ref_vals.keys())
            a = np.array([ref_vals[k] for k in sc_list])
            b = np.array([b_vals[k] for k in sc_list])
            av = np.array([ref_void[k] for k in sc_list])
            bv = np.array([b_void[k] for k in sc_list])
            try:
                w_stat, p_w = stats.wilcoxon(a, b)
            except Exception:
                w_stat, p_w = 0.0, 1.0
            try:
                wv_stat, pv_w = stats.wilcoxon(av, bv)
            except Exception:
                wv_stat, pv_w = 0.0, 1.0
            stat_tests[str(frac)][base] = {
                "dc_cov_diff": float(np.mean(a - b)),
                "dc_cov_rel_pct": float(100.0 * np.mean(a - b) / max(np.mean(b), 1e-8)),
                "wilcoxon_p_dc_cov": float(p_w),
                "void_diff_deg": float(np.mean(av - bv)),
                "wilcoxon_p_void": float(pv_w),
            }

    out = {
        "methods": methods,
        "budgets": budgets,
        "path_types": path_types,
        "full_refs": full_refs,
        "records": records,
        "stat_tests_turn135": stat_tests,
    }
    with open(os.path.join(OUT_DIR, "exp1_sparsity_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 1] Complete in {time.perf_counter()-t_start:.1f}s ({len(records)} records)")
    return out


def run_exp2_theory_verification(scenes, precomp):
    """
    Exp 2: Exact numerical verification of Proposition 1 (ERP polar bias) and
    Theorem 1 (Jensen coverage gap & coupon-collector budget reduction).
    """
    print("\n[Exp 2] Theory Verification (Prop 1 & Thm 1)...")
    t0 = time.perf_counter()

    # --- Prop 1a: Polar cap bias curve ---
    phi0_degs = list(np.linspace(0, 85, 18))
    prop1_caps = []
    for H, W in [(128, 256), (960, 1920)]:
        r = np.arange(H, dtype=np.float64)
        phi = 0.5 * math.pi - (r + 0.5) * math.pi / H
        for pdeg in phi0_degs:
            prad = math.radians(pdeg)
            mask = np.broadcast_to((np.abs(phi) >= prad)[:, None], (H, W))
            c_erp = erp_coverage(mask)
            c_dc = dc_coverage(mask)
            c_exact = 1.0 - math.sin(prad)
            prop1_caps.append({
                "H": H, "W": W, "phi0_deg": float(pdeg),
                "erp_cov": c_erp, "dc_cov": c_dc, "exact_s2": c_exact,
                "overweight_ratio": float(c_erp / max(c_exact, 1e-8)),
                "abs_bias": float(c_erp - c_exact),
            })

    # --- Prop 1b: Polar-only vs Equatorial-only vs Real scene patch/frame bias ---
    real_bias = []
    for s in scenes:
        pc = precomp[s.name]["pc"]
        R, pos = precomp[s.name]["eval_poses"]["turn135"][1]
        _, _, msk = splat_point_cloud_cubemap_to_erp(
            pc["xyz"], pc["rgb"], R, pos, H=128, W=256, face_size=96, splat_radius_px=1
        )
        # Also evaluate on 5% random
        idx = SAMPLERS["random"](pc["xyz"], pc["conf"], int(0.05 * len(pc["xyz"])), pos, seed=0)
        _, _, msk5 = splat_point_cloud_cubemap_to_erp(
            pc["xyz"][idx], pc["rgb"][idx], R, pos, H=128, W=256, face_size=96, splat_radius_px=1
        )
        real_bias.append({
            "scene": s.name,
            "full_erp": erp_coverage(msk), "full_dc": dc_coverage(msk),
            "full_diff": erp_coverage(msk) - dc_coverage(msk),
            "p5_erp": erp_coverage(msk5), "p5_dc": dc_coverage(msk5),
            "p5_diff": erp_coverage(msk5) - dc_coverage(msk5),
        })

    # --- Thm 1: Jensen Gap & Coupon-Collector Curve (exact analytical vs Monte Carlo!) ---
    K = 512  # equal-area cells on S^2
    budgets_k = [32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
    # Construct 4 density profiles rho over K cells (sum = 1):
    rng = np.random.default_rng(42)
    fib = fibonacci_sphere(K)
    # 1. Uniform: rho_j = 1/K
    rho_unif = np.full(K, 1.0 / K)
    # 2. Mild perspective skew (one broad hemisphere)
    z_ang = np.clip(fib[:, 2], -1.0, 1.0)
    rho_mild = np.exp(1.5 * z_ang)
    rho_mild /= rho_mild.sum()
    # 3. Real scene multi-view skew (average empirically from LongCorridor & Courtyard!)
    def emp_rho(scene_name):
        s = [sc for sc in scenes if sc.name == scene_name][0]
        pc = precomp[scene_name]["pc"]
        from scipy.spatial import cKDTree
        rel = pc["xyz"] - s.anchor_pos[None, :]
        u = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        _, cid = cKDTree(fib).query(u, workers=1)
        cnt = np.bincount(cid, minlength=K).astype(np.float64) + 1e-3  # smooth zero-support tail slightly
        return cnt / cnt.sum()

    rho_corr = emp_rho("LongCorridor")
    rho_court = emp_rho("Courtyard")

    profiles = {
        "uniform": rho_unif,
        "mild_skew": rho_mild,
        "corridor_real": rho_corr,
        "courtyard_real": rho_court,
    }
    thm1_curves = {}
    for pname, rho in profiles.items():
        rows = []
        # Effective support ratio (fraction of cells with substantial mass > 1e-4)
        eff_frac = float(np.mean(rho > 1e-4))
        for B in budgets_k:
            # Exact analytical expected uncovered fraction under i.i.d. random sampling:
            theo_rand = float(np.mean((1.0 - rho) ** B))
            theo_exp_jensen = float(np.exp(-B / K))  # exact uniform Jensen lower bound
            # Empirical Monte Carlo (40 trials)
            mc_u = []
            for _ in range(40):
                draws = rng.choice(K, size=B, replace=True, p=rho)
                cov = len(np.unique(draws)) / K
                mc_u.append(1.0 - cov)
            # Stratified equal-area coverage (covers min(B, K_occ) cells!)
            k_occ = int(np.sum(rho > 1e-4))
            strat_u = float(1.0 - min(B, k_occ) / K)
            rows.append({
                "B": B,
                "B_over_K": float(B / K),
                "theo_uncov_rand": theo_rand,
                "jensen_bound_unif": theo_exp_jensen,
                "mc_uncov_rand_mean": float(np.mean(mc_u)),
                "mc_uncov_rand_std": float(np.std(mc_u)),
                "stratified_uncov": strat_u,
            })
        thm1_curves[pname] = {"K": K, "eff_support": eff_frac, "rows": rows}

    # --- Prop 2: Analytical cone-concentration FIM eigenvalue scaling ---
    alpha_degs = [5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180]
    cone_fim = []
    n_pts_cone = 1000
    base_fib = fibonacci_sphere(4000)
    for adeg in alpha_degs:
        # Spherical cap of half-angle alpha around -Z
        c_lim = math.cos(math.radians(adeg))
        cap = base_fib[-base_fib[:, 2] >= c_lim]
        if len(cap) < 10:
            cap = base_fib[:10]
        idx = np.linspace(0, len(cap) - 1, min(n_pts_cone, len(cap))).astype(int)
        u = cap[idx]
        # Place at unit distance r=3.0 around origin
        pts = 3.0 * u
        fim = compute_bearing_fim(pts, np.ones(len(pts)) / len(pts), np.eye(3), np.zeros(3))
        cone_fim.append({
            "alpha_deg": adeg,
            "rot_eig_min": fim["rot_eig_min"],
            "rot_eig_cond": fim["rot_eig_cond"],
            "crlb_rot_deg": fim["crlb_rot_deg"],
            "logdet": fim["logdet"],
        })

    out = {
        "prop1_caps": prop1_caps,
        "prop1_real_scenes": real_bias,
        "thm1_curves": thm1_curves,
        "prop2_cone_fim": cone_fim,
    }
    with open(os.path.join(OUT_DIR, "exp2_theory_verification.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 2] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def run_exp3_noise_robustness(scenes, precomp):
    """
    Exp 3: Robustness to heteroscedastic MVS depth noise + outliers.
    Directly tests Surround Supp A's hard 10% confidence drop vs our soft reliability gating!
    """
    print("\n[Exp 3] Depth Noise, Outliers & Confidence-Gating Robustness...")
    t0 = time.perf_counter()
    regimes = [
        ("clean", 0.0, 0.0),
        ("mild", 0.08, 0.05),
        ("moderate", 0.15, 0.10),
        ("heavy", 0.25, 0.18),
    ]
    eval_fib = fibonacci_sphere(1024)
    ent_fib = fibonacci_sphere(256)
    frac = 0.05
    records = []

    for rname, noise, out_f in regimes:
        for s_idx, s in enumerate(scenes):
            pc_n = build_sparse_view_point_cloud(
                s, s.input_views, img_size=80, hfov_deg=90.0,
                noise_level=noise, outlier_frac=out_f, seed=700 + s_idx
            )
            # Measure true per-point depth error against clean GT cloud (identical rays!)
            pc_clean = precomp[s.name]["pc"]
            pt_err = np.linalg.norm(pc_n["xyz"] - pc_clean["xyz"], axis=1)
            is_bad = pt_err > (0.50 if s.is_outdoor else 0.25)

            tpath = precomp[s.name]["paths"]["turn135"]
            eposes = precomp[s.name]["eval_poses"]["turn135"]
            gt_c = precomp[s.name]["gt_erp"]["turn135"]
            mean_pos = np.mean([p[1] for p in tpath], axis=0)
            N = len(pc_n["xyz"])
            B = max(16, int(round(frac * N)))

            # Variants: random, random_drop10, fps_sph, fps_sph_drop10, sopcs_fib, sopcs_geo_a0, sopcs_geo_a25, sopcs_geo_a55, sopcs_geo_a80
            q10 = np.quantile(pc_n["conf"], 0.10)
            keep90 = np.where(pc_n["conf"] >= q10)[0]

            variants = [
                ("random", lambda: SAMPLERS["random"](pc_n["xyz"], pc_n["conf"], B, mean_pos, seed=s_idx)),
                ("random_drop10", lambda: keep90[SAMPLERS["random"](pc_n["xyz"][keep90], pc_n["conf"][keep90], B, mean_pos, seed=s_idx)]),
                ("fps_sph", lambda: SAMPLERS["fps_sph"](pc_n["xyz"], pc_n["conf"], B, mean_pos, seed=s_idx)),
                ("fps_sph_drop10", lambda: keep90[SAMPLERS["fps_sph"](pc_n["xyz"][keep90], pc_n["conf"][keep90], B, mean_pos, seed=s_idx)]),
                ("sopcs_fib", lambda: sample_sopcs_fib(pc_n["xyz"], pc_n["conf"], B, mean_pos, use_conf=True)),
                ("sopcs_geo_a00", lambda: sample_sopcs_hybrid(pc_n["xyz"], pc_n["conf"], B, mean_pos, poses=tpath, use_conf=False)),
                ("sopcs_geo_a25", lambda: sample_sopcs_hybrid(pc_n["xyz"], pc_n["conf"], B, mean_pos, poses=tpath, use_conf=True, conf_alpha=0.25)),
                ("sopcs_geo_a55", lambda: sample_sopcs_hybrid(pc_n["xyz"], pc_n["conf"], B, mean_pos, poses=tpath, use_conf=True, conf_alpha=0.55)),
                ("sopcs_geo_a80", lambda: sample_sopcs_hybrid(pc_n["xyz"], pc_n["conf"], B, mean_pos, poses=tpath, use_conf=True, conf_alpha=0.80)),
            ]

            for vname, fn in variants:
                idx = fn()
                met = _eval_subset_on_path(
                    pc_n["xyz"][idx], pc_n["rgb"][idx], pc_n["conf"][idx],
                    eposes, gt_c, eval_fib, ent_fib, H=96, W=192, face_size=80,
                    splat_radius_px=1, compute_ssim=False,
                )
                met.update({
                    "regime": rname, "noise": noise, "outlier_frac": out_f,
                    "scene": s.name, "method": vname,
                    "bad_pt_frac": float(np.mean(is_bad[idx])),
                    "pt_err_mean": float(np.mean(pt_err[idx])),
                    "pt_err_median": float(np.median(pt_err[idx])),
                })
                records.append(met)

    out = {"regimes": [r[0] for r in regimes], "records": records}
    with open(os.path.join(OUT_DIR, "exp3_noise_robustness.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 3] Complete in {time.perf_counter()-t0:.1f}s ({len(records)} records)")
    return out


def run_exp4_pose_observability(scenes, precomp):
    """
    Exp 4: Bearing FIM, CRLB, eigenvalue spectrum, AND actual 6-DoF spherical Gauss-Newton
    pose recovery error (RotErr deg & ATE % path length) under 2D bearing noise!
    """
    print("\n[Exp 4] Bearing FIM & 6-DoF Pose Recovery Error...")
    t0 = time.perf_counter()
    budgets = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    methods = ["random", "conf_topk", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_hybrid"]
    sigma_rad = 0.008  # ~0.46 deg realistic feature/bearing localization noise
    rng = np.random.default_rng(1234)
    records = []

    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        tpath = precomp[s.name]["paths"]["turn135"]
        eposes = precomp[s.name]["eval_poses"]["turn135"]
        mean_pos = np.mean([p[1] for p in tpath], axis=0)
        # Path length for ATE % normalization (Surround Table 3 metric!)
        path_len = sum(float(np.linalg.norm(tpath[i+1][1] - tpath[i][1])) for i in range(len(tpath)-1))
        path_len = max(path_len, 1.0)
        N = len(pc["xyz"])

        for frac in budgets:
            B = max(12, int(round(frac * N)))
            for m in methods:
                idx = SAMPLERS[m](pc["xyz"], pc["conf"], B, mean_pos, seed=s_idx, poses=tpath)
                pts = pc["xyz"][idx]
                # Use up to 400 sampled points uniformly from subset for fast fair GN pose check
                gn_sub = pts if len(pts) <= 400 else pts[np.linspace(0, len(pts)-1, 400).astype(int)]

                logdets, crlb_r, crlb_t, eig_mins, eig_conds = [], [], [], [], []
                rot_errs, ate_pcts = [], []
                for R, pos in eposes:
                    fim = compute_bearing_fim(gn_sub, np.ones(len(gn_sub)), R, pos, sigma_rad=sigma_rad)
                    logdets.append(fim["logdet"])
                    crlb_r.append(fim["crlb_rot_deg"])
                    crlb_t.append(fim["crlb_trans"])
                    eig_mins.append(fim["rot_eig_min"])
                    eig_conds.append(fim["rot_eig_cond"])

                    # 3 Monte Carlo noise trials per pose
                    re_t, te_t = [], []
                    Xc = (gn_sub - pos[None, :]) @ R
                    r = np.maximum(np.linalg.norm(Xc, axis=1), 1e-4)
                    u_gt = Xc / r[:, None]
                    for _ in range(3):
                        u_obs = u_gt + rng.normal(0.0, sigma_rad, size=u_gt.shape)
                        u_obs /= np.maximum(np.linalg.norm(u_obs, axis=1, keepdims=True), 1e-8)
                        d_rot = rng.normal(0.0, 0.06, size=3)   # ~6 deg initial perturbation
                        d_tr = rng.normal(0.0, 0.15, size=3)    # ~26 cm initial perturbation
                        R_init = R @ so3_exp(d_rot)
                        t_init = pos + d_tr
                        R_est, t_est = solve_spherical_pose_gn(gn_sub, u_obs, R_init, t_init, max_iters=10)
                        re_t.append(rotation_error_deg(R_est, R))
                        te_t.append(100.0 * float(np.linalg.norm(t_est - pos)) / path_len)
                    rot_errs.append(float(np.mean(re_t)))
                    ate_pcts.append(float(np.mean(te_t)))

                records.append({
                    "scene": s.name, "frac": frac, "B": B, "method": m,
                    "logdet": float(np.mean(logdets)),
                    "crlb_rot_deg": float(np.mean(crlb_r)),
                    "crlb_trans": float(np.mean(crlb_t)),
                    "rot_eig_min": float(np.mean(eig_mins)),
                    "rot_eig_cond": float(np.mean(eig_conds)),
                    "rot_err_deg": float(np.mean(rot_errs)),
                    "ate_pct": float(np.mean(ate_pcts)),
                })

    out = {"budgets": budgets, "methods": methods, "sigma_rad": sigma_rad, "records": records}
    with open(os.path.join(OUT_DIR, "exp4_pose_observability.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 4] Complete in {time.perf_counter()-t0:.1f}s ({len(records)} records)")
    return out


def run_exp5_active_nbv(scenes, precomp):
    """
    Exp 5: Active Next-Best-View (SO-NBV) selection from 24 candidate views per scene.
    Evaluated along held-out off-path & turning evaluation trajectories!
    """
    print("\n[Exp 5] Active Next-Best-View (SO-NBV) Selection...")
    t0 = time.perf_counter()
    nbv_methods = ["nbv_random", "nbv_uniform_yaw", "nbv_max_dist", "nbv_erp_cov", "nbv_so"]
    Ms = [2, 3, 4, 6]
    eval_fib = fibonacci_sphere(1024)
    ent_fib = fibonacci_sphere(256)
    records = []

    for s_idx, s in enumerate(scenes):
        # Pre-render all 24 candidate perspective views once!
        view_clouds = []
        for v_i, vw in enumerate(s.candidate_views):
            vc = build_sparse_view_point_cloud(s, [vw], img_size=64, hfov_deg=90.0)
            view_clouds.append(vc)

        # Evaluate on combined held-out off-path + turn135 poses
        eposes = precomp[s.name]["eval_poses"]["offpath"] + precomp[s.name]["eval_poses"]["turn135"]
        gt_c = precomp[s.name]["gt_erp"]["offpath"] + precomp[s.name]["gt_erp"]["turn135"]

        for M in Ms:
            for nm in nbv_methods:
                n_sd = 3 if nm in ("nbv_random", "nbv_uniform_yaw", "nbv_max_dist") else 1
                sd_mets = []
                for sd in range(n_sd):
                    chosen = select_nbv_views(
                        nm, s.candidate_views, view_clouds, eposes, M=M,
                        seed=sd + 50 * s_idx, anchor=s.anchor_pos
                    )
                    xyz = np.concatenate([view_clouds[i]["xyz"] for i in chosen], axis=0)
                    rgb = np.concatenate([view_clouds[i]["rgb"] for i in chosen], axis=0)
                    conf = np.concatenate([view_clouds[i]["conf"] for i in chosen], axis=0)
                    met = _eval_subset_on_path(
                        xyz, rgb, conf, eposes, gt_c, eval_fib, ent_fib,
                        H=96, W=192, face_size=80, splat_radius_px=1, compute_ssim=False
                    )
                    # Also FIM logdet on mid pose
                    mid_R, mid_t = eposes[len(eposes) // 2]
                    sub = xyz[::max(1, len(xyz)//400)]
                    met["fim_logdet"] = compute_bearing_fim(sub, np.ones(len(sub)), mid_R, mid_t)["logdet"]
                    sd_mets.append(met)
                avg_m = {k: float(np.mean([sm[k] for sm in sd_mets])) for k in sd_mets[0]}
                avg_m.update({"scene": s.name, "M": M, "method": nm})
                records.append(avg_m)
        print(f"  done NBV scene {s_idx+1}/{len(scenes)}: {s.name}", flush=True)

    out = {"methods": nbv_methods, "Ms": Ms, "records": records}
    with open(os.path.join(OUT_DIR, "exp5_active_nbv.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 5] Complete in {time.perf_counter()-t0:.1f}s ({len(records)} records)")
    return out


def run_exp6_ablations_and_scalability(scenes, precomp):
    """
    Exp 6:
      6a: Zone / mode ablation (erp_grid, iso_eqarea, fibonacci, hier_eqarea, multi-sat, multi-max, geo-min, geo-mean)
      6b: Trajectory pose count ablation (T=1, 2, 3, 5, 9)
      6c: Splat radius ablation (r=0, 1, 2, 3)
      6d: Per-latitude coverage profile (18 bins from -90 to +90 deg)
      6e: Runtime scaling (N=10k to N=400k) + streaming bandwidth Pareto
    """
    print("\n[Exp 6] Ablations, Latitude Profile & Scalability...")
    t0 = time.perf_counter()
    eval_fib = fibonacci_sphere(1024)
    ent_fib = fibonacci_sphere(256)

    # 6a: Zone & formulation ablation at B=5% across all 8 scenes
    ablation_6a = []
    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        tpath = precomp[s.name]["paths"]["turn135"]
        eposes = precomp[s.name]["eval_poses"]["turn135"]
        gt_c = precomp[s.name]["gt_erp"]["turn135"]
        mean_pos = np.mean([p[1] for p in tpath], axis=0)
        B = max(16, int(round(0.05 * len(pc["xyz"]))))
        cfgs = [
            ("ERP-Grid", lambda: SAMPLERS["erp_grid"](pc["xyz"], pc["conf"], B, mean_pos)),
            ("Iso-EqArea", lambda: sample_sopcs_fib(pc["xyz"], pc["conf"], B, mean_pos, use_zone_mode="iso_eqarea")),
            ("Fibonacci-K", lambda: sample_sopcs_fib(pc["xyz"], pc["conf"], B, mean_pos, use_zone_mode="fibonacci")),
            ("Hier-EqArea (SO-PCS-Fib)", lambda: sample_sopcs_fib(pc["xyz"], pc["conf"], B, mean_pos, use_zone_mode="hier_eqarea")),
            ("CELF-Sat (SO-PCS-Multi)", lambda: sample_sopcs_multi(pc["xyz"], pc["conf"], B, mean_pos, poses=tpath, mode="sat")),
            ("CELF-Max (SO-PCS-Multi)", lambda: sample_sopcs_multi(pc["xyz"], pc["conf"], B, mean_pos, poses=tpath, mode="max")),
            ("Geo-Min (SO-PCS-Geo)", lambda: sample_sopcs_hybrid(pc["xyz"], pc["conf"], B, mean_pos, poses=tpath, mode="min")),
            ("Geo-Mean (SO-PCS-Geo)", lambda: sample_sopcs_hybrid(pc["xyz"], pc["conf"], B, mean_pos, poses=tpath, mode="mean")),
        ]
        for cname, fn in cfgs:
            tt = time.perf_counter()
            idx = fn()
            dt = 1000.0 * (time.perf_counter() - tt)
            met = _eval_subset_on_path(
                pc["xyz"][idx], pc["rgb"][idx], pc["conf"][idx],
                eposes, gt_c, eval_fib, ent_fib, H=96, W=192, face_size=80, splat_radius_px=1, compute_ssim=False
            )
            met.update({"scene": s.name, "variant": cname, "runtime_ms": dt})
            ablation_6a.append(met)

    # 6b: Trajectory pose count T in {1, 2, 3, 5, 9} on SO-PCS-Geo
    ablation_6b = []
    for T_cnt in [1, 2, 3, 5, 9]:
        vals = []
        vds = []
        for s in scenes:
            pc = precomp[s.name]["pc"]
            tpath = precomp[s.name]["paths"]["turn135"]
            eposes = precomp[s.name]["eval_poses"]["turn135"]
            gt_c = precomp[s.name]["gt_erp"]["turn135"]
            mean_pos = np.mean([p[1] for p in tpath], axis=0)
            B = max(16, int(round(0.05 * len(pc["xyz"]))))
            idx = sample_sopcs_hybrid(pc["xyz"], pc["conf"], B, mean_pos, poses=tpath, max_poses=T_cnt)
            met = _eval_subset_on_path(
                pc["xyz"][idx], pc["rgb"][idx], pc["conf"][idx],
                eposes, gt_c, eval_fib, ent_fib, H=96, W=192, face_size=80, splat_radius_px=1, compute_ssim=False
            )
            vals.append(met["dc_cov"])
            vds.append(met["void_deg"])
        ablation_6b.append({"T": T_cnt, "dc_cov_mean": float(np.mean(vals)), "dc_cov_std": float(np.std(vals)),
                            "void_mean": float(np.mean(vds))})

    # 6c: Splat radius ablation r in {0, 1, 2, 3}
    ablation_6c = []
    for rpx in [0, 1, 2, 3]:
        for m in ["random", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_hybrid"]:
            vals = []
            for s_idx, s in enumerate(scenes):
                pc = precomp[s.name]["pc"]
                tpath = precomp[s.name]["paths"]["turn135"]
                eposes = precomp[s.name]["eval_poses"]["turn135"]
                gt_c = precomp[s.name]["gt_erp"]["turn135"]
                mean_pos = np.mean([p[1] for p in tpath], axis=0)
                B = max(16, int(round(0.05 * len(pc["xyz"]))))
                idx = SAMPLERS[m](pc["xyz"], pc["conf"], B, mean_pos, seed=s_idx, poses=tpath)
                met = _eval_subset_on_path(
                    pc["xyz"][idx], pc["rgb"][idx], pc["conf"][idx],
                    eposes, gt_c, eval_fib, ent_fib, H=96, W=192, face_size=80, splat_radius_px=rpx, compute_ssim=False
                )
                vals.append(met["dc_cov"])
            ablation_6c.append({"splat_radius_px": rpx, "method": m, "dc_cov_mean": float(np.mean(vals))})

    # 6d: Per-latitude coverage profile (18 bands of 10 deg from +90 to -90)
    lat_bins = 18
    lat_edges_deg = np.linspace(90, -90, lat_bins + 1)
    lat_centers_deg = 0.5 * (lat_edges_deg[:-1] + lat_edges_deg[1:])
    lat_profile = {m: np.zeros(lat_bins, dtype=np.float64) for m in ["random", "voxel_3d", "fps_3d", "erp_grid", "sopcs_fib", "sopcs_hybrid"]}
    H_lat, W_lat = 108, 216
    band_h = H_lat // lat_bins
    for s_idx, s in enumerate(scenes):
        pc = precomp[s.name]["pc"]
        tpath = precomp[s.name]["paths"]["turn135"]
        R, pos = precomp[s.name]["eval_poses"]["turn135"][1]
        mean_pos = np.mean([p[1] for p in tpath], axis=0)
        B = max(16, int(round(0.05 * len(pc["xyz"]))))
        for m in lat_profile:
            idx = SAMPLERS[m](pc["xyz"], pc["conf"], B, mean_pos, seed=s_idx, poses=tpath)
            _, _, msk = splat_point_cloud_cubemap_to_erp(
                pc["xyz"][idx], pc["rgb"][idx], R, pos, H=H_lat, W=W_lat, face_size=96, splat_radius_px=1
            )
            for b in range(lat_bins):
                lat_profile[m][b] += float(np.mean(msk[b*band_h:(b+1)*band_h, :])) / len(scenes)
    lat_profile_json = {
        "lat_centers_deg": [float(x) for x in lat_centers_deg],
        "methods": {k: [float(x) for x in v] for k, v in lat_profile.items()},
    }

    # 6e: Runtime scaling across N = 10k .. 400k (fixed B = 1500)
    rng = np.random.default_rng(999)
    base_pc = precomp["LivingRoom"]["pc"]
    base_xyz, base_conf = base_pc["xyz"], base_pc["conf"]
    base_poses = precomp["LivingRoom"]["paths"]["turn135"]
    mean_pos = np.mean([p[1] for p in base_poses], axis=0)
    scaling = []
    for N_tgt in [10000, 25000, 50000, 100000, 200000, 400000]:
        reps = int(math.ceil(N_tgt / len(base_xyz)))
        xyz_big = np.tile(base_xyz, (reps, 1))[:N_tgt] + rng.normal(0.0, 0.01, (N_tgt, 3))
        conf_big = np.tile(base_conf, reps)[:N_tgt]
        B_fix = 1500
        for m in ["random", "voxel_3d", "erp_grid", "fps_3d", "fps_sph", "sopcs_fib", "sopcs_hybrid"]:
            # 2 repeats for stable timing
            ts = []
            for rep in range(2):
                tt = time.perf_counter()
                SAMPLERS[m](xyz_big, conf_big, B_fix, mean_pos, seed=rep, poses=base_poses)
                ts.append(1000.0 * (time.perf_counter() - tt))
            scaling.append({"N": N_tgt, "B": B_fix, "method": m, "runtime_ms": float(np.median(ts))})

    # Bandwidth calculation: fp16 XYZ (6 bytes) + uint8 RGB (3 bytes) + uint8 conf (1 byte) = 10 bytes/point
    bw_rows = []
    avg_N = float(np.mean([len(precomp[s.name]["pc"]["xyz"]) for s in scenes]))
    for frac in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0]:
        B_avg = frac * avg_N
        bw_rows.append({"frac": frac, "points": B_avg, "kb_raw_10B": B_avg * 10.0 / 1024.0})

    out = {
        "ablation_6a_zones": ablation_6a,
        "ablation_6b_poses": ablation_6b,
        "ablation_6c_splat_radius": ablation_6c,
        "ablation_6d_latitude": lat_profile_json,
        "ablation_6e_scaling": scaling,
        "bandwidth_10B_per_pt": bw_rows,
    }
    with open(os.path.join(OUT_DIR, "exp6_ablations_scalability.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [Exp 6] Complete in {time.perf_counter()-t0:.1f}s")
    return out


def save_qualitative_renders(scenes, precomp):
    """Save crisp higher-resolution ERP + perspective renders for publication figures."""
    print("\n[Qual] Rendering high-resolution visual comparison bundle...")
    t0 = time.perf_counter()
    H, W = 192, 384
    face_sz = 144
    qual_scenes = [("MultiRoom", "turn135", 0.05), ("LongCorridor", "turn135", 0.02), ("Courtyard", "offpath", 0.05)]
    bundle = {}

    for sname, ptype, frac in qual_scenes:
        s = [sc for sc in scenes if sc.name == sname][0]
        # Build denser point cloud for crisp figure aesthetics
        pc = build_sparse_view_point_cloud(s, s.input_views, img_size=128, hfov_deg=90.0)
        paths = build_test_paths(s, n_frames=9)
        tpath = paths[ptype]
        R, pos = tpath[4]  # mid-turn / peak off-path frame!
        mean_pos = np.mean([p[1] for p in tpath], axis=0)
        gt_rgb, gt_dep, _, _ = render_erp(s, R, pos, H=H, W=W)
        bundle[f"{sname}_gt"] = gt_rgb
        bundle[f"{sname}_gt_crop"] = crop_perspective_from_erp(gt_rgb, R, R, out_h=144, out_w=144, hfov_deg=90.0)

        # Full 100%
        frgb, _, fmsk = splat_point_cloud_cubemap_to_erp(
            pc["xyz"], pc["rgb"], R, pos, H=H, W=W, face_size=face_sz, splat_radius_px=1
        )
        bundle[f"{sname}_full_rgb"] = frgb
        bundle[f"{sname}_full_msk"] = fmsk
        bundle[f"{sname}_full_dcc"] = np.array([dc_coverage(fmsk)])
        bundle[f"{sname}_full_crop"] = crop_perspective_from_erp(frgb, R, R, out_h=144, out_w=144, hfov_deg=90.0)

        B = int(round(frac * len(pc["xyz"])))
        for m in ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_hybrid"]:
            idx = SAMPLERS[m](pc["xyz"], pc["conf"], B, mean_pos, seed=0, poses=tpath)
            rgb_m, _, msk_m = splat_point_cloud_cubemap_to_erp(
                pc["xyz"][idx], pc["rgb"][idx], R, pos, H=H, W=W, face_size=face_sz, splat_radius_px=1
            )
            pp_m = pull_push_fill_erp(rgb_m, msk_m, levels=6)
            bundle[f"{sname}_{m}_rgb"] = rgb_m
            bundle[f"{sname}_{m}_pp"] = pp_m
            bundle[f"{sname}_{m}_msk"] = msk_m
            bundle[f"{sname}_{m}_dcc"] = np.array([dc_coverage(msk_m)])
            bundle[f"{sname}_{m}_erp"] = np.array([erp_coverage(msk_m)])
            bundle[f"{sname}_{m}_crop"] = crop_perspective_from_erp(rgb_m, R, R, out_h=144, out_w=144, hfov_deg=90.0)

        bundle[f"{sname}_meta_B"] = np.array([B, len(pc["xyz"])])

    np.savez_compressed(os.path.join(OUT_DIR, "qualitative_renders.npz"), **bundle)
    print(f"  [Qual] Complete in {time.perf_counter()-t0:.1f}s")


def main():
    t_all = time.perf_counter()
    scenes = get_all_scenes()
    print(f"Precomputing sparse-view point clouds & GT ERP frames for {len(scenes)} scenes...")
    precomp = {}
    for s in scenes:
        pc = build_sparse_view_point_cloud(s, s.input_views, img_size=80, hfov_deg=90.0)
        paths = build_test_paths(s, n_frames=7)
        eval_poses = {}
        gt_erp = {}
        for pt in ["linear", "turn90", "turn135", "offpath"]:
            # Evaluate 3 representative interior poses per trajectory (u=0.25, 0.5, 0.75)
            ep = [paths[pt][1], paths[pt][3], paths[pt][5]]
            eval_poses[pt] = ep
            gt_erp[pt] = []
            for R, pos in ep:
                rgb, dep, _, _ = render_erp(s, R, pos, H=96, W=192)
                gt_erp[pt].append((rgb, dep))
        precomp[s.name] = {"pc": pc, "paths": paths, "eval_poses": eval_poses, "gt_erp": gt_erp}

    print("Precompute done! Starting experiments...")
    run_exp1_sparsity_and_paths(scenes, precomp)
    run_exp2_theory_verification(scenes, precomp)
    run_exp3_noise_robustness(scenes, precomp)
    run_exp4_pose_observability(scenes, precomp)
    run_exp5_active_nbv(scenes, precomp)
    run_exp6_ablations_and_scalability(scenes, precomp)
    save_qualitative_renders(scenes, precomp)
    print(f"\nALL EXPERIMENTS FINISHED in {(time.perf_counter()-t_all)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
