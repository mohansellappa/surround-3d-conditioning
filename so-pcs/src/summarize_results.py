"""Print exact LaTeX-ready summary tables and verified numbers from all experiment JSON files."""
import json, os, numpy as np

import os
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)

print("=" * 72)
print("EXP 1: TURN-135 SPARSITY SWEEP (8-SCENE MEAN +/- STD)")
print("=" * 72)
d1 = load("exp1_sparsity_sweep.json")
recs = [r for r in d1["records"] if r["path"] == "turn135"]
for frac in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]:
    print(f"\n--- Budget {frac*100:.1f}% ---")
    for m in d1["methods"]:
        mr = [r for r in recs if r["frac"] == frac and r["method"] == m]
        if not mr: continue
        dc = np.array([r["dc_cov"] for r in mr])
        er = np.array([r["erp_cov"] for r in mr])
        wp = np.array([r["ws_psnr_pp"] for r in mr])
        ws = np.array([r["ws_ssim_pp"] for r in mr])
        pp = np.array([r["persp_psnr_pp"] for r in mr])
        vd = np.array([r["void_deg"] for r in mr])
        hn = np.array([r["h_norm"] for r in mr])
        rt = np.array([r["runtime_ms"] for r in mr])
        print(f"  {m:13s} | DC={dc.mean():.4f}±{dc.std():.4f} ERP={er.mean():.4f} PP-WS={wp.mean():.2f} SSIM={ws.mean():.3f} Crop={pp.mean():.2f} Void={vd.mean():5.1f} H={hn.mean():.3f} t={rt.mean():6.1f}ms")

full_dc = np.mean([d1["full_refs"][s]["turn135"]["dc_cov"] for s in d1["full_refs"]])
full_wp = np.mean([d1["full_refs"][s]["turn135"]["ws_psnr_pp"] for s in d1["full_refs"]])
full_ws = np.mean([d1["full_refs"][s]["turn135"]["ws_ssim_pp"] for s in d1["full_refs"]])
full_pp = np.mean([d1["full_refs"][s]["turn135"]["persp_psnr_pp"] for s in d1["full_refs"]])
full_vd = np.mean([d1["full_refs"][s]["turn135"]["void_deg"] for s in d1["full_refs"]])
print(f"\nFULL 100% REF (turn135): DC={full_dc:.4f} PP-WS={full_wp:.2f} SSIM={full_ws:.3f} Crop={full_pp:.2f} Void={full_vd:.1f}")

print("\n--- Statistical Tests (SO-PCS-Geo vs Baselines, turn135) ---")
for frac, d in d1["stat_tests_turn135"].items():
    print(f"  B={float(frac)*100:.0f}%:")
    for b, st in d.items():
        print(f"    vs {b:12s}: dDC={st['dc_cov_diff']:+.4f} ({st['dc_cov_rel_pct']:+.1f}%), p={st['wilcoxon_p_dc_cov']:.4f} | dVoid={st['void_diff_deg']:+.2f}deg, p={st['wilcoxon_p_void']:.4f}")

print("\n--- Path-Type Breakdown at B=5% ---")
for pt in d1["path_types"]:
    print(f"  Path: {pt}")
    for m in ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_multi", "sopcs_hybrid"]:
        mr = [r for r in d1["records"] if r["path"] == pt and r["frac"] == 0.05 and r["method"] == m]
        if not mr: continue
        dc = np.mean([r["dc_cov"] for r in mr])
        vd = np.mean([r["void_deg"] for r in mr])
        wp = np.mean([r["ws_psnr_pp"] for r in mr])
        print(f"    {m:13s}: DC={dc:.4f} Void={vd:5.1f} PP-WS={wp:.2f}")

print("\n" + "=" * 72)
print("EXP 2: THEORY VERIFICATION")
print("=" * 72)
d2 = load("exp2_theory_verification.json")
for r in d2["prop1_caps"]:
    if r["H"] == 960 and r["phi0_deg"] in (0.0, 30.0, 45.0, 60.0, 75.0, 85.0):
        print(f"  Prop1 phi0={r['phi0_deg']:4.0f}: ERP={r['erp_cov']:.4f} DC={r['dc_cov']:.4f} Exact={r['exact_s2']:.4f} Ratio={r['overweight_ratio']:.2f}x")
for r in d2["prop1_real_scenes"]:
    print(f"  Scene {r['scene']:12s}: full ERP={r['full_erp']:.4f} DC={r['full_dc']:.4f} diff={r['full_diff']:+.4f} | 5% ERP={r['p5_erp']:.4f} DC={r['p5_dc']:.4f} diff={r['p5_diff']:+.4f}")
for pname in ["uniform", "mild_skew", "corridor_real", "courtyard_real"]:
    row = [x for x in d2["thm1_curves"][pname]["rows"] if x["B_over_K"] == 2.0][0]
    print(f"  Thm1 {pname:14s} (B/K=2.0): theo={row['theo_uncov_rand']:.4f} mc={row['mc_uncov_rand_mean']:.4f} jensen={row['jensen_bound_unif']:.4f} strat={row['stratified_uncov']:.4f}")

print("\n" + "=" * 72)
print("EXP 3: NOISE ROBUSTNESS (B=5%, turn135)")
print("=" * 72)
d3 = load("exp3_noise_robustness.json")
for rg in d3["regimes"]:
    print(f"  Regime: {rg}")
    for m in ["random", "random_drop10", "fps_sph", "fps_sph_drop10", "sopcs_fib", "sopcs_geo_a00", "sopcs_geo_a25", "sopcs_geo_a55", "sopcs_geo_a80"]:
        mr = [r for r in d3["records"] if r["regime"] == rg and r["method"] == m]
        print(f"    {m:15s}: DC={np.mean([x['dc_cov'] for x in mr]):.4f} Err={np.mean([x['pt_err_mean'] for x in mr]):.3f}m Bad%={100*np.mean([x['bad_pt_frac'] for x in mr]):4.1f}% dMAE={np.mean([x['depth_mae'] for x in mr]):.3f} PP={np.mean([x['ws_psnr_pp'] for x in mr]):.2f}")

print("\n" + "=" * 72)
print("EXP 4: 6-DOF POSE RECOVERY & CRLB")
print("=" * 72)
d4 = load("exp4_pose_observability.json")
for b in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    print(f"  Budget {b*100:.1f}%:")
    for m in d4["methods"]:
        mr = [r for r in d4["records"] if r["frac"] == b and r["method"] == m]
        print(f"    {m:13s}: RotErr={np.mean([x['rot_err_deg'] for x in mr]):5.2f}deg ATE={np.mean([x['ate_pct'] for x in mr]):5.2f}% CRLB_R={np.mean([x['crlb_rot_deg'] for x in mr]):5.2f}deg Cond={np.mean([x['rot_eig_cond'] for x in mr]):6.2f} logdet={np.mean([x['logdet'] for x in mr]):6.2f}")

print("\n" + "=" * 72)
print("EXP 5: ACTIVE NBV (SO-NBV)")
print("=" * 72)
d5 = load("exp5_active_nbv.json")
for M in d5["Ms"]:
    print(f"  M={M} views:")
    for m in d5["methods"]:
        mr = [r for r in d5["records"] if r["M"] == M and r["method"] == m]
        print(f"    {m:16s}: DC={np.mean([x['dc_cov'] for x in mr]):.4f} ERP={np.mean([x['erp_cov'] for x in mr]):.4f} Void={np.mean([x['void_deg'] for x in mr]):5.1f} PP={np.mean([x['ws_psnr_pp'] for x in mr]):.2f} logdet={np.mean([x['fim_logdet'] for x in mr]):6.2f}")

print("\n" + "=" * 72)
print("EXP 6: ABLATIONS & SCALABILITY")
print("=" * 72)
d6 = load("exp6_ablations_scalability.json")
vars_order = ["ERP-Grid", "Iso-EqArea", "Fibonacci-K", "Hier-EqArea (SO-PCS-Fib)",
              "CELF-Sat (SO-PCS-Multi)", "CELF-Max (SO-PCS-Multi)", "Geo-Min (SO-PCS-Geo)", "Geo-Mean (SO-PCS-Geo)"]
for v in vars_order:
    mr = [r for r in d6["ablation_6a_zones"] if r["variant"] == v]
    print(f"  6a {v:25s}: DC={np.mean([x['dc_cov'] for x in mr]):.4f} Void={np.mean([x['void_deg'] for x in mr]):5.1f} H={np.mean([x['h_norm'] for x in mr]):.3f} t={np.mean([x['runtime_ms'] for x in mr]):6.1f}ms")
for r in d6["ablation_6b_poses"]:
    print(f"  6b T={r['T']}: DC={r['dc_cov_mean']:.4f}±{r['dc_cov_std']:.4f} Void={r['void_mean']:.1f}")
for r in d6["ablation_6c_splat_radius"]:
    if r["method"] in ("random", "fps_3d", "fps_sph", "sopcs_fib", "sopcs_hybrid"):
        print(f"  6c r={r['splat_radius_px']} {r['method']:13s}: DC={r['dc_cov_mean']:.4f}")
for N in [10000, 100000, 400000]:
    print(f"  6e N={N}:")
    for r in d6["ablation_6e_scaling"]:
        if r["N"] == N:
            print(f"    {r['method']:13s}: {r['runtime_ms']:7.2f} ms")
