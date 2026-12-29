"""Print exact LaTeX-ready summary tables and verified numbers for Avenue B (PA-3DM)."""
import json, os, numpy as np

import os
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)

print("=" * 74)
print("EXP 1: THEORY VERIFICATION (K=60 loops, 2000 trials)")
print("=" * 74)
d1 = load("exp1_theory.json")
for m in ["overwrite", "ema", "kalman", "pa3dm", "anchor_h0"]:
    c = d1["curves"][m]
    print(f"  {m:10s} | bias(60): mc={c['bias_mc'][-1]:.4f} th={c['bias_th'][-1]:.4f} | var(60): mc={c['var_mc'][-1]:.4f} th={c['var_th'][-1]:.4f}")
print(f"  Bounds: PA-3DM bias<={d1['pa3dm_bias_bound']:.4f}, var<={d1['pa3dm_var_bound']:.4f} | Kalman var->{d1['kalman_var_bound']:.4f}")

print("\n" + "=" * 74)
print("EXP 2: 8-SCENE MULTI-LOOP STREAMING (3 loops x 12 frames = 36 steps)")
print("=" * 74)
d2 = load("exp2_multiloop.json")
for m in d2["methods"]:
    mr = [r for r in d2["records"] if r["method"] == m]
    print(f"  {m:16s} | LC12={np.mean([x['lc12_psnr'] for x in mr]):5.2f} LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f}±{np.std([x['lc13_psnr'] for x in mr]):.2f} "
          f"hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f}±{np.std([x['hlc13_psnr'] for x in mr]):.2f} "
          f"SSIM={np.mean([x['lc13_ssim'] for x in mr]):.3f} hSSIM={np.mean([x['hlc13_ssim'] for x in mr]):.3f} | "
          f"GT-L1={np.mean([x['gt_l1'] for x in mr]):5.2f} GT-L3={np.mean([x['gt_l3'] for x in mr]):5.2f} (d={np.mean([x['gt_drift'] for x in mr]):+.2f}) | "
          f"dErr={np.mean([x['derr_l3'] for x in mr]):.3f}m DC={np.mean([x['dc_l3'] for x in mr]):.3f} "
          f"surf={np.mean([x['n_surfels'] for x in mr]):6.0f} ovw={np.mean([x['anchors_overwritten'] for x in mr]):5.0f} t={np.mean([x['ms_per_step'] for x in mr]):4.1f}ms")

print("\n--- Wilcoxon Tests (PA-3DM vs Baselines) ---")
for b, st in d2["stat_tests"].items():
    print(f"  vs {b:16s} | hLC13: {st['hlc13_psnr']['diff']:+.2f} (p={st['hlc13_psnr']['wilcoxon_p']:.4f}) | "
          f"LC13: {st['lc13_psnr']['diff']:+.2f} (p={st['lc13_psnr']['wilcoxon_p']:.4f}) | "
          f"dErr: {st['derr_l3']['diff']:+.3f}m (p={st['derr_l3']['wilcoxon_p']:.4f}) | "
          f"drift: {st['gt_drift']['diff']:+.2f} (p={st['gt_drift']['wilcoxon_p']:.4f})")

print("\n" + "=" * 74)
print("EXP 3: RECURSIVE DRIFT & LIFTING-NOISE STRESS TEST")
print("=" * 74)
d3 = load("exp3_noise_drift.json")
for rg in d3["regimes"]:
    print(f"  Regime: {rg}")
    for m in ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_ema", "naive_kalman", "pa3dm"]:
        mr = [r for r in d3["records"] if r["regime"] == rg and r["method"] == m]
        print(f"    {m:16s} | hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f} LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f} dErr={np.mean([x['derr_l3'] for x in mr]):.3f}m drift={np.mean([x['gt_drift'] for x in mr]):+.2f}")

print("\n" + "=" * 74)
print("EXP 4: OCCLUSION-GAP HORIZON SWEEP (Delta k)")
print("=" * 74)
d4 = load("exp4_occlusion_gap.json")
for g in d4["gaps"]:
    vals = {m: np.mean([r["hlc_psnr"] for r in d4["records"] if r["gap"] == g and r["method"] == m]) for m in d4["methods"]}
    print(f"  gap={g:2d}: " + "  ".join(f"{m[:6]}={v:5.2f}" for m, v in vals.items()))

print("\n" + "=" * 74)
print("EXP 5: BOUNDED MEMORY CAP & EVICTION POLICIES")
print("=" * 74)
d5 = load("exp5_bounded_memory.json")
for c in d5["caps"]:
    lbl = "unbounded" if c == -1 else f"{c}"
    print(f"  cap={lbl}:")
    for p in d5["policies"]:
        mr = [r for r in d5["records"] if r["cap"] == c and r["policy"] == p]
        print(f"    {p:10s} | hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f} LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f} "
              f"ancRet={np.mean([x['anchor_retention_pct'] for x in mr]):5.1f}% dErr={np.mean([x['derr_l3'] for x in mr]):.3f}m DC={np.mean([x['dc_l3'] for x in mr]):.3f}")

print("\n" + "=" * 74)
print("EXP 6: COMPONENT ABLATIONS & LAMBDA_H SWEEP")
print("=" * 74)
d6 = load("exp6_ablations.json")
for v in ["Full PA-3DM", "-Anchors", "-HopDecay", "-RayCarving", "-HolePenalty", "-EdgeGate"]:
    mr = [r for r in d6["ablations"] if r["variant"] == v]
    print(f"  {v:14s} | hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f} LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f} dErr={np.mean([x['derr_l3'] for x in mr]):.3f}m surf={np.mean([x['n_surfels'] for x in mr]):6.0f} ovw={np.mean([x['anchors_overwritten'] for x in mr]):5.0f}")
print("  lambda_h sweep:")
for lh in [0.0, 0.2, 0.4, 0.65, 1.0, 1.5, 2.5]:
    mr = [r for r in d6["lambda_sweep"] if r["lam_h"] == lh]
    print(f"    lam={lh:4.2f} | hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f} LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f} dErr={np.mean([x['derr_l3'] for x in mr]):.3f}m drift={np.mean([x['gt_drift'] for x in mr]):+.2f} DC={np.mean([x['dc_l3'] for x in mr]):.3f}")
