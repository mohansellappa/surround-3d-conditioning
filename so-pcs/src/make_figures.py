"""
Generate publication-grade IEEE Transactions vector PDF figures from real experiment logs.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean IEEE Transactions styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Colorblind-safe Okabe-Ito-inspired palette
STYLE = {
    "random":        dict(label="Random (Surround)", color="#6c757d", ls="--", marker="o", ms=3.5, lw=1.25),
    "conf_topk":     dict(label="Conf-TopK",         color="#a67c52", ls=":",  marker="v", ms=3.0, lw=1.0),
    "invdepth_rand": dict(label="InvDepth-Rand",     color="#9c66b8", ls=":",  marker="^", ms=3.0, lw=1.0),
    "voxel_3d":      dict(label="Voxel-3D",          color="#009e73", ls="-.", marker="s", ms=3.3, lw=1.2),
    "fps_3d":        dict(label="FPS-3D",            color="#56b4e9", ls="-.", marker="D", ms=3.2, lw=1.2),
    "erp_grid":      dict(label="ERP-Grid",          color="#e69f00", ls="--", marker="P", ms=3.8, lw=1.25),
    "fps_sph":       dict(label="FPS-Sph",           color="#cc79a7", ls="-",  marker="X", ms=3.6, lw=1.25),
    "sopcs_fib":     dict(label="SO-PCS-Fib (ours)", color="#0072b2", ls="-",  marker="h", ms=3.8, lw=1.45),
    "sopcs_multi":   dict(label="SO-PCS-Multi (ours)", color="#2b9348", ls="-", marker="*", ms=4.5, lw=1.45),
    "sopcs_hybrid":  dict(label="SO-PCS-Geo (ours)", color="#d55e00", ls="-",  marker="o", ms=4.2, lw=1.85),
}


def load_json(name):
    with open(os.path.join(RES_DIR, name), "r") as f:
        return json.load(f)


def group_mean_std(records, key_fn, metric):
    buckets = defaultdict(list)
    for r in records:
        k = key_fn(r)
        if k is not None and np.isfinite(r.get(metric, float("nan"))):
            buckets[k].append(r[metric])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in buckets.items()}


# ---------------------------------------------------------------------------
# Fig 1: Teaser Comparison (Actual MultiRoom Turn-135 5% ERP Renders + Crops)
# ---------------------------------------------------------------------------
def make_fig1_teaser():
    data = np.load(os.path.join(RES_DIR, "qualitative_renders.npz"))
    sname = "MultiRoom"
    B, N = int(data[f"{sname}_meta_B"][0]), int(data[f"{sname}_meta_B"][1])
    fig = plt.figure(figsize=(7.15, 2.7))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.0, 1.0], wspace=0.05, hspace=0.14)

    panels = [
        ("GT Reference", f"{sname}_gt", None, f"{sname}_gt", "Ground-Truth 360°"),
        (f"Random ({B}/{N}, 5%)", f"{sname}_random_rgb", f"{sname}_random_dcc", f"{sname}_random_pp", "Pull-Push Proxy"),
        ("ERP-Grid (5%)", f"{sname}_erp_grid_rgb", f"{sname}_erp_grid_dcc", f"{sname}_erp_grid_pp", "Pull-Push Proxy"),
        ("SO-PCS-Geo (5%, ours)", f"{sname}_sopcs_hybrid_rgb", f"{sname}_sopcs_hybrid_dcc", f"{sname}_sopcs_hybrid_pp", "Pull-Push Proxy"),
    ]
    for col, (title, erp_k, dcc_k, pp_k, row2_lbl) in enumerate(panels):
        ax1 = fig.add_subplot(gs[0, col])
        ax1.imshow(np.clip(data[erp_k], 0, 1))
        ax1.set_xticks([]); ax1.set_yticks([])
        if dcc_k is not None:
            dcc_val = float(data[dcc_k][0])
            ax1.set_title(f"{title}\nDC-Cov = {dcc_val:.3f}", fontsize=7.0, pad=2.5,
                          color="#b83b00" if "ours" in title else "black",
                          fontweight="bold" if "ours" in title else "normal")
        else:
            full_dcc = float(data[f"{sname}_full_dcc"][0])
            ax1.set_title(f"{title}\nFull 100%: {full_dcc:.3f}", fontsize=7.0, pad=2.5)
        if col == 0:
            ax1.set_ylabel("360° Render", fontsize=6.8)
        for sp in ax1.spines.values():
            sp.set_edgecolor("#d55e00" if "ours" in title else "#444444")
            sp.set_linewidth(1.3 if "ours" in title else 0.5)

        ax2 = fig.add_subplot(gs[1, col])
        ax2.imshow(np.clip(data[pp_k], 0, 1))
        ax2.set_xticks([]); ax2.set_yticks([])
        if col == 0:
            ax2.set_ylabel("Pull-Push Fill", fontsize=6.8)
        for sp in ax2.spines.values():
            sp.set_edgecolor("#d55e00" if "ours" in title else "#444444")
            sp.set_linewidth(1.3 if "ours" in title else 0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig1_teaser.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2: Theory Verification (Prop 1 Polar Bias + Thm 1 Jensen Gap + Prop 2 FIM)
# ---------------------------------------------------------------------------
def make_fig2_theory():
    d = load_json("exp2_theory_verification.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25))

    # Panel (a): Prop 1 polar cap overweighting ratio
    ax = axes[0]
    caps_960 = [r for r in d["prop1_caps"] if r["H"] == 960]
    phi0 = [r["phi0_deg"] for r in caps_960]
    erp_c = [r["erp_cov"] for r in caps_960]
    dc_c = [r["dc_cov"] for r in caps_960]
    exact = [r["exact_s2"] for r in caps_960]
    ax.plot(phi0, erp_c, color="#e69f00", lw=1.6, ls="--", label="Unweighted ERP-Cov")
    ax.plot(phi0, exact, color="#222222", lw=1.6, label=r"Exact $S^2$ ($1-\sin\phi_0$)")
    ax.plot(phi0, dc_c, color="#0072b2", lw=1.2, ls=":", marker="o", ms=2.6, markevery=2, label="DC-Cov (ours)")
    ax.fill_between(phi0, exact, erp_c, color="#e69f00", alpha=0.16, label="Polar bias gap")
    ax.set_xlabel(r"Polar cap latitude $|\phi| \geq \phi_0$ (deg)")
    ax.set_ylabel("Reported coverage fraction")
    ax.set_title("(a) Prop. 1: ERP Polar Bias")
    ax.set_xlim(0, 85); ax.set_ylim(0, 1.02)
    ax.annotate("2.49× bias\nat 60°", xy=(60, 0.333), xytext=(53, 0.62),
                ha="center", fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.7, color="#8c5f00"))
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Thm 1 Jensen Gap & Coupon-Collector Curve
    ax = axes[1]
    for pname, lbl, col, ls, mk in [
        ("corridor_real", "Random (Corridor real)", "#d55e00", "-", "o"),
        ("courtyard_real", "Random (Courtyard real)", "#cc79a7", "-", "s"),
        ("mild_skew", "Random (Mild skew)", "#e69f00", "--", "^"),
        ("uniform", "Jensen bound (Uniform)", "#222222", ":", None),
    ]:
        rows = d["thm1_curves"][pname]["rows"]
        x = [r["B_over_K"] for r in rows]
        y_th = [r["theo_uncov_rand"] for r in rows]
        y_mc = [r["mc_uncov_rand_mean"] for r in rows]
        ax.plot(x, y_th, color=col, ls=ls, lw=1.35, label=lbl)
        if mk:
            ax.plot(x[::2], y_mc[::2], color=col, ls="none", marker=mk, ms=3.0, alpha=0.85)
    # Stratified reference (uniform occupancy)
    u_rows = d["thm1_curves"]["uniform"]["rows"]
    ax.plot([r["B_over_K"] for r in u_rows], [r["stratified_uncov"] for r in u_rows],
            color="#0072b2", lw=1.5, ls="-.", label=r"Stratified ($1 - B/K$)")
    ax.set_xlabel(r"Normalized budget $B / K$")
    ax.set_ylabel("Uncovered fraction on $S^2$")
    ax.set_title("(b) Thm. 1: Jensen Gap (lines=theory, dots=MC)")
    ax.set_xlim(0, 6.0); ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=5.8)

    # Panel (c): Prop 2 Bearing FIM lambda_min vs cone angle
    ax = axes[2]
    cf = d["prop2_cone_fim"]
    ang = [r["alpha_deg"] for r in cf]
    lmin = [r["rot_eig_min"] for r in cf]
    # Normalize by isotropic max (2/3)/sigma^2
    l_iso = lmin[-1]
    ax.plot(ang, [v / l_iso for v in lmin], color="#0072b2", lw=1.6, marker="o", ms=3.2, label=r"$\lambda_{\min}(\mathbf{I}_{\mathrm{rot}})/\lambda_{\mathrm{iso}}$")
    ax.set_xlabel(r"Point-cloud cone half-angle $\alpha$ (deg)")
    ax.set_ylabel(r"Normalized $\lambda_{\min}$ (rotation FIM)")
    ax.set_title("(c) Prop. 2: Angular Observability")
    ax.set_xscale("linear"); ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.8)
    ax.axhline(1.0, color="#555", ls="--", lw=0.8, label=r"Isotropic $S^2$ optimum")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.2)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG_DIR, "fig2_theory.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 3: Main Sparsity Sweep (4-panel on Turn-135 across 8 scenes)
# ---------------------------------------------------------------------------
def make_fig3_sparsity():
    d = load_json("exp1_sparsity_sweep.json")
    recs = [r for r in d["records"] if r["path"] == "turn135"]
    methods = ["random", "conf_topk", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_multi", "sopcs_hybrid"]
    metrics = [
        ("dc_cov", "DC-Cov (spherical) ↑", "(a) Distortion-Compensated Coverage"),
        ("ws_psnr_pp", "Pull-Push WS-PSNR (dB) ↑", "(b) Conditioning-Readiness Quality"),
        ("void_deg", "Max Void Radius (deg) ↓", "(c) Worst-Case Angular Blind Spot"),
        ("h_norm", "Norm. Spherical Entropy ↑", "(d) Angular Uniformity on $S^2$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.15))
    for ax, (mk, ylabel, title) in zip(axes, metrics):
        for m in methods:
            st = STYLE[m]
            m_recs = [r for r in recs if r["method"] == m]
            bs = sorted(set(r["frac"] for r in m_recs))
            ys, es = [], []
            for b in bs:
                vals = [r[mk] for r in m_recs if r["frac"] == b]
                ys.append(np.mean(vals))
                es.append(np.std(vals))
            xs = [100.0 * b for b in bs]
            ys = np.array(ys); es = np.array(es)
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"],
                    ms=st["ms"], lw=st["lw"], label=st["label"],
                    zorder=5 if m == "sopcs_hybrid" else 3)
            if m in ("sopcs_hybrid", "random"):
                ax.fill_between(xs, ys - 0.5 * es, ys + 0.5 * es, color=st["color"], alpha=0.12)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
        ax.set_xlabel("Point budget (% of $N$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=7.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               ncol=5, frameon=True, framealpha=0.95, fontsize=6.2, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG_DIR, "fig3_sparsity_curves.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 4: Qualitative 3-Scene Comparison (MultiRoom, LongCorridor, Courtyard)
# ---------------------------------------------------------------------------
def make_fig4_qualitative():
    data = np.load(os.path.join(RES_DIR, "qualitative_renders.npz"))
    cfgs = [
        ("MultiRoom", "Turn-135°, 5%"),
        ("LongCorridor", "Turn-135°, 2%"),
        ("Courtyard", "Off-Path, 5%"),
    ]
    cols = [
        ("GT", "gt", None),
        ("Full (100%)", "full_rgb", "full_dcc"),
        ("Random", "random_rgb", "random_dcc"),
        ("Voxel-3D", "voxel_3d_rgb", "voxel_3d_dcc"),
        ("ERP-Grid", "erp_grid_rgb", "erp_grid_dcc"),
        ("SO-PCS-Geo", "sopcs_hybrid_rgb", "sopcs_hybrid_dcc"),
    ]
    fig, axes = plt.subplots(len(cfgs), len(cols), figsize=(7.2, 2.35),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.24})
    for r_i, (sname, sublbl) in enumerate(cfgs):
        for c_i, (clbl, suffix, dcc_suf) in enumerate(cols):
            ax = axes[r_i, c_i]
            ax.imshow(np.clip(data[f"{sname}_{suffix}"], 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(clbl, fontsize=7.0,
                             color="#b83b00" if clbl == "SO-PCS-Geo" else "black",
                             fontweight="bold" if clbl == "SO-PCS-Geo" else "normal", pad=2.5)
            if c_i == 0:
                ax.set_ylabel(f"{sname}\n({sublbl})", fontsize=6.2)
            if dcc_suf is not None:
                val = float(data[f"{sname}_{dcc_suf}"][0])
                ax.text(0.97, 0.05, f"{val:.3f}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=5.6, color="#111111",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#f7f7f7", alpha=0.90, lw=0))
            for sp in ax.spines.values():
                sp.set_edgecolor("#d55e00" if clbl == "SO-PCS-Geo" else "#555")
                sp.set_linewidth(1.1 if clbl == "SO-PCS-Geo" else 0.4)

    fig.savefig(os.path.join(FIG_DIR, "fig4_qualitative.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 5: Path-Type Breakdown + Per-Latitude Coverage Profile
# ---------------------------------------------------------------------------
def make_fig5_paths_and_lat():
    d1 = load_json("exp1_sparsity_sweep.json")
    d6 = load_json("exp6_ablations_scalability.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.25), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # (a) Path-type breakdown at B=5%
    ax = axes[0]
    pts = ["linear", "turn90", "turn135", "offpath"]
    pt_lbls = ["Linear\n(0°)", "Turn\n90°", "Turn\n135°", "Off-Path\nElev. Loop"]
    ms = ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_hybrid"]
    x = np.arange(len(pts))
    w = 0.115
    for i, m in enumerate(ms):
        vals = []
        for pt in pts:
            v = [r["dc_cov"] for r in d1["records"] if r["path"] == pt and r["frac"] == 0.05 and r["method"] == m]
            vals.append(np.mean(v))
        st = STYLE[m]
        offset = (i - (len(ms) - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w * 0.92, color=st["color"], label=st["label"],
               edgecolor="black" if m == "sopcs_hybrid" else "none", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(pt_lbls)
    ax.set_ylabel("DC-Cov at 5% budget ↑")
    ax.set_title("(a) Performance by Camera Trajectory Type", pad=30)
    ax.set_ylim(0, 0.155)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.48, 1.24),
              fontsize=5.6, frameon=True, framealpha=0.95, columnspacing=0.8)

    # (b) Per-latitude coverage profile (showing ERP polar bias vs SO-PCS uniformity)
    ax = axes[1]
    lat = d6["ablation_6d_latitude"]
    lats = np.array(lat["lat_centers_deg"])
    for m in ["random", "fps_3d", "erp_grid", "sopcs_fib", "sopcs_hybrid"]:
        st = STYLE[m]
        ax.plot(lats, lat["methods"][m], color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st["marker"], ms=2.8, label=st["label"])
    ax.axvspan(60, 90, color="#e69f00", alpha=0.10)
    ax.axvspan(-90, -60, color="#e69f00", alpha=0.10)
    ax.text(74, ax.get_ylim()[1] * 0.85, "Polar\ncap", ha="center", fontsize=5.7, color="#8c5f00")
    ax.set_xlabel("Latitude $\\phi$ (deg)")
    ax.set_ylabel("Mean pixel coverage per band")
    ax.set_title("(b) Coverage Distribution Across Latitude (5%)")
    ax.set_xlim(-90, 90)
    ax.legend(loc="upper center", fontsize=5.7, frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=1.1)
    fig.savefig(os.path.join(FIG_DIR, "fig5_paths_latitude.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 6: 6-DoF Camera Pose Observability & Recovery Error
# ---------------------------------------------------------------------------
def make_fig6_pose():
    d = load_json("exp4_pose_observability.json")
    recs = d["records"]
    ms = ["random", "conf_topk", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_hybrid"]
    bs = sorted(d["budgets"])
    xs = [100.0 * b for b in bs]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.15))
    panels = [
        ("rot_err_deg", "Mean RotErr (deg) ↓", "(a) 6-DoF Rotation Error"),
        ("ate_pct", "ATE (% path length) ↓", "(b) Translation Error"),
        ("crlb_rot_deg", "CRLB Rot. (deg) ↓", "(c) Cramér–Rao Lower Bound"),
    ]
    for ax, (mk, yl, title) in zip(axes, panels):
        for m in ms:
            st = STYLE[m]
            ys = [np.mean([r[mk] for r in recs if r["method"] == m and r["frac"] == b]) for b in bs]
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"],
                    ms=st["ms"], lw=st["lw"], label=st["label"])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlabel("Point budget (% of $N$)")
        ax.set_ylabel(yl)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.14),
               ncol=4, frameon=True, framealpha=0.95, fontsize=6.2)
    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG_DIR, "fig6_pose_recovery.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 7: Active NBV (SO-NBV) & Depth Noise / Hard-Drop vs Soft Reliability
# ---------------------------------------------------------------------------
def make_fig7_nbv_noise():
    d5 = load_json("exp5_active_nbv.json")
    d3 = load_json("exp3_noise_robustness.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))

    # (a) SO-NBV DC-Cov vs M views
    ax = axes[0]
    nbv_styles = {
        "nbv_random":      dict(label="Random Views", color="#6c757d", ls="--", marker="o"),
        "nbv_uniform_yaw": dict(label="Uniform Yaw",  color="#56b4e9", ls="-.", marker="s"),
        "nbv_max_dist":    dict(label="Max Distance", color="#009e73", ls="-.", marker="^"),
        "nbv_erp_cov":     dict(label="ERP-Cov NBV",  color="#e69f00", ls="--", marker="P"),
        "nbv_so":          dict(label="SO-NBV (ours)", color="#d55e00", ls="-", marker="o"),
    }
    Ms = d5["Ms"]
    for nm, st in nbv_styles.items():
        ys = [np.mean([r["dc_cov"] for r in d5["records"] if r["method"] == nm and r["M"] == M]) for M in Ms]
        ax.plot(Ms, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.8,
                lw=1.7 if nm == "nbv_so" else 1.2, label=st["label"])
    ax.set_xticks(Ms)
    ax.set_xlabel("Selected perspective views $M$")
    ax.set_ylabel("DC-Cov (held-out paths) ↑")
    ax.set_title("(a) Active Next-Best-View")
    ax.legend(loc="lower right", fontsize=5.9, frameon=True)

    # (b) Noise Robustness: Depth MAE across noise regimes
    ax = axes[1]
    regimes = d3["regimes"]
    rx = np.arange(len(regimes))
    n_styles = {
        "random":         dict(label="Random",         color="#6c757d", ls="--", marker="o"),
        "random_drop10":  dict(label="Random (-10%)",  color="#999999", ls=":",  marker="s"),
        "fps_sph":        dict(label="FPS-Sph",        color="#cc79a7", ls="-",  marker="X"),
        "fps_sph_drop10": dict(label="FPS-Sph (-10%)", color="#9c66b8", ls=":",  marker="^"),
        "sopcs_geo_a25":  dict(label="SO-PCS (α=0.25)", color="#0072b2", ls="-", marker="h"),
        "sopcs_geo_a80":  dict(label="SO-PCS (α=0.80)", color="#d55e00", ls="-", marker="o"),
    }
    for m, st in n_styles.items():
        ys = [np.mean([r["pt_err_mean"] for r in d3["records"] if r["method"] == m and r["regime"] == rg]) for rg in regimes]
        ax.plot(rx, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.6,
                lw=1.65 if "a80" in m else 1.2, label=st["label"])
    ax.set_xticks(rx); ax.set_xticklabels([r.capitalize() for r in regimes])
    ax.set_xlabel("MVS depth noise / outlier regime")
    ax.set_ylabel("Mean 3D error of kept pts (m) ↓")
    ax.set_title("(b) Depth Error vs. Noise")
    ax.legend(loc="upper left", fontsize=5.5, frameon=True)

    # (c) Bad/Outlier point fraction vs DC-Cov trade-off in heavy noise
    ax = axes[2]
    hv = [r for r in d3["records"] if r["regime"] == "heavy"]
    v_labels = [
        ("random", "Rand", "#6c757d"), ("random_drop10", "Rand-10%", "#999999"),
        ("fps_sph", "FPS-Sph", "#cc79a7"), ("fps_sph_drop10", "FPS-Sph-10%", "#9c66b8"),
        ("sopcs_geo_a00", "α=0.0", "#56b4e9"), ("sopcs_geo_a25", "α=0.25", "#0072b2"),
        ("sopcs_geo_a55", "α=0.55", "#009e73"), ("sopcs_geo_a80", "α=0.80", "#d55e00"),
    ]
    for vk, vl, vc in v_labels:
        dcc = np.mean([r["dc_cov"] for r in hv if r["method"] == vk])
        bad = 100.0 * np.mean([r["bad_pt_frac"] for r in hv if r["method"] == vk])
        ax.scatter(bad, dcc, s=42, color=vc, edgecolor="black", linewidth=0.5, zorder=5)
        dx, dy, ha = 4, 2, "left"
        if vk == "sopcs_geo_a00":
            dx, dy, ha = -3, 5, "right"
        elif vk == "fps_sph_drop10":
            dx, dy, ha = -4, -9, "right"
        elif vk == "fps_sph":
            dx, dy, ha = -3, -9, "right"
        elif vk == "random_drop10":
            dx, dy, ha = -4, -2, "right"
        ax.annotate(vl, (bad, dcc), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=5.4)
    ax.set_xlim(27, 96); ax.set_ylim(0.070, 0.128)
    ax.set_xlabel("Selected outlier fraction (%) ↓")
    ax.set_ylabel("DC-Cov (heavy noise) ↑")
    ax.set_title("(c) Heavy-Noise Pareto Trade-off")

    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG_DIR, "fig7_nbv_noise.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 8: Ablations (Zones + T_poses) & Runtime Scaling (N = 10k..400k)
# ---------------------------------------------------------------------------
def make_fig8_ablations_scaling():
    d6 = load_json("exp6_ablations_scalability.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))

    # (a) Runtime scaling vs N (log-log)
    ax = axes[0]
    sc = d6["ablation_6e_scaling"]
    Ns = sorted(set(r["N"] for r in sc))
    for m in ["random", "erp_grid", "voxel_3d", "fps_sph", "fps_3d", "sopcs_fib", "sopcs_hybrid"]:
        st = STYLE[m]
        ys = [np.mean([r["runtime_ms"] for r in sc if r["method"] == m and r["N"] == N]) for N in Ns]
        ax.plot([n / 1000.0 for n in Ns], ys, color=st["color"], ls=st["ls"],
                marker=st["marker"], ms=3.2, lw=st["lw"], label=st["label"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Input point cloud size $N$ (×1000)")
    ax.set_ylabel("Selection runtime (ms) ↓")
    ax.set_title("(a) CPU Runtime Scaling ($B=1500$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.37), ncol=2,
              fontsize=5.2, frameon=True, framealpha=0.95, columnspacing=0.8)

    # (b) Zone & formulation ablation
    ax = axes[1]
    ab = d6["ablation_6a_zones"]
    order = ["ERP-Grid", "Iso-EqArea", "Fibonacci-K", "Hier-EqArea (SO-PCS-Fib)",
             "CELF-Sat (SO-PCS-Multi)", "CELF-Max (SO-PCS-Multi)", "Geo-Min (SO-PCS-Geo)", "Geo-Mean (SO-PCS-Geo)"]
    short = ["ERP\nGrid", "Iso\nEqA", "Fib\nK", "Hier\nEqA", "CELF\nSat", "CELF\nMax", "Geo\nMin", "Geo\nMean"]
    vals = [np.mean([r["dc_cov"] for r in ab if r["variant"] == o]) for o in order]
    cols = ["#e69f00", "#56b4e9", "#56b4e9", "#0072b2", "#74c69d", "#2b9348", "#f4a261", "#d55e00"]
    ax.bar(np.arange(len(order)), vals, color=cols, edgecolor="black", linewidth=0.4)
    ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(short, fontsize=5.6)
    ax.set_ylabel("DC-Cov at 5% budget ↑")
    ax.set_title("(b) Stratification & Objective Ablation")

    # (c) Trajectory pose count T & splat radius inset / line
    ax = axes[2]
    ab_b = d6["ablation_6b_poses"]
    ts = [r["T"] for r in ab_b]
    dc_m = [r["dc_cov_mean"] for r in ab_b]
    vd_m = [r["void_mean"] for r in ab_b]
    l1 = ax.plot(ts, dc_m, color="#d55e00", lw=1.6, marker="o", ms=3.8, label="DC-Cov ↑")
    ax.set_xlabel("Sampled trajectory poses $T$")
    ax.set_ylabel("DC-Cov at 5% budget ↑", color="#d55e00")
    ax.set_xticks(ts)
    ax2 = ax.twinx()
    l2 = ax2.plot(ts, vd_m, color="#0072b2", lw=1.4, ls="--", marker="s", ms=3.5, label="Max Void ↓")
    ax2.set_ylabel("Max Void (deg) ↓", color="#0072b2")
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=5.8, frameon=True)
    ax.set_title("(c) Effect of Trajectory Pose Count $T$")

    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG_DIR, "fig8_ablations_scaling.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    print("Generating all 8 IEEEtran vector PDF figures...")
    make_fig1_teaser()
    make_fig2_theory()
    make_fig3_sparsity()
    make_fig4_qualitative()
    make_fig5_paths_and_lat()
    make_fig6_pose()
    make_fig7_nbv_noise()
    make_fig8_ablations_scaling()
    print(f"Done! Saved 8 PDFs to {FIG_DIR}")
