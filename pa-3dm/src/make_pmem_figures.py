"""Generate 7 publication-grade IEEE Transactions vector PDF figures for Avenue B (PA-3DM)."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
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

STYLE = {
    "open_loop":       dict(label="OpenLoop (Surround)", color="#6c757d", ls="--", marker="o", ms=3.2, lw=1.2),
    "kv_w2":           dict(label="KV-Cache W=2",        color="#56b4e9", ls="-.", marker="s", ms=3.0, lw=1.2),
    "kv_w5":           dict(label="KV-Cache W=5",        color="#0072b2", ls="-.", marker="^", ms=3.2, lw=1.2),
    "naive_overwrite": dict(label="Naive Overwrite",     color="#cc79a7", ls=":",  marker="v", ms=3.0, lw=1.2),
    "naive_ema":       dict(label="Naive EMA (0.35)",    color="#e69f00", ls="--", marker="P", ms=3.4, lw=1.2),
    "naive_kalman":    dict(label="Naive Kalman",        color="#009e73", ls="-.", marker="D", ms=3.0, lw=1.2),
    "pa3dm":           dict(label="PA-3DM (ours)",       color="#d55e00", ls="-",  marker="o", ms=3.8, lw=1.85),
}

def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def make_fig1_qualitative():
    d = np.load(os.path.join(RES, "qualitative_pmem.npz"))
    methods = [
        ("OpenLoop (Static)", "open_loop"),
        ("Naive Overwrite", "naive_overwrite"),
        ("Naive Kalman", "naive_kalman"),
        ("PA-3DM (ours)", "pa3dm"),
    ]
    fig = plt.figure(figsize=(7.15, 3.05))
    gs = gridspec.GridSpec(3, 5, width_ratios=[1, 1, 1, 1, 1], wspace=0.05, hspace=0.20)

    # Col 0: GT (top), Hop map (mid), Rho map (bot)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(np.clip(d["gt"], 0, 1))
    ax.set_title("GT Reference", fontsize=6.8, pad=2)
    ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[1, 0]); im_h = ax.imshow(d["pa3dm_hop"], cmap="viridis", vmin=0, vmax=5)
    ax.set_title("PA-3DM Hop $\\tilde{h}$", fontsize=6.6, pad=2)
    ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[2, 0]); ax.imshow(d["pa3dm_rho"], cmap="magma", vmin=0, vmax=1)
    ax.set_title("Reliability $\\rho$", fontsize=6.6, pad=2)
    ax.set_xticks([]); ax.set_yticks([])

    row_lbls = ["Visit 1", "Visit 3", "$|V_3 - V_1|$"]
    for ci, (lbl, m) in enumerate(methods, start=1):
        is_ours = (m == "pa3dm")
        lc = float(d[f"{m}_lc"][0])
        for ri, suf in enumerate(["v1", "v3", "diff"]):
            ax = fig.add_subplot(gs[ri, ci])
            if suf == "diff":
                ax.imshow(d[f"{m}_diff"], cmap="inferno", vmin=0.0, vmax=0.35)
                ax.text(0.97, 0.06, f"LC={lc:.1f}dB", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=5.4, color="white", bbox=dict(fc="black", alpha=0.68, pad=0.14, lw=0))
            else:
                ax.imshow(np.clip(d[f"{m}_{suf}"], 0, 1))
            if ci == 1:
                ax.set_ylabel(row_lbls[ri], fontsize=6.5, labelpad=2)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(lbl, fontsize=7.0, pad=2,
                             color="#b83b00" if is_ours else "black",
                             fontweight="bold" if is_ours else "normal")
            for sp in ax.spines.values():
                sp.set_edgecolor("#d55e00" if is_ours else "#555")
                sp.set_linewidth(1.2 if is_ours else 0.45)

    fig.savefig(os.path.join(FIG, "fig1_teaser_pmem.pdf"))
    plt.close(fig)


def make_fig2_theory():
    d = load("exp1_theory.json")
    ks = np.arange(1, d["K"] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))

    # (a) Recursive Bias
    ax = axes[0]
    cfg_t = [
        ("overwrite", "Overwrite ($\\Theta(K)$)", "#cc79a7", ":"),
        ("ema",       "EMA $\\alpha$=0.35 ($\\Theta(K)$)", "#e69f00", "--"),
        ("kalman",    "Running Avg ($\\Theta(\\ln K)$)", "#009e73", "-."),
        ("pa3dm",     "PA-3DM ($\\mathcal{O}(1)$ bound)", "#d55e00", "-"),
        ("anchor_h0", "Real $h=0$ anchor (0)", "#222222", ":"),
    ]
    for k, lbl, col, ls in cfg_t:
        ax.plot(ks, d["curves"][k]["bias_th"], color=col, ls=ls, lw=1.45, label=lbl)
        ax.plot(ks[::6], d["curves"][k]["bias_mc"][::6], color=col, ls="none", marker="o", ms=2.5)
    ax.axhline(d["pa3dm_bias_bound"], color="#d55e00", lw=0.7, ls="--", alpha=0.6)
    ax.set_xlabel("Recursive loop step $K$")
    ax.set_ylabel("Mean drift bias $\\mathbb{E}[\\hat{x}_K - x^*]$")
    ax.set_title("(a) Thm. 1: Bias Stability")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.legend(loc="upper left", fontsize=5.3, frameon=True)

    # (b) Recursive Variance
    ax = axes[1]
    for k, lbl, col, ls in cfg_t:
        ax.plot(ks, d["curves"][k]["var_th"], color=col, ls=ls, lw=1.45, label=lbl)
        ax.plot(ks[::6], d["curves"][k]["var_mc"][::6], color=col, ls="none", marker="s", ms=2.4)
    ax.axhline(d["kalman_var_bound"], color="#009e73", lw=0.7, ls="--", alpha=0.6)
    ax.set_xlabel("Recursive loop step $K$")
    ax.set_ylabel("Variance $\\mathrm{Var}(\\hat{x}_K)$")
    ax.set_title("(b) Thm. 1: Variance Stability")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=5.3, frameon=True)

    # (c) Prop 1 Pareto
    ax = axes[2]
    p1 = d["prop1_pareto"]
    lams = [r["lam_h"] for r in p1]
    bias = [r["asymp_bias"] for r in p1]
    rel = [r["one_hop_rel"] for r in p1]
    l1 = ax.plot(lams, bias, color="#d55e00", lw=1.6, marker="o", ms=2.8, label="Asymp. bias bound ↓")
    ax.set_xlabel("Decay rate $\\lambda_h$")
    ax.set_ylabel("Asymptotic bias bound", color="#d55e00")
    ax2 = ax.twinx()
    l2 = ax2.plot(lams, rel, color="#0072b2", lw=1.5, ls="--", marker="s", ms=2.6, label="1-hop reliability $e^{-\\lambda_h}$ ↑")
    ax2.set_ylabel("1-hop weight $e^{-\\lambda_h}$", color="#0072b2")
    ax2.grid(False)
    ax.axvline(0.65, color="#555", ls=":", lw=0.9)
    ax.text(0.69, max(bias) * 0.65, "default\n$\\lambda_h=0.65$", fontsize=5.5, color="#333")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=5.4, frameon=True)
    ax.set_title("(c) Prop. 1: Decay Trade-off")

    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG, "fig2_theory_pmem.pdf"))
    plt.close(fig)


def make_fig3_multiloop():
    d = load("exp2_multiloop.json")
    steps = np.arange(1, 37)
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))
    panels = [
        ("gt_psnr", "GT WS-PSNR (dB) ↑", "(a) Appearance Fidelity vs. Step"),
        ("d_err", "Depth Error MAE (m) ↓", "(b) 3D Depth Drift vs. Step"),
        ("dc_cov", "Persistent DC-Cov ↑", "(c) Scene Coverage vs. Step"),
    ]
    for ax, (mk, yl, title) in zip(axes, panels):
        for m in d["methods"]:
            st = STYLE[m]
            ax.plot(steps, d["step_curves"][m][mk], color=st["color"], ls=st["ls"], lw=st["lw"],
                    label=st["label"], zorder=5 if m == "pa3dm" else 3)
        ax.axvline(12.5, color="#888", ls=":", lw=0.8)
        ax.axvline(24.5, color="#888", ls=":", lw=0.8)
        ax.text(6.5, ax.get_ylim()[0] + 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "Loop 1", ha="center", fontsize=5.4, color="#666")
        ax.text(18.5, ax.get_ylim()[0] + 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "Loop 2", ha="center", fontsize=5.4, color="#666")
        ax.text(30.5, ax.get_ylim()[0] + 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "Loop 3", ha="center", fontsize=5.4, color="#666")
        ax.set_xlabel("Streaming frame index $k$")
        ax.set_ylabel(yl)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               ncol=4, frameon=True, framealpha=0.95, fontsize=6.1)
    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG, "fig3_multiloop_curves.pdf"))
    plt.close(fig)


def make_fig4_stress_and_gap():
    d3 = load("exp3_noise_drift.json")
    d4 = load("exp4_occlusion_gap.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))

    # (a) Noise/drift stress: dErr-L3
    ax = axes[0]
    rgs = d3["regimes"]; rx = np.arange(len(rgs))
    for m in d3["methods"]:
        st = STYLE[m]
        ys = [np.mean([r["derr_l3"] for r in d3["records"] if r["regime"] == rg and r["method"] == m]) for rg in rgs]
        ax.plot(rx, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=st["ms"], lw=st["lw"], label=st["label"])
    ax.set_xticks(rx); ax.set_xticklabels([r.capitalize() for r in rgs])
    ax.set_xlabel("Drift & lifting-noise regime")
    ax.set_ylabel("Loop-3 Depth MAE (m) ↓")
    ax.set_title("(a) 3D Drift Under Stress")

    # (b) Noise/drift stress: hLC13
    ax = axes[1]
    for m in d3["methods"]:
        st = STYLE[m]
        ys = [np.mean([r["hlc13_psnr"] for r in d3["records"] if r["regime"] == rg and r["method"] == m]) for rg in rgs]
        ax.plot(rx, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=st["ms"], lw=st["lw"], label=st["label"])
    ax.set_xticks(rx); ax.set_xticklabels([r.capitalize() for r in rgs])
    ax.set_xlabel("Drift & lifting-noise regime")
    ax.set_ylabel("Unobserved hLC(1,3) (dB) ↑")
    ax.set_title("(b) Revisit Consistency Under Stress")

    # (c) Occlusion-gap horizon sweep
    ax = axes[2]
    gaps = d4["gaps"]
    for m in d4["methods"]:
        st = STYLE[m]
        ys = [np.mean([r["hlc_psnr"] for r in d4["records"] if r["gap"] == g and r["method"] == m]) for g in gaps]
        ax.plot(gaps, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=st["ms"], lw=st["lw"], label=st["label"])
    ax.set_xticks(gaps)
    ax.set_xlabel("Occlusion gap $\\Delta k$ (chunks)")
    ax.set_ylabel("Revisit hLC-PSNR (dB) ↑")
    ax.set_title("(c) Horizon Persistence vs. Gap")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               ncol=4, frameon=True, framealpha=0.95, fontsize=6.1)
    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG, "fig4_stress_gap.pdf"))
    plt.close(fig)


def make_fig5_memory_and_ablations():
    d5 = load("exp5_bounded_memory.json")
    d6 = load("exp6_ablations.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.2))

    # (a) Bounded-memory eviction: anchor retention %
    ax = axes[0]
    p_style = {
        "fifo":      dict(label="FIFO", color="#cc79a7", ls="--", marker="s"),
        "lru":       dict(label="LRU", color="#56b4e9", ls="-.", marker="^"),
        "random":    dict(label="Random", color="#6c757d", ls=":", marker="o"),
        "conf_only": dict(label="Conf-Only", color="#e69f00", ls="--", marker="P"),
        "pa3dm":     dict(label="PA-3DM (ours)", color="#d55e00", ls="-", marker="o"),
    }
    cap_order = [6000, 10000, 16000, -1]
    cap_lbls = ["6k", "10k", "16k", "∞"]
    cx = np.arange(len(cap_order))
    for pol, st in p_style.items():
        ys = [np.mean([r["anchor_retention_pct"] for r in d5["records"] if r["cap"] == c and r["policy"] == pol]) for c in cap_order]
        ax.plot(cx, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5,
                lw=1.7 if pol == "pa3dm" else 1.2, label=st["label"])
    ax.set_xticks(cx); ax.set_xticklabels(cap_lbls)
    ax.set_xlabel("Memory cap $B_{\\max}$ (surfels)")
    ax.set_ylabel("Real $h=0$ anchor retention (%) ↑")
    ax.set_title("(a) Anchor Survival vs. Cap")
    ax.set_ylim(-5, 108)
    ax.legend(loc="lower right", fontsize=5.5, frameon=True)

    # (b) Component leave-one-out ablation (dErr-L3 & hLC13)
    ax = axes[1]
    vars_o = ["Full PA-3DM", "-Anchors", "-HopDecay", "-RayCarving", "-HolePenalty", "-EdgeGate"]
    short = ["Full", "-Anc", "-Hop", "-Carve", "-Hole", "-Edge"]
    derrs = [np.mean([r["derr_l3"] for r in d6["ablations"] if r["variant"] == v]) for v in vars_o]
    cols = ["#d55e00", "#56b4e9", "#009e73", "#e69f00", "#cc79a7", "#6c757d"]
    ax.bar(np.arange(len(vars_o)), derrs, color=cols, edgecolor="black", linewidth=0.45)
    ax.set_xticks(np.arange(len(vars_o))); ax.set_xticklabels(short, fontsize=6.0)
    ax.set_ylabel("Loop-3 Depth MAE (m) ↓")
    ax.set_title("(b) Leave-One-Out Ablation")

    # (c) lambda_h sensitivity curve
    ax = axes[2]
    lams = [0.0, 0.2, 0.4, 0.65, 1.0, 1.5, 2.5]
    hlcs = [np.mean([r["hlc13_psnr"] for r in d6["lambda_sweep"] if r["lam_h"] == l]) for l in lams]
    des = [np.mean([r["derr_l3"] for r in d6["lambda_sweep"] if r["lam_h"] == l]) for l in lams]
    l1 = ax.plot(lams, hlcs, color="#d55e00", lw=1.6, marker="o", ms=3.5, label="hLC(1,3) (dB) ↑")
    ax.set_xlabel("Provenance decay rate $\\lambda_h$")
    ax.set_ylabel("Unobserved hLC(1,3) (dB) ↑", color="#d55e00")
    ax2 = ax.twinx()
    l2 = ax2.plot(lams, des, color="#0072b2", lw=1.4, ls="--", marker="s", ms=3.2, label="Depth MAE (m) ↓")
    ax2.set_ylabel("Loop-3 Depth MAE (m) ↓", color="#0072b2")
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=5.5, frameon=True)
    ax.set_title("(c) Sensitivity to $\\lambda_h$")

    fig.tight_layout(w_pad=0.9)
    fig.savefig(os.path.join(FIG, "fig5_memory_ablations.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    print("Generating all 5 multi-panel IEEEtran vector PDF figures for PA-3DM...")
    make_fig1_qualitative()
    make_fig2_theory()
    make_fig3_multiloop()
    make_fig4_stress_and_gap()
    make_fig5_memory_and_ablations()
    print(f"Done! Saved 5 PDFs to {FIG}")
