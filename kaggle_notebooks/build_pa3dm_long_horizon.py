"""Build self-contained Kaggle T4 notebook for long-horizon PA-3DM neural validation.

Experiment A: Real Neural Occlusion-Gap Horizon Sweep (Delta k = 2, 6, 12)
  - 4 occluded indoor scenes: MultiRoom, OfficeLShape, LongCorridor, AtriumHall
  - 6 methods: open_loop, kv_w2, kv_w5, naive_overwrite, naive_kalman, pa3dm
  - Exact SD-1.5 Inpainting (fp16, 14 steps, 192x384) + Depth Anything V2 Small + AlexNet LPIPS
  - Read-only probes at Delta k = 2 and Delta k = 6 during the Delta k = 12 excursion (zero duplicate inference!)

Experiment B: Real Neural Bounded-Memory Eviction (B_max = 6,000 surfels, Delta k = 12)
  - 3 scenes where n_anchors < 6,000: MultiRoom (4,453), OfficeLShape (4,793), LongCorridor (4,326)
  - 4 policies: fifo, lru, conf_only, pa3dm (anchor-safe)
"""
import ast
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)


def read_src(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


spherical_code = read_src(os.path.join(OUT, "..", "so-pcs", "src", "spherical_math.py"))
scenes_code = read_src(os.path.join(OUT, "..", "so-pcs", "src", "scenes.py"))
memory_code = read_src(os.path.join(OUT, "..", "pa-3dm", "src", "memory_engine.py"))

# Ensure render_erp actually filters rho < 0.08 BEFORE computing Xc/rr/cc for pa3dm mode
old_block = """        else:
            xyz, rgb_src, rho_src, hop_src = self.xyz, self.rgb, self.rho, self.hop

        rgb = np.zeros((H, W, 3), dtype=np.float32)"""

new_block = """        else:
            xyz, rgb_src, rho_src, hop_src = self.xyz, self.rgb, self.rho, self.hop
            if self.cfg.mode == "pa3dm":
                keep_r = self.is_anchor | (self.rho >= 0.08)
                if not np.all(keep_r):
                    xyz, rgb_src, rho_src, hop_src = xyz[keep_r], rgb_src[keep_r], rho_src[keep_r], hop_src[keep_r]

        rgb = np.zeros((H, W, 3), dtype=np.float32)"""

old_after = """        # Only render reliable surfels in PA-3DM (suppresses low-rho decaying ghosts!)
        if self.cfg.mode == "pa3dm":
            keep_r = self.is_anchor | (self.rho >= 0.08)
            if not np.all(keep_r):
                xyz, rgb_src, rho_src, hop_src = xyz[keep_r], rgb_src[keep_r], rho_src[keep_r], hop_src[keep_r]

"""

assert old_block in memory_code and old_after in memory_code, "Expected block not found in memory_engine.py"
memory_code_fixed = memory_code.replace(old_block, new_block, 1).replace(old_after, "", 1)


def make_nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(src):
    lines = [l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))]
    ast.parse("\n".join(lines))
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


EXP_CODE = '''
import json, math, os, sys, time, zipfile
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import lpips
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import matplotlib.pyplot as plt

sys.path.insert(0, "/kaggle/working/src")
from scenes import get_all_scenes, build_sparse_view_point_cloud, render_erp
from memory_engine import MemoryConfig, ProvenanceMemory3D
from spherical_math import dc_coverage, ws_psnr, ws_ssim, pull_push_fill_erp, look_at_rotation

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

# 1. Real pretrained SD-1.5 Inpainting (fp16)
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.set_progress_bar_config(disable=True)

# 2. Real pretrained Depth Anything V2 Small (24.8M params, public un-gated)
d_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
d_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()

# 3. AlexNet LPIPS
loss_fn_lpips = lpips.LPIPS(net="alex").to(device).eval()

def compute_lpips(img_a, img_b):
    ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    with torch.no_grad():
        return float(loss_fn_lpips(ta, tb).item())

def neural_inpaint(cond_rgb, valid_mask, prompt, seed=0, steps=14, H=192, W=384):
    init_rgb = pull_push_fill_erp(cond_rgb, valid_mask, levels=5)
    img_pil = Image.fromarray(np.clip(init_rgb * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    hole_u8 = (~valid_mask).astype(np.uint8) * 255
    msk_pil = Image.fromarray(hole_u8).resize((W, H), Image.NEAREST)
    gen = torch.Generator(device=device).manual_seed(seed)
    res = pipe(
        prompt=prompt, image=img_pil, mask_image=msk_pil,
        height=H, width=W, num_inference_steps=steps, guidance_scale=5.5, strength=0.88, generator=gen,
    ).images[0]
    arr = np.asarray(res, dtype=np.float32) / 255.0
    m_rs = np.asarray(msk_pil, dtype=np.uint8) == 0
    raw_rs = np.asarray(Image.fromarray(np.clip(cond_rgb * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    return np.where(m_rs[..., None], raw_rs, arr)

def neural_lift_depth(gen_rgb, cond_dep, cond_mask, H=128, W=256):
    pil = Image.fromarray(np.clip(gen_rgb * 255, 0, 255).astype(np.uint8))
    inp = d_proc(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        pred = d_model(**inp).predicted_depth
        pred = F.interpolate(pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    disp = pred.float().cpu().numpy()
    disp = np.maximum(disp - disp.min(), 1e-4)
    if np.sum(cond_mask) >= 30:
        d_ref = np.maximum(cond_dep[cond_mask], 0.3)
        inv_ref = 1.0 / d_ref
        x = disp[cond_mask]
        xm, ym = np.median(x), np.median(inv_ref)
        denom = float(np.sum((x - xm) ** 2)) + 1e-8
        a = float(np.clip(np.sum((x - xm) * (inv_ref - ym)) / denom, 1e-4, 10.0))
        b = ym - a * xm
        inv_est = np.clip(a * disp + b, 1.0 / 35.0, 1.0 / 0.30)
        return (1.0 / inv_est).astype(np.float32)
    else:
        inv_norm = disp / (np.percentile(disp, 95) + 1e-6)
        return np.clip(1.0 / np.maximum(inv_norm * 0.45, 0.04), 0.4, 25.0).astype(np.float32)

def build_one_loop_12(scene):
    base = scene.offpath_centers
    idxs = np.linspace(0, len(base) - 1, 12, endpoint=False).astype(int)
    one = []
    for k, idx in enumerate(idxs):
        pos = base[idx]
        nxt = base[idxs[(k + 1) % 12]]
        tan = nxt - pos
        tgt = 0.55 * (pos + 2.5 * tan / max(np.linalg.norm(tan), 1e-4)) + 0.45 * scene.anchor_pos
        one.append((look_at_rotation(pos, tgt), pos))
    return one

def run_excursion(mem, one_loop, gt_loop, prompt, s_idx, H_sim, W_sim, H_sd, W_sd, probe_gaps=()):
    """
    Trajectory (16 main steps):
      0..2: warmup one_loop[0, 2, 4]  (so kv_sink = one_loop[0], far from target!)
      3   : Visit 1 = one_loop[6]     (far occluded opposite region!)
      4..14: travel away one_loop[7,8,9,10,11,0,1,2,3,4,5] (11 away steps)
      15  : Visit 2 (Delta k = 12) = one_loop[6]
    Read-only probes at Delta k in probe_gaps (e.g. 2 -> after step 4, 6 -> after step 8)
    render & generate pose_target WITHOUT mutating memory!
    """
    seq_idx = [0, 2, 4, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
    target_idx = 6
    target_R, target_t = one_loop[target_idx]
    gt_t_rgb, gt_t_dep = gt_loop[target_idx]
    n_anc0 = mem.n_anchors

    v1_rgb = v1_dep = v1_mask = None
    probes = {}

    for step, li in enumerate(seq_idx):
        R, t = one_loop[li]
        cr, cd, cm, crho, chop = mem.render_erp(R, t, H=H_sim, W=W_sim)
        seed = 5000 * s_idx + 31 * step + 7
        g_sd = neural_inpaint(cr, cm, prompt, seed=seed, steps=14, H=H_sd, W=W_sd)
        g_rgb = np.asarray(Image.fromarray(np.clip(g_sd * 255, 0, 255).astype(np.uint8)).resize((W_sim, H_sim), Image.BILINEAR), dtype=np.float32) / 255.0
        g_dep = neural_lift_depth(g_rgb, cd, cm, H=H_sim, W=W_sim)

        if step == 3:
            v1_rgb, v1_dep, v1_mask = g_rgb, g_dep, cm.copy()
        if step == 15:
            probes[12] = (g_rgb, g_dep, cm.copy(), dc_coverage(cm))
        else:
            mem.update(step, R, t, g_rgb, g_dep, cm, chop, stride=2, max_depth=35.0)

        # Read-only occlusion-gap probes (no mem.update!)
        if step == 4 and 2 in probe_gaps:
            pr, pd, pm, _, _ = mem.render_erp(target_R, target_t, H=H_sim, W=W_sim)
            p_sd = neural_inpaint(pr, pm, prompt, seed=9000 * s_idx + 202, steps=14, H=H_sd, W=W_sd)
            p_rgb = np.asarray(Image.fromarray(np.clip(p_sd * 255, 0, 255).astype(np.uint8)).resize((W_sim, H_sim), Image.BILINEAR), dtype=np.float32) / 255.0
            p_dep = neural_lift_depth(p_rgb, pd, pm, H=H_sim, W=W_sim)
            probes[2] = (p_rgb, p_dep, pm.copy(), dc_coverage(pm))
        elif step == 8 and 6 in probe_gaps:
            pr, pd, pm, _, _ = mem.render_erp(target_R, target_t, H=H_sim, W=W_sim)
            p_sd = neural_inpaint(pr, pm, prompt, seed=9000 * s_idx + 606, steps=14, H=H_sd, W=W_sd)
            p_rgb = np.asarray(Image.fromarray(np.clip(p_sd * 255, 0, 255).astype(np.uint8)).resize((W_sim, H_sim), Image.BILINEAR), dtype=np.float32) / 255.0
            p_dep = neural_lift_depth(p_rgb, pd, pm, H=H_sim, W=W_sim)
            probes[6] = (p_rgb, p_dep, pm.copy(), dc_coverage(pm))

    anc_ret = 100.0 * float(np.sum(mem.is_anchor)) / max(1, n_anc0)
    return v1_rgb, v1_dep, v1_mask, probes, gt_t_rgb, gt_t_dep, len(mem), anc_ret

PROMPTS = {
    "MultiRoom": "photorealistic apartment interior with doorway, tiled floor, bookshelf, indoor lights",
    "OfficeLShape": "photorealistic modern office interior with desks, monitors, carpet floor, bright window",
    "LongCorridor": "photorealistic brick hallway corridor with wooden doors and ceiling lights",
    "AtriumHall": "photorealistic double-height stone atrium hall with skylight, columns, indoor plants",
}

os.makedirs("/kaggle/working/out_pa3dm_lh", exist_ok=True)
scenes = [s for s in get_all_scenes() if s.name in PROMPTS]
H_sim, W_sim = 128, 256
H_sd, W_sd = 192, 384
vsz = 0.22

t_all = time.perf_counter()
gap_records = []
evict_records = []

# =====================================================================
# EXPERIMENT A: Long-Horizon Occlusion-Gap Sweep (Delta k = 2, 6, 12)
# =====================================================================
print("\\n=== EXPERIMENT A: REAL NEURAL OCCLUSION-GAP SWEEP (Delta k = 2, 6, 12) ===", flush=True)
methods_a = ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_kalman", "pa3dm"]

for s_idx, s in enumerate(scenes):
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
    one_loop = build_one_loop_12(s)
    gt_loop = [render_erp(s, R, t, H=H_sim, W=W_sim)[:2] for R, t in one_loop]
    prompt = PROMPTS[s.name]

    cfgs = {
        "open_loop":       MemoryConfig(mode="open_loop", voxel_size=vsz),
        "kv_w2":           MemoryConfig(mode="kv_cache", kv_window=2, voxel_size=vsz),
        "kv_w5":           MemoryConfig(mode="kv_cache", kv_window=5, voxel_size=vsz),
        "naive_overwrite": MemoryConfig(mode="naive_overwrite", voxel_size=vsz),
        "naive_kalman":    MemoryConfig(mode="naive_kalman", voxel_size=vsz),
        "pa3dm":           MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, max_surfels=35000),
    }

    p0_hole_t = None
    qual_gap12 = {}

    for m in methods_a:
        mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfgs[m])
        v1_rgb, v1_dep, v1_mask, probes, gt_rgb, gt_dep, n_surf, anc_ret = run_excursion(
            mem, one_loop, gt_loop, prompt, s_idx, H_sim, W_sim, H_sd, W_sd, probe_gaps=(2, 6)
        )
        if m == "open_loop":
            p0_hole_t = ~v1_mask

        for dk in (2, 6, 12):
            p_rgb, p_dep, p_msk, p_dc = probes[dk]
            lc = float(ws_psnr(p_rgb, v1_rgb))
            hlc = float(ws_psnr(p_rgb, v1_rgb, mask=p0_hole_t))
            ssim = float(ws_ssim(p_rgb, v1_rgb))
            lp = float(compute_lpips(p_rgb, v1_rgb))
            derr = float(np.mean(np.abs(p_dep - gt_dep)))
            gt_ps = float(ws_psnr(p_rgb, gt_rgb))
            rec = {
                "scene": s.name, "method": m, "gap": dk,
                "lc_psnr": lc, "hlc_psnr": hlc, "ssim": ssim, "lpips": lp,
                "derr": derr, "gt_psnr": gt_ps, "dc_cov": float(p_dc),
                "surfels": n_surf, "anchor_ret_pct": anc_ret,
            }
            gap_records.append(rec)
            if dk == 12:
                qual_gap12[m] = (v1_rgb, p_rgb, hlc, lc, derr, anc_ret)
                print(f"  [dk=12] {s.name:12s} | {m:15s} hLC={hlc:5.2f} LC={lc:5.2f} LPIPS={lp:.3f} dErr={derr:.2f}m DC={p_dc:.3f} anc={anc_ret:.0f}%", flush=True)

    # Save qualitative Delta k = 12 figure (3 rows x 6 methods)
    fig, axes = plt.subplots(3, len(methods_a), figsize=(17, 5.2))
    for ci, mk in enumerate(methods_a):
        v1, v2, hlc, lc, de, anc = qual_gap12[mk]
        axes[0, ci].imshow(v1); axes[0, ci].set_title(f"{mk}\\nVisit 1 (anc={anc:.0f}%)"); axes[0, ci].axis("off")
        axes[1, ci].imshow(v2); axes[1, ci].set_title(f"Revisit dk=12 (dErr={de:.2f}m)"); axes[1, ci].axis("off")
        diff = np.mean(np.abs(v2 - v1), axis=2)
        axes[2, ci].imshow(diff, cmap="inferno", vmin=0, vmax=0.35); axes[2, ci].set_title(f"|V2-V1| hLC={hlc:.2f}dB"); axes[2, ci].axis("off")
    fig.tight_layout()
    fig.savefig(f"/kaggle/working/out_pa3dm_lh/qual_gap12_{s.name}.png", dpi=180)
    plt.close(fig)
    print(f"Finished Exp A {s.name} ({s_idx+1}/{len(scenes)}), elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

# =====================================================================
# EXPERIMENT B: Real Neural Bounded-Memory Eviction (B_max = 6,000)
# =====================================================================
print("\\n=== EXPERIMENT B: REAL NEURAL BOUNDED-MEMORY EVICTION (B_max=6000, Delta k=12) ===", flush=True)
evict_scenes = [s for s in scenes if s.name in ("MultiRoom", "OfficeLShape", "LongCorridor")]
policies_b = ["fifo", "lru", "conf_only", "pa3dm"]

for s_idx, s in enumerate(evict_scenes):
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
    one_loop = build_one_loop_12(s)
    gt_loop = [render_erp(s, R, t, H=H_sim, W=W_sim)[:2] for R, t in one_loop]
    prompt = PROMPTS[s.name]

    # Reference P0 hole mask from open_loop
    ref_mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], MemoryConfig(mode="open_loop", voxel_size=vsz))
    _, _, ref_m, _, _ = ref_mem.render_erp(one_loop[6][0], one_loop[6][1], H=H_sim, W=W_sim)
    p0_hole_t = ~ref_m

    qual_ev = {}
    for pol in policies_b:
        cfg = MemoryConfig(
            mode="pa3dm", voxel_size=vsz, lam_h=0.65,
            max_surfels=6000, eviction=pol,
            protect_anchors=(pol == "pa3dm"),
        )
        mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfg)
        v1_rgb, v1_dep, v1_mask, probes, gt_rgb, gt_dep, n_surf, anc_ret = run_excursion(
            mem, one_loop, gt_loop, prompt, s_idx + 10, H_sim, W_sim, H_sd, W_sd, probe_gaps=()
        )
        p_rgb, p_dep, p_msk, p_dc = probes[12]
        lc = float(ws_psnr(p_rgb, v1_rgb))
        hlc = float(ws_psnr(p_rgb, v1_rgb, mask=p0_hole_t))
        ssim = float(ws_ssim(p_rgb, v1_rgb))
        lp = float(compute_lpips(p_rgb, v1_rgb))
        derr = float(np.mean(np.abs(p_dep - gt_dep)))
        rec = {
            "scene": s.name, "policy": pol, "cap": 6000,
            "lc_psnr": lc, "hlc_psnr": hlc, "ssim": ssim, "lpips": lp,
            "derr": derr, "dc_cov": float(p_dc),
            "surfels": n_surf, "anchor_ret_pct": anc_ret,
        }
        evict_records.append(rec)
        qual_ev[pol] = (v1_rgb, p_rgb, lc, hlc, derr, anc_ret)
        print(f"  [cap=6k] {s.name:12s} | {pol:10s} LC={lc:5.2f} hLC={hlc:5.2f} LPIPS={lp:.3f} dErr={derr:.2f}m DC={p_dc:.3f} anc={anc_ret:.1f}%", flush=True)

    fig, axes = plt.subplots(3, len(policies_b), figsize=(13, 5.2))
    for ci, pk in enumerate(policies_b):
        v1, v2, lc, hlc, de, anc = qual_ev[pk]
        axes[0, ci].imshow(v1); axes[0, ci].set_title(f"{pk} (6k)\\nVisit 1 (anc={anc:.0f}%)"); axes[0, ci].axis("off")
        axes[1, ci].imshow(v2); axes[1, ci].set_title(f"Revisit dk=12 (dErr={de:.2f}m)"); axes[1, ci].axis("off")
        diff = np.mean(np.abs(v2 - v1), axis=2)
        axes[2, ci].imshow(diff, cmap="inferno", vmin=0, vmax=0.35); axes[2, ci].set_title(f"|V2-V1| LC={lc:.2f}dB"); axes[2, ci].axis("off")
    fig.tight_layout()
    fig.savefig(f"/kaggle/working/out_pa3dm_lh/qual_evict6k_{s.name}.png", dpi=180)
    plt.close(fig)

# Summary printout
print("\\n=== SUMMARY: EXPERIMENT A (4-Scene Mean by Occlusion Gap) ===")
for dk in (2, 6, 12):
    print(f"\\n--- Gap Delta k = {dk} ---")
    for m in methods_a:
        mr = [r for r in gap_records if r["gap"] == dk and r["method"] == m]
        print(f"  {m:15s} | hLC={np.mean([x['hlc_psnr'] for x in mr]):5.2f} | LC={np.mean([x['lc_psnr'] for x in mr]):5.2f} | "
              f"SSIM={np.mean([x['ssim'] for x in mr]):.3f} | LPIPS={np.mean([x['lpips'] for x in mr]):.3f} | "
              f"dErr={np.mean([x['derr'] for x in mr]):.2f}m | DC={np.mean([x['dc_cov'] for x in mr]):.3f} | Anc={np.mean([x['anchor_ret_pct'] for x in mr]):5.1f}%")

print("\\n=== SUMMARY: EXPERIMENT B (3-Scene Mean, B_max = 6,000, Delta k = 12) ===")
for pol in policies_b:
    pr = [r for r in evict_records if r["policy"] == pol]
    print(f"  {pol:10s} | Anc={np.mean([x['anchor_ret_pct'] for x in pr]):5.1f}% | LC={np.mean([x['lc_psnr'] for x in pr]):5.2f} | "
          f"hLC={np.mean([x['hlc_psnr'] for x in pr]):5.2f} | SSIM={np.mean([x['ssim'] for x in pr]):.3f} | "
          f"LPIPS={np.mean([x['lpips'] for x in pr]):.3f} | dErr={np.mean([x['derr'] for x in pr]):.2f}m | DC={np.mean([x['dc_cov'] for x in pr]):.3f}")

# Save plot of hLC vs Delta k
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
for m, col, mk in [
    ("open_loop", "#777777", "o"), ("kv_w2", "#1f77b4", "s"), ("kv_w5", "#17becf", "^"),
    ("naive_overwrite", "#d62728", "x"), ("naive_kalman", "#9467bd", "d"), ("pa3dm", "#e67e00", "o"),
]:
    ys_hlc = [np.mean([r["hlc_psnr"] for r in gap_records if r["gap"] == dk and r["method"] == m]) for dk in (2, 6, 12)]
    ys_lp = [np.mean([r["lpips"] for r in gap_records if r["gap"] == dk and r["method"] == m]) for dk in (2, 6, 12)]
    lw = 2.6 if m == "pa3dm" else 1.5
    axes[0].plot([2, 6, 12], ys_hlc, color=col, marker=mk, linewidth=lw, label=m)
    axes[1].plot([2, 6, 12], ys_lp, color=col, marker=mk, linewidth=lw, label=m)
axes[0].set_title("Unobserved Revisit hLC-PSNR (dB) ↑"); axes[0].set_xlabel("Occlusion gap Δk (steps)"); axes[0].set_xticks([2, 6, 12]); axes[0].grid(alpha=0.3)
axes[1].set_title("Revisit LPIPS ↓"); axes[1].set_xlabel("Occlusion gap Δk (steps)"); axes[1].set_xticks([2, 6, 12]); axes[1].grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("/kaggle/working/out_pa3dm_lh/gap_horizon_summary.png", dpi=180)
plt.close(fig)

with open("/kaggle/working/out_pa3dm_lh/pa3dm_long_horizon_results.json", "w") as f:
    json.dump({"gap_records": gap_records, "evict_records": evict_records}, f, indent=2)

with zipfile.ZipFile("/kaggle/working/pa3dm_long_horizon_outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in sorted(os.listdir("/kaggle/working/out_pa3dm_lh")):
        zf.write(os.path.join("/kaggle/working/out_pa3dm_lh", fn), fn)

print("\\nSaved /kaggle/working/pa3dm_long_horizon_outputs.zip! Total time:", round((time.perf_counter()-t_all)/60, 2), "min", flush=True)
'''

nb = make_nb([
    md("# Avenue B (`PA-3DM`) — Long-Horizon Neural Follow-Up (`Δk = 2, 6, 12` + `B_max = 6k` Eviction)\n\n"
       "Follow-up Kaggle T4 GPU experiment directly testing the regime where fixed KV caches (`W=2`, `W=5`) expire using "
       "**real pretrained `stable-diffusion-v1-5/stable-diffusion-inpainting` (`fp16`)**, "
       "**real pretrained `depth-anything/Depth-Anything-V2-Small-hf` lifting**, and **`LPIPS` (AlexNet)**.\n\n"
       "- **Exp A:** Occlusion-gap horizon sweep (`Δk ∈ {2, 6, 12}`) across 4 occluded scenes (`MultiRoom`, `OfficeLShape`, `LongCorridor`, `AtriumHall`).\n"
       "- **Exp B:** Bounded-memory eviction (`B_max = 6,000`) at `Δk = 12` across 3 scenes (`MultiRoom`, `OfficeLShape`, `LongCorridor`).\n\n"
       "**Settings:** Accelerator = `GPU T4 x2` (or single T4), Internet = `ON`. Est. runtime: ~11–14 min."),
    code("!pip install -q diffusers transformers accelerate lpips scipy pillow matplotlib"),
    code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)"),
    code("%%writefile /kaggle/working/src/spherical_math.py\n" + spherical_code),
    code("%%writefile /kaggle/working/src/scenes.py\n" + scenes_code),
    code("%%writefile /kaggle/working/src/memory_engine.py\n" + memory_code_fixed),
    code(EXP_CODE),
])

out_path = os.path.join(OUT, "pa3dm_long_horizon_kaggle_t4.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Built and AST-verified:", out_path, os.path.getsize(out_path) // 1024, "KB")
