"""Build two self-contained, T4-safe Kaggle .ipynb notebooks embedding our verified code."""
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
samplers_code = read_src(os.path.join(OUT, "..", "so-pcs", "src", "samplers.py"))
memory_code = read_src(os.path.join(OUT, "..", "pa-3dm", "src", "memory_engine.py"))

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
    # Syntax-check every code cell that isn't shell magic!
    lines = [l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))]
    ast.parse("\n".join(lines))
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}

# ===========================================================================
# NOTEBOOK 1: SO-PCS + Real Pretrained SD-1.5 Inpainting + LPIPS on Kaggle T4
# ===========================================================================
SOPCS_EXP_CODE = '''
import json, math, os, sys, time, zipfile
import numpy as np
from PIL import Image
import torch
import lpips
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
import matplotlib.pyplot as plt

sys.path.insert(0, "/kaggle/working/src")
from scenes import get_all_scenes, build_sparse_view_point_cloud, build_test_paths, render_erp
from samplers import SAMPLERS
from spherical_math import (
    dc_coverage, erp_coverage, psnr, ws_psnr, ws_ssim,
    pull_push_fill_erp, splat_point_cloud_cubemap_to_erp,
    fibonacci_sphere, max_void_angle_deg, crop_perspective_from_erp,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

# Load public un-gated SD-1.5 Inpainting (fp16, ~4 GB VRAM on T4)
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.set_progress_bar_config(disable=True)

# Perceptual metric LPIPS (AlexNet)
loss_fn_lpips = lpips.LPIPS(net="alex").to(device).eval()

def compute_lpips(img_a, img_b):
    ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    with torch.no_grad():
        return float(loss_fn_lpips(ta, tb).item())

PROMPTS = {
    "LivingRoom": "photorealistic modern living room interior, sofa, wood floor, natural window light",
    "MultiRoom": "photorealistic two-room apartment interior, doorway, tiled floor, bookshelf, soft lighting",
    "LongCorridor": "photorealistic architectural brick corridor hallway, wooden doors, ceiling lights, perspective",
    "AtriumHall": "photorealistic double-height stone atrium hall, skylight, columns, indoor plants",
    "KitchenDining": "photorealistic modern kitchen and dining room interior, island counter, pendant lamps",
    "OfficeLShape": "photorealistic L-shaped office interior, desks, monitors, carpet floor, bright window",
}

def sd_inpaint_view(cond_rgb, valid_mask, prompt, seed=0, steps=18, out_h=256, out_w=512):
    # Pre-fill holes with pull-push so latent initialization is structurally grounded
    init_rgb = pull_push_fill_erp(cond_rgb, valid_mask, levels=5)
    img_pil = Image.fromarray(np.clip(init_rgb * 255, 0, 255).astype(np.uint8)).resize((out_w, out_h), Image.BILINEAR)
    # Inpaint mask: 255 = hole (generate), 0 = known conditioning pixel (preserve)
    hole_u8 = (~valid_mask).astype(np.uint8) * 255
    msk_pil = Image.fromarray(hole_u8).resize((out_w, out_h), Image.NEAREST)
    gen = torch.Generator(device=device).manual_seed(seed)
    res = pipe(
        prompt=prompt,
        image=img_pil,
        mask_image=msk_pil,
        height=out_h,
        width=out_w,
        num_inference_steps=steps,
        guidance_scale=5.5,
        strength=0.92,
        generator=gen,
    ).images[0]
    arr = np.asarray(res, dtype=np.float32) / 255.0
    # Composite exact known conditioning pixels back over mask=1 for crisp faithfulness
    m_rs = np.asarray(msk_pil, dtype=np.uint8) == 0
    raw_rs = np.asarray(Image.fromarray(np.clip(cond_rgb * 255, 0, 255).astype(np.uint8)).resize((out_w, out_h), Image.BILINEAR), dtype=np.float32) / 255.0
    return np.where(m_rs[..., None], raw_rs, arr)

os.makedirs("/kaggle/working/out_sopcs", exist_ok=True)
scenes = [s for s in get_all_scenes() if s.name in PROMPTS]
methods = ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_geo"]
method_map = {**SAMPLERS, "sopcs_geo": SAMPLERS["sopcs_hybrid"]}
budgets = [0.02, 0.05, 0.10, 0.20]
eval_fib = fibonacci_sphere(1024)
H, W = 256, 512
face_sz = 144

records = []
t_all = time.perf_counter()

for s_idx, s in enumerate(scenes):
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=112, hfov_deg=90.0)
    paths = build_test_paths(s, n_frames=7)
    tpath = paths["turn135"]
    R, pos = tpath[3]  # Mid-turn 135 deg — hardest Surround test!
    mean_pos = np.mean([p[1] for p in tpath], axis=0)
    gt_rgb, gt_dep, _, _ = render_erp(s, R, pos, H=H, W=W)
    prompt = PROMPTS[s.name]
    N = len(pc["xyz"])

    # Full 100% reference
    frgb, _, fmsk = splat_point_cloud_cubemap_to_erp(pc["xyz"], pc["rgb"], R, pos, H=H, W=W, face_size=face_sz, splat_radius_px=1)
    f_gen = sd_inpaint_view(frgb, fmsk, prompt, seed=42 + s_idx, steps=18, out_h=H, out_w=W)
    f_rec = {
        "scene": s.name, "method": "full_100", "frac": 1.0, "B": N,
        "dc_cov": dc_coverage(fmsk), "erp_cov": erp_coverage(fmsk),
        "ws_psnr": ws_psnr(f_gen, gt_rgb), "ws_ssim": ws_ssim(f_gen, gt_rgb),
        "lpips": compute_lpips(f_gen, gt_rgb),
        "void_deg": max_void_angle_deg(pc["xyz"], pos, eval_fib),
        "sd_ms": 0.0,
    }
    records.append(f_rec)

    for frac in budgets:
        B = max(20, int(round(frac * N)))
        row_imgs = {}
        for m in methods:
            idx = method_map[m](pc["xyz"], pc["conf"], B, mean_pos, seed=s_idx, poses=tpath)
            rgb_m, _, msk_m = splat_point_cloud_cubemap_to_erp(
                pc["xyz"][idx], pc["rgb"][idx], R, pos, H=H, W=W, face_size=face_sz, splat_radius_px=1
            )
            t0 = time.perf_counter()
            gen_m = sd_inpaint_view(rgb_m, msk_m, prompt, seed=42 + s_idx, steps=18, out_h=H, out_w=W)
            sd_ms = 1000.0 * (time.perf_counter() - t0)
            rec = {
                "scene": s.name, "method": m, "frac": frac, "B": B,
                "dc_cov": dc_coverage(msk_m), "erp_cov": erp_coverage(msk_m),
                "ws_psnr": ws_psnr(gen_m, gt_rgb), "ws_ssim": ws_ssim(gen_m, gt_rgb),
                "lpips": compute_lpips(gen_m, gt_rgb),
                "void_deg": max_void_angle_deg(pc["xyz"][idx], pos, eval_fib),
                "sd_ms": sd_ms,
            }
            records.append(rec)
            if frac == 0.05 and s.name in ("MultiRoom", "LongCorridor", "LivingRoom"):
                row_imgs[m] = (rgb_m, gen_m, rec["dc_cov"], rec["ws_psnr"], rec["lpips"])

        # Save qualitative 5% comparison PNG
        if row_imgs:
            show = ["random", "fps_3d", "erp_grid", "sopcs_fib", "sopcs_geo"]
            fig, axes = plt.subplots(2, len(show) + 1, figsize=(15, 4.2))
            axes[0, 0].imshow(gt_rgb); axes[0, 0].set_title("GT ERP"); axes[0, 0].axis("off")
            axes[1, 0].imshow(f_gen); axes[1, 0].set_title(f"Full 100%\\nDC={f_rec['dc_cov']:.3f} LPIPS={f_rec['lpips']:.3f}"); axes[1, 0].axis("off")
            for ci, mk in enumerate(show, start=1):
                c_img, g_img, dc, wp, lp = row_imgs[mk]
                axes[0, ci].imshow(c_img); axes[0, ci].set_title(f"{mk} (5% cond)\\nDC={dc:.3f}"); axes[0, ci].axis("off")
                axes[1, ci].imshow(g_img); axes[1, ci].set_title(f"SD-1.5 Inpaint\\nPSNR={wp:.2f} LPIPS={lp:.3f}"); axes[1, ci].axis("off")
            fig.tight_layout()
            fig.savefig(f"/kaggle/working/out_sopcs/qual_{s.name}_5pct.png", dpi=180)
            plt.close(fig)

    print(f"Finished {s.name} ({s_idx+1}/{len(scenes)}), elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

# Summary table
print("\\n=== REAL NEURAL SD-1.5 INPAINTING SUMMARY (6-Scene Mean, Turn-135) ===")
for frac in budgets + [1.0]:
    print(f"\\n--- Budget {frac*100:.0f}% ---")
    ms_list = ["full_100"] if frac == 1.0 else methods
    for m in ms_list:
        mr = [r for r in records if r["frac"] == frac and r["method"] == m]
        if not mr: continue
        print(f"  {m:11s} | DC={np.mean([x['dc_cov'] for x in mr]):.4f} | WS-PSNR={np.mean([x['ws_psnr'] for x in mr]):5.2f} | "
              f"WS-SSIM={np.mean([x['ws_ssim'] for x in mr]):.3f} | LPIPS={np.mean([x['lpips'] for x in mr]):.3f} | Void={np.mean([x['void_deg'] for x in mr]):5.1f}deg")

with open("/kaggle/working/out_sopcs/sopcs_neural_results.json", "w") as f:
    json.dump({"records": records, "budgets": budgets, "methods": methods}, f, indent=2)

with zipfile.ZipFile("/kaggle/working/sopcs_kaggle_outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in os.listdir("/kaggle/working/out_sopcs"):
        zf.write(os.path.join("/kaggle/working/out_sopcs", fn), fn)
print("\\nSaved /kaggle/working/sopcs_kaggle_outputs.zip! Total time:", round((time.perf_counter()-t_all)/60, 2), "min")
'''

nb1 = make_nb([
    md("# Avenue D (`SO-PCS` + `DC-Cov`) — Real Neural Diffusion Inpainting Benchmark (Kaggle T4)\n\n"
       "Self-contained GPU experiment evaluating `Random`, `Voxel-3D`, `FPS-3D`, `ERP-Grid`, `FPS-Sph`, `SO-PCS-Fib`, and `SO-PCS-Geo` "
       "using **real pretrained `stable-diffusion-v1-5/stable-diffusion-inpainting` (`fp16`)** and **`LPIPS` (AlexNet)** on 6 diverse 3D scenes "
       "along *Surround*-style Turn-135° trajectories.\n\n"
       "**Settings:** Accelerator = `GPU T4 x2` (or single T4), Internet = `ON`. Runtime: ~5–8 min."),
    code("!pip install -q diffusers transformers accelerate lpips scipy pillow matplotlib"),
    code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)"),
    code("%%writefile /kaggle/working/src/spherical_math.py\n" + spherical_code),
    code("%%writefile /kaggle/working/src/scenes.py\n" + scenes_code),
    code("%%writefile /kaggle/working/src/samplers.py\n" + samplers_code),
    code(SOPCS_EXP_CODE),
])
# Wait: ast.parse above skipped %%writefile only; check our writefile strings don't start cleanly with %:
# Actually code() filters lines starting with % - so writefile cell bodies are parsed cleanly!
p1 = os.path.join(OUT, "sopcs_kaggle_t4.ipynb")
with open(p1, "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1)

# ===========================================================================
# NOTEBOOK 2: PA-3DM + Real SD-1.5 Inpainting + Real Depth Anything V2 Lifting
# ===========================================================================
PA3DM_EXP_CODE = '''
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
print("Using device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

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

# 3. LPIPS (AlexNet)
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
    # Depth Anything predicts relative inverse depth (disparity) -> convert safely
    disp = pred.float().cpu().numpy()
    disp = np.maximum(disp - disp.min(), 1e-4)
    # Robust scale+shift alignment to covered conditioning inverse depths
    if np.sum(cond_mask) >= 30:
        d_ref = np.maximum(cond_dep[cond_mask], 0.3)
        inv_ref = 1.0 / d_ref
        x = disp[cond_mask]
        # Median-centered robust linear fit (less sensitive to outliers!)
        xm, ym = np.median(x), np.median(inv_ref)
        denom = float(np.sum((x - xm) ** 2)) + 1e-8
        a = float(np.clip(np.sum((x - xm) * (inv_ref - ym)) / denom, 1e-4, 10.0))
        b = ym - a * xm
        inv_est = np.clip(a * disp + b, 1.0 / 35.0, 1.0 / 0.30)
        return (1.0 / inv_est).astype(np.float32)
    else:
        inv_norm = disp / (np.percentile(disp, 95) + 1e-6)
        return np.clip(1.0 / np.maximum(inv_norm * 0.45, 0.04), 0.4, 25.0).astype(np.float32)

def build_loop(scene, n_loops=3, fpl=6):
    base = scene.offpath_centers
    idxs = np.linspace(0, len(base) - 1, fpl, endpoint=False).astype(int)
    one = []
    for k, idx in enumerate(idxs):
        pos = base[idx]
        nxt = base[idxs[(k + 1) % fpl]]
        tan = nxt - pos
        tgt = 0.55 * (pos + 2.5 * tan / max(np.linalg.norm(tan), 1e-4)) + 0.45 * scene.anchor_pos
        one.append((look_at_rotation(pos, tgt), pos))
    return one * n_loops

PROMPTS = {
    "MultiRoom": "photorealistic apartment interior with doorway, tiled floor, bookshelf, indoor lights",
    "OfficeLShape": "photorealistic modern office interior with desks, monitors, carpet floor, bright window",
    "LongCorridor": "photorealistic brick hallway corridor with wooden doors and ceiling lights",
}

os.makedirs("/kaggle/working/out_pa3dm", exist_ok=True)
scenes = [s for s in get_all_scenes() if s.name in PROMPTS]
H_sim, W_sim = 128, 256
H_sd, W_sd = 192, 384
fpl = 6
n_loops = 3

records = []
t_all = time.perf_counter()

for s_idx, s in enumerate(scenes):
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
    poses = build_loop(s, n_loops=n_loops, fpl=fpl)
    gt_u = [render_erp(s, R, t, H=H_sim, W=W_sim)[:2] for R, t in poses[:fpl]]
    gt_frames = gt_u * n_loops
    prompt = PROMPTS[s.name]
    vsz = 0.22

    cfgs = {
        "open_loop":       MemoryConfig(mode="open_loop", voxel_size=vsz),
        "kv_w2":           MemoryConfig(mode="kv_cache", kv_window=2, voxel_size=vsz),
        "naive_overwrite": MemoryConfig(mode="naive_overwrite", voxel_size=vsz),
        "naive_kalman":    MemoryConfig(mode="naive_kalman", voxel_size=vsz),
        "pa3dm":           MemoryConfig(mode="pa3dm", voxel_size=vsz, lam_h=0.65, max_surfels=35000),
    }

    p0_holes = None
    qual_store = {}
    for m, cfg in cfgs.items():
        mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfg)
        n_anc0 = mem.n_anchors
        gen_rgbs, gen_deps, dccs, derrs = [], [], [], []
        if m == "open_loop":
            p0_holes = []

        for k, (R, t) in enumerate(poses):
            gt_r, gt_d = gt_frames[k]
            cr, cd, cm, crho, chop = mem.render_erp(R, t, H=H_sim, W=W_sim)
            if m == "open_loop":
                p0_holes.append(~cm)
            # REAL SD-1.5 generation! (Different random seed per step -> real prior variance on holes!)
            g_sd = neural_inpaint(cr, cm, prompt, seed=1000 * s_idx + 17 * k + 3, steps=14, H=H_sd, W=W_sd)
            g_rgb = np.asarray(Image.fromarray(np.clip(g_sd * 255, 0, 255).astype(np.uint8)).resize((W_sim, H_sim), Image.BILINEAR), dtype=np.float32) / 255.0
            # REAL Depth Anything V2 lifting!
            g_dep = neural_lift_depth(g_rgb, cd, cm, H=H_sim, W=W_sim)
            mem.update(k, R, t, g_rgb, g_dep, cm, chop, stride=2, max_depth=35.0)
            gen_rgbs.append(g_rgb); gen_deps.append(g_dep)
            dccs.append(dc_coverage(cm))
            derrs.append(float(np.mean(np.abs(g_dep - gt_d))))

        lc13 = float(np.mean([ws_psnr(gen_rgbs[2 * fpl + i], gen_rgbs[i]) for i in range(fpl)]))
        hlc13 = float(np.mean([ws_psnr(gen_rgbs[2 * fpl + i], gen_rgbs[i], mask=p0_holes[i]) for i in range(fpl)]))
        ssim13 = float(np.mean([ws_ssim(gen_rgbs[2 * fpl + i], gen_rgbs[i]) for i in range(fpl)]))
        lp13 = float(np.mean([compute_lpips(gen_rgbs[2 * fpl + i], gen_rgbs[i]) for i in range(fpl)]))
        gt_l3 = float(np.mean([ws_psnr(gen_rgbs[2 * fpl + i], gt_frames[i][0]) for i in range(fpl)]))
        rec = {
            "scene": s.name, "method": m,
            "lc13_psnr": lc13, "hlc13_psnr": hlc13, "lc13_ssim": ssim13, "lc13_lpips": lp13,
            "gt_l3": gt_l3, "derr_l3": float(np.mean(derrs[2 * fpl:])),
            "dc_l3": float(np.mean(dccs[2 * fpl:])),
            "surfels": len(mem), "anchor_ret_pct": 100.0 * float(np.sum(mem.is_anchor)) / max(1, n_anc0),
        }
        records.append(rec)
        qual_store[m] = (gen_rgbs[3], gen_rgbs[2 * fpl + 3], lc13, rec["derr_l3"])
        print(f"  {s.name:12s} | {m:15s} LC13={lc13:5.2f} hLC13={hlc13:5.2f} LPIPS={lp13:.3f} dErr={rec['derr_l3']:.2f}m DC={rec['dc_l3']:.3f} anc={rec['anchor_ret_pct']:.0f}%", flush=True)

    # Save Visit 1 vs Visit 3 + |V3-V1| heatmap PNG per scene
    order = ["open_loop", "kv_w2", "naive_overwrite", "naive_kalman", "pa3dm"]
    fig, axes = plt.subplots(3, len(order), figsize=(15, 5.2))
    for ci, mk in enumerate(order):
        v1, v3, lc, de = qual_store[mk]
        axes[0, ci].imshow(v1); axes[0, ci].set_title(f"{mk}\\nVisit 1"); axes[0, ci].axis("off")
        axes[1, ci].imshow(v3); axes[1, ci].set_title(f"Visit 3 (dErr={de:.2f}m)"); axes[1, ci].axis("off")
        diff = np.mean(np.abs(v3 - v1), axis=2)
        axes[2, ci].imshow(diff, cmap="inferno", vmin=0, vmax=0.35); axes[2, ci].set_title(f"|V3-V1| LC={lc:.2f}dB"); axes[2, ci].axis("off")
    fig.tight_layout()
    fig.savefig(f"/kaggle/working/out_pa3dm/qual_pa3dm_{s.name}.png", dpi=180)
    plt.close(fig)

print("\\n=== REAL NEURAL CLOSED-LOOP PA-3DM SUMMARY (3-Scene Mean) ===")
for m in ["open_loop", "kv_w2", "naive_overwrite", "naive_kalman", "pa3dm"]:
    mr = [r for r in records if r["method"] == m]
    print(f"  {m:15s} | LC13={np.mean([x['lc13_psnr'] for x in mr]):5.2f} | hLC13={np.mean([x['hlc13_psnr'] for x in mr]):5.2f} | "
          f"SSIM={np.mean([x['lc13_ssim'] for x in mr]):.3f} | LPIPS={np.mean([x['lc13_lpips'] for x in mr]):.3f} | "
          f"dErr={np.mean([x['derr_l3'] for x in mr]):.2f}m | DC={np.mean([x['dc_l3'] for x in mr]):.3f}")

with open("/kaggle/working/out_pa3dm/pa3dm_neural_results.json", "w") as f:
    json.dump({"records": records}, f, indent=2)

with zipfile.ZipFile("/kaggle/working/pa3dm_kaggle_outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in os.listdir("/kaggle/working/out_pa3dm"):
        zf.write(os.path.join("/kaggle/working/out_pa3dm", fn), fn)
print("\\nSaved /kaggle/working/pa3dm_kaggle_outputs.zip! Total time:", round((time.perf_counter()-t_all)/60, 2), "min")
'''

nb2 = make_nb([
    md("# Avenue B (`PA-3DM`) — Real Neural Closed-Loop 3D Memory Benchmark (Kaggle T4)\n\n"
       "Self-contained GPU experiment replacing the analytical simulator with **real pretrained `stable-diffusion-v1-5/stable-diffusion-inpainting` (`fp16`)**, "
       "**real pretrained `depth-anything/Depth-Anything-V2-Small-hf` lifting**, and **`LPIPS` (AlexNet)** across 3 occluded multi-room scenes (3 loops × 6 poses = 18 steps).\n\n"
       "**Settings:** Accelerator = `GPU T4 x2` (or single T4), Internet = `ON`. Runtime: ~7–10 min."),
    code("!pip install -q diffusers transformers accelerate lpips scipy pillow matplotlib"),
    code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)"),
    code("%%writefile /kaggle/working/src/spherical_math.py\n" + spherical_code),
    code("%%writefile /kaggle/working/src/scenes.py\n" + scenes_code),
    code("%%writefile /kaggle/working/src/memory_engine.py\n" + memory_code),
    code(PA3DM_EXP_CODE),
])
p2 = os.path.join(OUT, "pa3dm_kaggle_t4.ipynb")
with open(p2, "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1)

print("Built and AST-verified:")
print(" ", p1, os.path.getsize(p1) // 1024, "KB")
print(" ", p2, os.path.getsize(p2) // 1024, "KB")
