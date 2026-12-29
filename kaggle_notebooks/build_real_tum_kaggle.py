"""Build self-contained Kaggle T4 notebook validating BOTH SO-PCS and PA-3DM on REAL TUM RGB-D indoor datasets.

Uses three classic, ungated, real-sensor Kinect indoor sequences with MoCap ground-truth 6-DoF poses:
  1. fr1/room                  (746 MB)
  2. fr2/desk                  (1.8 GB)
  3. fr3/long_office_household (1.4 GB)

Downloaded directly to /tmp/tum (never filling /kaggle/working!).
Runs real pretrained:
  - stable-diffusion-v1-5/stable-diffusion-inpainting (fp16)
  - depth-anything/Depth-Anything-V2-Small-hf
  - AlexNet LPIPS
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
samplers_code = read_src(os.path.join(OUT, "..", "so-pcs", "src", "samplers.py"))
memory_code = read_src(os.path.join(OUT, "..", "pa-3dm", "src", "memory_engine.py"))

# Fix render_erp rho >= 0.08 filtering order inside the notebook copy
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
assert old_block in memory_code and old_after in memory_code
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
import json, math, os, subprocess, sys, tarfile, time, zipfile
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
import lpips
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import matplotlib.pyplot as plt

sys.path.insert(0, "/kaggle/working/src")
from samplers import SAMPLERS
from memory_engine import MemoryConfig, ProvenanceMemory3D
from spherical_math import (
    dc_coverage, ws_psnr, ws_ssim, psnr,
    pull_push_fill_erp, splat_point_cloud_cubemap_to_erp,
    fibonacci_sphere, max_void_angle_deg,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

# -----------------------------------------------------------------------
# 1. Download & parse real TUM RGB-D sequences into /tmp/tum
# -----------------------------------------------------------------------
TUM_ROOT = "/tmp/tum"
os.makedirs(TUM_ROOT, exist_ok=True)
DATASETS = [
    {
        "name": "fr1_room",
        "dir": "rgbd_dataset_freiburg1_room",
        "url": "https://vision.in.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz",
        "K": (517.3, 516.5, 318.6, 255.3),
        "prompt": "photorealistic cluttered indoor office room, desks, computer monitors, chairs, natural lighting",
    },
    {
        "name": "fr2_desk",
        "dir": "rgbd_dataset_freiburg2_desk",
        "url": "https://vision.in.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz",
        "K": (520.9, 521.0, 325.1, 249.7),
        "prompt": "photorealistic indoor laboratory desk scene, computer monitors, books, teddy bear, wooden desk",
    },
    {
        "name": "fr3_office",
        "dir": "rgbd_dataset_freiburg3_long_office_household",
        "url": "https://vision.in.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz",
        "K": (535.4, 539.2, 320.1, 247.6),
        "prompt": "photorealistic modern indoor office and household room, wooden table, chairs, shelves, daylight",
    },
]

def read_tum_list(path):
    items = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            items.append((float(parts[0]), parts[1:]))
    return items

def load_associated_frames(seq_dir, max_dt=0.03):
    rgb_list = read_tum_list(os.path.join(seq_dir, "rgb.txt"))
    dep_list = read_tum_list(os.path.join(seq_dir, "depth.txt"))
    gt_list  = read_tum_list(os.path.join(seq_dir, "groundtruth.txt"))
    dep_ts = np.array([x[0] for x in dep_list])
    gt_ts  = np.array([x[0] for x in gt_list])

    frames = []
    for ts, r_parts in rgb_list:
        di = int(np.argmin(np.abs(dep_ts - ts)))
        gi = int(np.argmin(np.abs(gt_ts - ts)))
        if abs(dep_ts[di] - ts) > max_dt or abs(gt_ts[gi] - ts) > max_dt:
            continue
        tx, ty, tz, qx, qy, qz, qw = [float(v) for v in gt_list[gi][1]]
        R_cv = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_cv = np.array([tx, ty, tz], dtype=np.float64)
        # Convert OpenCV (+X right, +Y down, +Z forward) -> OpenGL (+X right, +Y up, -Z forward)
        S = np.diag([1.0, -1.0, -1.0])
        R_gl = R_cv @ S
        frames.append({
            "ts": ts,
            "rgb_path": os.path.join(seq_dir, r_parts[0]),
            "dep_path": os.path.join(seq_dir, dep_list[di][1][0]),
            "R_cv": R_cv, "R_gl": R_gl, "t": t_cv,
        })
    return frames

for ds in DATASETS:
    seq_dir = os.path.join(TUM_ROOT, ds["dir"])
    if not os.path.isdir(seq_dir):
        tgz = os.path.join(TUM_ROOT, ds["dir"] + ".tgz")
        print(f"Downloading {ds['name']}...", flush=True)
        subprocess.run(["curl", "-sSL", "-o", tgz, ds["url"]], check=True)
        print(f"Extracting {ds['name']} ({os.path.getsize(tgz)/(1024*1024):.1f} MB)...", flush=True)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(TUM_ROOT)
        os.remove(tgz)
    ds["frames"] = load_associated_frames(seq_dir)
    print(f"Loaded {ds['name']}: {len(ds['frames'])} synchronized real RGB-D frames", flush=True)

# -----------------------------------------------------------------------
# 2. Load real pretrained neural models (SD-1.5, DA2-Small, LPIPS)
# -----------------------------------------------------------------------
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.set_progress_bar_config(disable=True)

d_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
d_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
loss_fn_lpips = lpips.LPIPS(net="alex").to(device).eval()

def compute_lpips(img_a, img_b):
    ta = torch.from_numpy(img_a).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    tb = torch.from_numpy(img_b).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2.0 - 1.0
    with torch.no_grad():
        return float(loss_fn_lpips(ta, tb).item())

def load_rgbd(frame, target_w=384, target_h=288):
    rgb = np.asarray(Image.open(frame["rgb_path"]).convert("RGB"), dtype=np.float32) / 255.0
    dep = np.asarray(Image.open(frame["dep_path"]), dtype=np.float32) / 5000.0
    if rgb.shape[1] != target_w or rgb.shape[0] != target_h:
        rgb = np.asarray(Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((target_w, target_h), Image.BILINEAR), dtype=np.float32) / 255.0
        dep = np.asarray(Image.fromarray(dep).resize((target_w, target_h), Image.NEAREST), dtype=np.float32)
    return rgb, dep

def unproject_rgbd(frame, K_orig, stride=4, min_d=0.35, max_d=5.5):
    rgb_full = np.asarray(Image.open(frame["rgb_path"]).convert("RGB"), dtype=np.float32) / 255.0
    dep_full = np.asarray(Image.open(frame["dep_path"]), dtype=np.float32) / 5000.0
    H, W = dep_full.shape
    fx, fy, cx, cy = K_orig
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    uu, vv = np.meshgrid(xs, ys)
    z = dep_full[np.ix_(ys, xs)]
    c = rgb_full[np.ix_(ys, xs)]
    valid = (z > min_d) & (z < max_d)
    if not np.any(valid):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0,), np.float32)
    zv = z[valid]; uv = uu[valid]; vv = vv[valid]; cv = c[valid]
    xc = (uv - cx) * zv / fx
    yc = (vv - cy) * zv / fy
    pc = np.stack([xc, yc, zv], axis=1)
    xw = pc @ frame["R_cv"].T + frame["t"][None, :]
    # Simple depth reliability proxy (real Kinect noise grows with z^2!)
    conf = np.clip(1.0 / (1.0 + 0.15 * (zv ** 2)), 0.1, 1.0).astype(np.float32)
    return xw.astype(np.float32), cv.astype(np.float32), conf

def splat_perspective(xyz, rgb, frame, K_orig, out_h=288, out_w=384, rad=1):
    fx, fy, cx, cy = K_orig
    sx, sy = out_w / 640.0, out_h / 480.0
    fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
    pc = (xyz.astype(np.float64) - frame["t"][None, :]) @ frame["R_cv"]
    z = pc[:, 2]
    v = z > 0.25
    pc, rgb = pc[v], rgb[v]
    if len(pc) == 0:
        return np.zeros((out_h, out_w, 3), np.float32), np.zeros((out_h, out_w), np.float32), np.zeros((out_h, out_w), bool)
    u = np.round(fx * pc[:, 0] / pc[:, 2] + cx).astype(np.int32)
    w = np.round(fy * pc[:, 1] / pc[:, 2] + cy).astype(np.int32)
    inb = (u >= 0) & (u < out_w) & (w >= 0) & (w < out_h)
    u, w, z, rgb = u[inb], w[inb], pc[inb, 2].astype(np.float32), rgb[inb]
    order = np.argsort(z)[::-1]
    u, w, z, rgb = u[order], w[order], z[order], rgb[order]
    out_c = np.zeros((out_h, out_w, 3), np.float32)
    out_d = np.zeros((out_h, out_w), np.float32)
    out_m = np.zeros((out_h, out_w), bool)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if dy*dy + dx*dx > rad*rad + (1 if rad == 1 else 0): continue
            yy = np.clip(w + dy, 0, out_h - 1)
            xx = np.clip(u + dx, 0, out_w - 1)
            out_c[yy, xx] = rgb
            out_d[yy, xx] = z
            out_m[yy, xx] = True
    return out_c, out_d, out_m

def sd_inpaint_persp(cond_rgb, valid_mask, prompt, seed=0, steps=16, strength=0.90):
    H, W = valid_mask.shape
    init_rgb = pull_push_fill_erp(cond_rgb, valid_mask, levels=5)
    img_pil = Image.fromarray(np.clip(init_rgb * 255, 0, 255).astype(np.uint8))
    msk_pil = Image.fromarray((~valid_mask).astype(np.uint8) * 255)
    gen = torch.Generator(device=device).manual_seed(seed)
    res = pipe(
        prompt=prompt, image=img_pil, mask_image=msk_pil,
        height=H, width=W, num_inference_steps=steps, guidance_scale=5.5, strength=strength, generator=gen,
    ).images[0]
    arr = np.asarray(res, dtype=np.float32) / 255.0
    return np.where(valid_mask[..., None], cond_rgb, arr)

def lift_depth_da2(gen_rgb, cond_dep, cond_mask, out_h=288, out_w=384):
    pil = Image.fromarray(np.clip(gen_rgb * 255, 0, 255).astype(np.uint8))
    inp = d_proc(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        pred = d_model(**inp).predicted_depth
        pred = F.interpolate(pred.unsqueeze(1), size=(out_h, out_w), mode="bicubic", align_corners=False)[0, 0]
    disp = pred.float().cpu().numpy()
    disp = np.maximum(disp - disp.min(), 1e-4)
    if np.sum(cond_mask) >= 40:
        d_ref = np.maximum(cond_dep[cond_mask], 0.35)
        inv_ref = 1.0 / d_ref
        x = disp[cond_mask]
        xm, ym = np.median(x), np.median(inv_ref)
        denom = float(np.sum((x - xm) ** 2)) + 1e-8
        a = float(np.clip(np.sum((x - xm) * (inv_ref - ym)) / denom, 1e-4, 10.0))
        b = ym - a * xm
        inv_est = np.clip(a * disp + b, 1.0 / 8.0, 1.0 / 0.30)
        return (1.0 / inv_est).astype(np.float32)
    inv_norm = disp / (np.percentile(disp, 95) + 1e-6)
    return np.clip(1.0 / np.maximum(inv_norm * 0.6, 0.12), 0.4, 7.0).astype(np.float32)

os.makedirs("/kaggle/working/out_tum", exist_ok=True)
t_all = time.perf_counter()
eval_fib = fibonacci_sphere(1024)

# =======================================================================
# BENCHMARK 1: SO-PCS on REAL TUM RGB-D Multi-View Point Clouds + SD-1.5
# =======================================================================
print("\\n=== REAL TUM RGB-D BENCHMARK 1: SO-PCS + SD-1.5 INPAINTING ===", flush=True)
sopcs_records = []
methods_s = ["random", "voxel_3d", "fps_3d", "erp_grid", "fps_sph", "sopcs_fib", "sopcs_geo"]
method_map = {**SAMPLERS, "sopcs_geo": SAMPLERS["sopcs_hybrid"]}
budgets = [0.02, 0.05, 0.10, 0.20]
OH, OW = 288, 384

for s_idx, ds in enumerate(DATASETS):
    fr = ds["frames"]
    n = len(fr)
    in_idxs  = [int(n * f) for f in (0.02, 0.25, 0.50, 0.75)]
    tgt_idxs = [int(n * f) for f in (0.12, 0.37, 0.62, 0.87)]
    xs, cs, ws = [], [], []
    for ii in in_idxs:
        x, c, w = unproject_rgbd(fr[ii], ds["K"], stride=5)
        xs.append(x); cs.append(c); ws.append(w)
    pc_xyz = np.concatenate(xs, axis=0)
    pc_rgb = np.concatenate(cs, axis=0)
    pc_cnf = np.concatenate(ws, axis=0)
    poses_gl = [(fr[ti]["R_gl"], fr[ti]["t"]) for ti in tgt_idxs]
    mean_pos = np.mean([fr[ti]["t"] for ti in tgt_idxs], axis=0)
    print(f"  {ds['name']}: real point cloud N={len(pc_xyz)}", flush=True)

    # Full 100% reference
    for k_t, ti in enumerate(tgt_idxs):
        gt_rgb, gt_dep = load_rgbd(fr[ti], target_w=OW, target_h=OH)
        _, _, m_erp = splat_point_cloud_cubemap_to_erp(pc_xyz, pc_rgb, fr[ti]["R_gl"], fr[ti]["t"], H=128, W=256, face_size=96, splat_radius_px=1)
        cr, cd, cm = splat_perspective(pc_xyz, pc_rgb, fr[ti], ds["K"], out_h=OH, out_w=OW, rad=1)
        gen = sd_inpaint_persp(cr, cm, ds["prompt"], seed=100*s_idx + k_t, steps=14)
        sopcs_records.append({
            "scene": ds["name"], "method": "full_100", "frac": 1.0, "tgt": k_t,
            "dc_cov": float(dc_coverage(m_erp)), "void_deg": float(max_void_angle_deg(pc_xyz, fr[ti]["t"], eval_fib)),
            "persp_cov": float(np.mean(cm)), "psnr": float(psnr(gen, gt_rgb)),
            "ssim": float(ws_ssim(gen, gt_rgb)), "lpips": float(compute_lpips(gen, gt_rgb)),
        })

    for frac in budgets:
        B = max(80, int(round(frac * len(pc_xyz))))
        qual_row = {}
        for m in methods_s:
            idx = method_map[m](pc_xyz, pc_cnf, B, mean_pos, seed=s_idx, poses=poses_gl)
            for k_t, ti in enumerate(tgt_idxs):
                gt_rgb, gt_dep = load_rgbd(fr[ti], target_w=OW, target_h=OH)
                _, _, m_erp = splat_point_cloud_cubemap_to_erp(pc_xyz[idx], pc_rgb[idx], fr[ti]["R_gl"], fr[ti]["t"], H=128, W=256, face_size=96, splat_radius_px=1)
                cr, cd, cm = splat_perspective(pc_xyz[idx], pc_rgb[idx], fr[ti], ds["K"], out_h=OH, out_w=OW, rad=1)
                gen = sd_inpaint_persp(cr, cm, ds["prompt"], seed=100*s_idx + k_t, steps=14)
                rec = {
                    "scene": ds["name"], "method": m, "frac": frac, "tgt": k_t,
                    "dc_cov": float(dc_coverage(m_erp)),
                    "void_deg": float(max_void_angle_deg(pc_xyz[idx], fr[ti]["t"], eval_fib)),
                    "persp_cov": float(np.mean(cm)),
                    "psnr": float(psnr(gen, gt_rgb)),
                    "ssim": float(ws_ssim(gen, gt_rgb)),
                    "lpips": float(compute_lpips(gen, gt_rgb)),
                }
                sopcs_records.append(rec)
                if frac == 0.05 and k_t == 0:
                    qual_row[m] = (gt_rgb, cr, gen, rec["dc_cov"], rec["psnr"], rec["lpips"])
        if qual_row:
            show = ["random", "fps_3d", "erp_grid", "sopcs_fib", "sopcs_geo"]
            fig, axes = plt.subplots(2, len(show) + 1, figsize=(15, 4.8))
            gt0 = qual_row["random"][0]
            axes[0, 0].imshow(gt0); axes[0, 0].set_title(f"{ds['name']}\\nReal Photo GT"); axes[0, 0].axis("off")
            axes[1, 0].imshow(gt0); axes[1, 0].set_title("Target View"); axes[1, 0].axis("off")
            for ci, mk in enumerate(show, start=1):
                _, c_img, g_img, dc, wp, lp = qual_row[mk]
                axes[0, ci].imshow(c_img); axes[0, ci].set_title(f"{mk} (5%)\\nDC={dc:.3f}"); axes[0, ci].axis("off")
                axes[1, ci].imshow(g_img); axes[1, ci].set_title(f"SD-1.5\\nPSNR={wp:.2f} LPIPS={lp:.3f}"); axes[1, ci].axis("off")
            fig.tight_layout()
            fig.savefig(f"/kaggle/working/out_tum/qual_sopcs_tum_{ds['name']}_5pct.png", dpi=170)
            plt.close(fig)
    print(f"  Done SO-PCS TUM {ds['name']}, elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

# =======================================================================
# BENCHMARK 2: PA-3DM on REAL TUM RGB-D Closed-Loop Sequences (fr1, fr2, fr3)
# =======================================================================
print("\\n=== REAL TUM RGB-D BENCHMARK 2: PA-3DM CLOSED-LOOP ===", flush=True)
pa3dm_records = []
methods_p = ["open_loop", "kv_w2", "kv_w5", "naive_overwrite", "naive_kalman", "pa3dm", "pa3dm_cap8k", "fifo_cap8k"]
SH, SW = 128, 256
vsz_tum = 0.08  # Real rooms are ~3-6 m across -> 8 cm voxels!

for s_idx, ds in enumerate(DATASETS):
    fr = ds["frames"]
    n = len(fr)
    # Seed P0 from 2 real Kinect frames (0 and ~45%) -> grounded real h=0 anchors!
    x0, c0, w0 = unproject_rgbd(fr[0], ds["K"], stride=5)
    x1, c1, w1 = unproject_rgbd(fr[int(n*0.45)], ds["K"], stride=5)
    p0_x = np.concatenate([x0, x1], axis=0)
    p0_c = np.concatenate([c0, c1], axis=0)
    p0_w = np.concatenate([w0, w1], axis=0)

    # 12 real sequential frames sweeping around the room + 2 real loop-closure revisit frames near start!
    seq_idxs = [int(n * f) for f in np.linspace(0.05, 0.90, 12)] + [int(n * 0.06), int(n * 0.12)]
    seq = [fr[i] for i in seq_idxs]

    cfgs = {
        "open_loop":       MemoryConfig(mode="open_loop", voxel_size=vsz_tum, carve_margin=0.20),
        "kv_w2":           MemoryConfig(mode="kv_cache", kv_window=2, voxel_size=vsz_tum),
        "kv_w5":           MemoryConfig(mode="kv_cache", kv_window=5, voxel_size=vsz_tum),
        "naive_overwrite": MemoryConfig(mode="naive_overwrite", voxel_size=vsz_tum),
        "naive_kalman":    MemoryConfig(mode="naive_kalman", voxel_size=vsz_tum),
        "pa3dm":           MemoryConfig(mode="pa3dm", voxel_size=vsz_tum, lam_h=0.65, carve_margin=0.20, max_surfels=40000),
        "pa3dm_cap8k":     MemoryConfig(mode="pa3dm", voxel_size=vsz_tum, lam_h=0.65, carve_margin=0.20, max_surfels=8000, eviction="pa3dm", protect_anchors=True),
        "fifo_cap8k":      MemoryConfig(mode="pa3dm", voxel_size=vsz_tum, lam_h=0.65, carve_margin=0.20, max_surfels=8000, eviction="fifo", protect_anchors=False),
    }

    qual_p = {}
    for m, cfg in cfgs.items():
        mem = ProvenanceMemory3D(p0_x, p0_c, p0_w, cfg)
        n_anc0 = mem.n_anchors
        eval_ps, eval_ss, eval_lp, eval_de, eval_dc = [], [], [], [], []

        for k, f_item in enumerate(seq):
            # Render 360 memory ERP for update / coverage, AND project memory into real perspective camera for SD-1.5!
            cr_erp, cd_erp, cm_erp, _, chop_erp = mem.render_erp(f_item["R_gl"], f_item["t"], H=SH, W=SW, max_depth=8.0)
            # Filter reliable surfels in perspective render for pa3dm
            if cfg.mode == "kv_cache":
                px_list, pc_list = [mem.xyz], [mem.rgb]
                if mem.kv_sink is not None: px_list.append(mem.kv_sink[0]); pc_list.append(mem.kv_sink[1])
                for rx, rc, _ in mem.kv_recent: px_list.append(rx); pc_list.append(rc)
                mx, mc = np.concatenate(px_list, 0), np.concatenate(pc_list, 0)
            elif cfg.mode == "pa3dm":
                keep = mem.is_anchor | (mem.rho >= 0.08)
                mx, mc = mem.xyz[keep], mem.rgb[keep]
            else:
                mx, mc = mem.xyz, mem.rgb

            cr_p, cd_p, cm_p = splat_perspective(mx, mc, f_item, ds["K"], out_h=OH, out_w=OW, rad=1)
            gt_rgb, gt_dep = load_rgbd(f_item, target_w=OW, target_h=OH)
            gen_rgb = sd_inpaint_persp(cr_p, cm_p, ds["prompt"], seed=3000*s_idx + 13*k + 1, steps=12, strength=0.88)
            gen_dep = lift_depth_da2(gen_rgb, cd_p, cm_p, out_h=OH, out_w=OW)

            # Lift the real-camera generated pixels into world 3D points and feed into memory via ERP rasterized depth!
            if cfg.mode != "open_loop" and k < len(seq) - 2:
                # Directly update memory from lifted perspective frame packed as a synthetic ERP view or unproject back:
                fx, fy, cx, cy = [v * (OW / 640.0 if i in (0,2) else OH / 480.0) for i, v in enumerate(ds["K"])]
                ys = np.arange(0, OH, 6); xs = np.arange(0, OW, 6)
                uu, vv = np.meshgrid(xs, ys)
                zv = gen_dep[np.ix_(ys, xs)]; cv = gen_rgb[np.ix_(ys, xs)]
                pc_l = np.stack([(uu - cx) * zv / fx, (vv - cy) * zv / fy, zv], axis=-1).reshape(-1, 3)
                xw_l = pc_l @ f_item["R_cv"].T + f_item["t"][None, :]
                cl_l = cv.reshape(-1, 3)
                # Rasterize lifted points into SH x SW ERP depth/rgb grids for mem.update()
                Xc = (xw_l.astype(np.float64) - f_item["t"][None, :]) @ f_item["R_gl"]
                rr_n = np.linalg.norm(Xc, axis=1)
                vv_r = (rr_n > 0.3) & (rr_n < 7.0)
                g_e_rgb = pull_push_fill_erp(cr_erp, cm_erp, levels=4)
                g_e_dep = np.where(cm_erp, cd_erp, 2.5).astype(np.float32)
                if np.any(vv_r):
                    u_v = Xc[vv_r] / rr_n[vv_r, None]
                    phi = np.arcsin(np.clip(u_v[:, 1], -1.0, 1.0))
                    lam = np.arctan2(u_v[:, 0], -u_v[:, 2])
                    ri = np.clip(np.round((0.5*math.pi - phi)*(SH/math.pi) - 0.5).astype(np.int32), 0, SH-1)
                    ci = np.round((lam + math.pi)*(SW/(2.0*math.pi)) - 0.5).astype(np.int32) % SW
                    g_e_rgb[ri, ci] = cl_l[vv_r]
                    g_e_dep[ri, ci] = rr_n[vv_r].astype(np.float32)
                mem.update(k, f_item["R_gl"], f_item["t"], g_e_rgb, g_e_dep, cm_erp, chop_erp, stride=2, max_depth=8.0)

            if k >= len(seq) - 2:  # Held-out real loop-closure frames!
                valid_d = (gt_dep > 0.35) & (gt_dep < 5.5)
                de = float(np.mean(np.abs(gen_dep[valid_d] - gt_dep[valid_d]))) if np.any(valid_d) else 0.0
                eval_ps.append(float(psnr(gen_rgb, gt_rgb)))
                eval_ss.append(float(ws_ssim(gen_rgb, gt_rgb)))
                eval_lp.append(float(compute_lpips(gen_rgb, gt_rgb)))
                eval_de.append(de)
                eval_dc.append(float(np.mean(cm_p)))
                if k == len(seq) - 2:
                    qual_p[m] = (gt_rgb, gen_rgb, eval_ps[-1], eval_lp[-1], de, 100.0 * float(np.sum(mem.is_anchor)) / max(1, n_anc0))

        anc_ret = 100.0 * float(np.sum(mem.is_anchor)) / max(1, n_anc0)
        rec = {
            "scene": ds["name"], "method": m,
            "psnr": float(np.mean(eval_ps)), "ssim": float(np.mean(eval_ss)),
            "lpips": float(np.mean(eval_lp)), "depth_mae": float(np.mean(eval_de)),
            "persp_cov": float(np.mean(eval_dc)), "surfels": len(mem), "anchor_ret_pct": anc_ret,
        }
        pa3dm_records.append(rec)
        print(f"  [TUM {ds['name']:10s}] {m:15s} PSNR={rec['psnr']:5.2f} SSIM={rec['ssim']:.3f} LPIPS={rec['lpips']:.3f} dMAE={rec['depth_mae']:.2f}m cov={rec['persp_cov']:.3f} anc={anc_ret:.1f}%", flush=True)

    show_p = ["open_loop", "kv_w2", "naive_overwrite", "pa3dm", "fifo_cap8k", "pa3dm_cap8k"]
    fig, axes = plt.subplots(2, len(show_p) + 1, figsize=(16, 4.8))
    gt_p = qual_p["pa3dm"][0]
    axes[0, 0].imshow(gt_p); axes[0, 0].set_title(f"{ds['name']}\\nReal Kinect GT"); axes[0, 0].axis("off")
    axes[1, 0].imshow(gt_p); axes[1, 0].set_title("Revisit Target"); axes[1, 0].axis("off")
    for ci, mk in enumerate(show_p, start=1):
        gt_i, g_i, ps, lp, de, anc = qual_p[mk]
        axes[0, ci].imshow(g_i); axes[0, ci].set_title(f"{mk}\\nanc={anc:.0f}% cov"); axes[0, ci].axis("off")
        diff = np.mean(np.abs(g_i - gt_i), axis=2)
        axes[1, ci].imshow(diff, cmap="inferno", vmin=0, vmax=0.4); axes[1, ci].set_title(f"PSNR={ps:.2f} LPIPS={lp:.3f}\\ndMAE={de:.2f}m"); axes[1, ci].axis("off")
    fig.tight_layout()
    fig.savefig(f"/kaggle/working/out_tum/qual_pa3dm_tum_{ds['name']}.png", dpi=170)
    plt.close(fig)

# -----------------------------------------------------------------------
# 3. Print summaries & save archive
# -----------------------------------------------------------------------
print("\\n=== REAL TUM RGB-D SUMMARY 1: SO-PCS (3-Scene Mean) ===")
for frac in budgets + [1.0]:
    print(f"\\n--- Budget {frac*100:.0f}% ---")
    for m in (["full_100"] if frac == 1.0 else methods_s):
        r = [x for x in sopcs_records if x["frac"] == frac and x["method"] == m]
        print(f"  {m:11s} | DC={np.mean([x['dc_cov'] for x in r]):.4f} | Void={np.mean([x['void_deg'] for x in r]):5.1f}deg | "
              f"Pcov={np.mean([x['persp_cov'] for x in r]):.3f} | PSNR={np.mean([x['psnr'] for x in r]):5.2f} | "
              f"SSIM={np.mean([x['ssim'] for x in r]):.3f} | LPIPS={np.mean([x['lpips'] for x in r]):.3f}")

print("\\n=== REAL TUM RGB-D SUMMARY 2: PA-3DM (3-Scene Mean, Real Loop Closure) ===")
for m in methods_p:
    r = [x for x in pa3dm_records if x["method"] == m]
    print(f"  {m:15s} | PSNR={np.mean([x['psnr'] for x in r]):5.2f} | SSIM={np.mean([x['ssim'] for x in r]):.3f} | "
          f"LPIPS={np.mean([x['lpips'] for x in r]):.3f} | dMAE={np.mean([x['depth_mae'] for x in r]):.2f}m | "
          f"Pcov={np.mean([x['persp_cov'] for x in r]):.3f} | Anc={np.mean([x['anchor_ret_pct'] for x in r]):5.1f}%")

with open("/kaggle/working/out_tum/tum_rgbd_results.json", "w") as f:
    json.dump({"sopcs_records": sopcs_records, "pa3dm_records": pa3dm_records, "budgets": budgets}, f, indent=2)

with zipfile.ZipFile("/kaggle/working/tum_rgbd_outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in sorted(os.listdir("/kaggle/working/out_tum")):
        zf.write(os.path.join("/kaggle/working/out_tum", fn), fn)

print("\\nSaved /kaggle/working/tum_rgbd_outputs.zip! Total time:", round((time.perf_counter()-t_all)/60, 2), "min", flush=True)
'''

nb = make_nb([
    md("# Real-Sensor TUM RGB-D Validation (`SO-PCS` + `PA-3DM` on Kaggle T4)\n\n"
       "Validates **both** manuscripts on three real-world Kinect RGB-D indoor datasets with MoCap 6-DoF ground-truth poses "
       "(`fr1/room`, `fr2/desk`, `fr3/long_office_household`), real pretrained **`SD-1.5 Inpainting` (`fp16`)**, "
       "**`Depth Anything V2 Small`**, and **AlexNet `LPIPS`**.\n\n"
       "**Settings:** Accelerator = `GPU T4 x2`, Internet = `ON`. Est. runtime: ~10–14 min."),
    code("!pip install -q diffusers transformers accelerate lpips scipy pillow matplotlib"),
    code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)"),
    code("%%writefile /kaggle/working/src/spherical_math.py\n" + spherical_code),
    code("%%writefile /kaggle/working/src/samplers.py\n" + samplers_code),
    code("%%writefile /kaggle/working/src/memory_engine.py\n" + memory_code_fixed),
    code(EXP_CODE),
])

out_path = os.path.join(OUT, "real_tum_rgbd_kaggle_t4.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Built and AST-verified:", out_path, os.path.getsize(out_path) // 1024, "KB")
