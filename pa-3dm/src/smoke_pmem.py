import sys, time
import numpy as np
sys.path.insert(0, r"d:\AntiGravity\surround_pmem\src")
sys.path.insert(0, r"d:\AntiGravity\surround_sopcs\src")

from scenes import get_all_scenes, build_sparse_view_point_cloud, render_erp
from spherical_math import dc_coverage, ws_psnr, ws_ssim
from memory_engine import MemoryConfig, ProvenanceMemory3D
from simulator import SimNoiseConfig, synthesize_chunk, build_multiloop_trajectory

s = get_all_scenes()[1]  # MultiRoom
pc = build_sparse_view_point_cloud(s, s.input_views, img_size=80, hfov_deg=90.0)
poses, loop_ids = build_multiloop_trajectory(s, n_loops=3, frames_per_loop=12)
H, W = 96, 192
gt_frames = [render_erp(s, R, t, H=H, W=W)[:2] for R, t in poses]
ncfg = SimNoiseConfig(sigma_hall_rgb=0.20, sigma_hall_dep=0.45, sigma_enc_rgb=0.015,
                      bias_rgb=0.012, bias_dep=0.035, sigma_lift_dep=0.04, outlier_frac=0.03)

configs = {
    "open_loop":       MemoryConfig(mode="open_loop", voxel_size=0.22),
    "kv_w2":           MemoryConfig(mode="kv_cache", kv_window=2, voxel_size=0.22),
    "kv_w5":           MemoryConfig(mode="kv_cache", kv_window=5, voxel_size=0.22),
    "naive_overwrite": MemoryConfig(mode="naive_overwrite", voxel_size=0.22),
    "naive_ema":       MemoryConfig(mode="naive_ema", ema_alpha=0.35, voxel_size=0.22),
    "naive_kalman":    MemoryConfig(mode="naive_kalman", voxel_size=0.22),
    "pa3dm":           MemoryConfig(mode="pa3dm", voxel_size=0.22, lam_h=0.65),
}

print(f"MultiRoom 3-loop x 12 frames = 36 steps, initial N={len(pc['xyz'])}:")
for name, cfg in configs.items():
    t0 = time.perf_counter()
    mem = ProvenanceMemory3D(pc["xyz"], pc["rgb"], pc["conf"], cfg)
    gen_rgbs, gen_deps, dccs, d_errs, gt_psnrs, hole_msks = [], [], [], [], [], []
    # Also compute initial open-loop hole masks once for fair subset eval
    if name == "open_loop":
        p0_holes = []
    for k, (R, t) in enumerate(poses):
        gt_r, gt_d = gt_frames[k]
        cr, cd, cm, crho, chop = mem.render_erp(R, t, H=H, W=W)
        if name == "open_loop":
            p0_holes.append(~cm)
        gr, gd = synthesize_chunk(gt_r, gt_d, cr, cd, cm, ncfg, seed=1000 + k,
                                  scene_is_outdoor=s.is_outdoor, cond_rho=crho)
        mem.update(k, R, t, gr, gd, cm, chop, stride=2)
        gen_rgbs.append(gr); gen_deps.append(gd)
        dccs.append(dc_coverage(cm))
        gt_psnrs.append(ws_psnr(gr, gt_r))
        d_errs.append(float(np.mean(np.abs(gd - gt_d))))

    # Loop-closure consistency: Visit 2 (12..23) and Visit 3 (24..35) vs Visit 1 (0..11)
    lc12 = np.mean([ws_psnr(gen_rgbs[12 + i], gen_rgbs[i]) for i in range(12)])
    lc13 = np.mean([ws_psnr(gen_rgbs[24 + i], gen_rgbs[i]) for i in range(12)])
    hlc13 = np.mean([ws_psnr(gen_rgbs[24 + i], gen_rgbs[i], mask=p0_holes[i]) for i in range(12)])
    gt_l1 = np.mean(gt_psnrs[:12])
    gt_l3 = np.mean(gt_psnrs[24:])
    de_l3 = np.mean(d_errs[24:])
    dc_l3 = np.mean(dccs[24:])
    dt = 1000 * (time.perf_counter() - t0)
    print(f"  {name:16s} | LC(1,3)={lc13:5.2f} hLC={hlc13:5.2f} | GT-L1={gt_l1:5.2f} GT-L3={gt_l3:5.2f} (d={gt_l3-gt_l1:+.2f}) | dErr={de_l3:.3f}m DC={dc_l3:.3f} | surf={len(mem):5d} t={dt:5.0f}ms")
