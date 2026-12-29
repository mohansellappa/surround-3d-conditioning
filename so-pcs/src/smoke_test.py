import sys, time
import numpy as np
sys.path.insert(0, r"d:\AntiGravity\surround_sopcs\src")

from scenes import get_all_scenes, build_sparse_view_point_cloud, build_test_paths, render_erp
from samplers import SAMPLERS
from spherical_math import (
    dc_coverage, erp_coverage, ws_psnr, ws_ssim, pull_push_fill_erp,
    splat_point_cloud_cubemap_to_erp, fibonacci_sphere, max_void_angle_deg,
    spherical_entropy_metrics, compute_bearing_fim, solve_spherical_pose_gn,
    so3_exp, rotation_error_deg,
)

scenes = get_all_scenes()
print(f"Loaded {len(scenes)} scenes:")
for s in scenes:
    t0 = time.perf_counter()
    pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
    r = np.linalg.norm(pc["xyz"] - s.anchor_pos, axis=1)
    npts = len(pc["xyz"])
    ratio = r.max() / max(r.min(), 0.1)
    print(f"  {s.name:13s} ({s.category:8s}): N={npts:5d}, depth=[{r.min():.2f}, {r.max():.2f}] ({ratio:.1f}x), t={1000*(time.perf_counter()-t0):.0f}ms")

s = scenes[1]  # MultiRoom
pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
paths = build_test_paths(s, n_frames=9)
R, pos = paths["turn135"][4]
t0 = time.perf_counter()
gt_rgb, gt_dep, gt_nrm, gt_hit = render_erp(s, R, pos, H=128, W=256)
print(f"\nRender ERP 128x256: {1000*(time.perf_counter()-t0):.0f}ms")

eval_fib = fibonacci_sphere(2048)
ent_fib = fibonacci_sphere(256)
B = int(0.05 * len(pc["xyz"]))
print(f"MultiRoom Turn-135 mid frame, B={B} (5%):")
for name, fn in SAMPLERS.items():
    t0 = time.perf_counter()
    idx = fn(pc["xyz"], pc["conf"], B, np.mean([p[1] for p in paths["turn135"]], axis=0), seed=0, poses=paths["turn135"])
    dt = 1000 * (time.perf_counter() - t0)
    xyz_s, rgb_s = pc["xyz"][idx], pc["rgb"][idx]
    rnd_rgb, rnd_dep, msk = splat_point_cloud_cubemap_to_erp(
        xyz_s, rgb_s, R, pos, H=128, W=256, face_size=96, splat_radius_px=1
    )
    pp = pull_push_fill_erp(rnd_rgb, msk)
    dcc = dc_coverage(msk)
    erpc = erp_coverage(msk)
    wpsnr_pp = ws_psnr(pp, gt_rgb)
    void = max_void_angle_deg(xyz_s, pos, eval_fib)
    hn, kl = spherical_entropy_metrics(xyz_s, pos, ent_fib)
    print(f"  {name:14s} DC-Cov={dcc:.3f} ERP={erpc:.3f} PP-WSPSNR={wpsnr_pp:.2f} Void={void:5.1f}deg H={hn:.3f} t={dt:6.1f}ms")

# Quick pose solver sanity check
rng = np.random.default_rng(0)
pts = pc["xyz"][::100]
Xc = (pts - pos[None, :]) @ R
u_gt = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
u_obs = u_gt + rng.normal(0.0, 0.005, size=u_gt.shape)
u_obs /= np.linalg.norm(u_obs, axis=1, keepdims=True)
R_init = R @ so3_exp(np.array([0.05, -0.06, 0.04]))
t_init = pos + np.array([0.12, -0.08, 0.15])
R_est, t_est = solve_spherical_pose_gn(pts, u_obs, R_init, t_init)
print(f"\nPose GN sanity: RotErr {rotation_error_deg(R_init, R):.2f} -> {rotation_error_deg(R_est, R):.3f} deg | TransErr {np.linalg.norm(t_init-pos):.3f} -> {np.linalg.norm(t_est-pos):.4f} m")
