import sys, time
import numpy as np
sys.path.insert(0, r"d:\AntiGravity\surround_sopcs\src")
from scenes import get_all_scenes, build_sparse_view_point_cloud, build_test_paths
from samplers import SAMPLERS, sample_sopcs_fib
from spherical_math import dc_coverage, erp_coverage, splat_point_cloud_cubemap_to_erp, fibonacci_sphere, max_void_angle_deg

scenes = get_all_scenes()
eval_fib = fibonacci_sphere(1024)
methods = ["random", "conf_topk", "invdepth_rand", "voxel_3d", "fps_3d", "fps_sph", "erp_grid", "sopcs_fib", "sopcs_hybrid"]
res = {m: [] for m in methods}
res_void = {m: [] for m in methods}
res_erp = {m: [] for m in methods}
res_full = []

# Test both 2% and 5%
for frac in (0.02, 0.05):
    res_f = {m: [] for m in methods}
    res_vf = {m: [] for m in methods}
    for s in scenes:
        pc = build_sparse_view_point_cloud(s, s.input_views, img_size=80, hfov_deg=90.0)
        paths = build_test_paths(s, n_frames=7)
        # Pool 3 representative frames from turn135
        tpath = paths["turn135"]
        eval_frames = [tpath[1], tpath[3], tpath[5]]
        mean_pos = np.mean([p[1] for p in tpath], axis=0)
        B = max(20, int(round(frac * len(pc["xyz"]))))
        for m in methods:
            idx = SAMPLERS[m](pc["xyz"], pc["conf"], B, mean_pos, seed=0, poses=tpath)
            dccs, vs = [], []
            for R, pos in eval_frames:
                _, _, msk = splat_point_cloud_cubemap_to_erp(pc["xyz"][idx], pc["rgb"][idx], R, pos, H=96, W=192, face_size=80, splat_radius_px=1)
                dccs.append(dc_coverage(msk))
                vs.append(max_void_angle_deg(pc["xyz"][idx], pos, eval_fib))
            res_f[m].append(np.mean(dccs))
            res_vf[m].append(np.mean(vs))
    print(f"\n=== 8-Scene Avg (Turn-135, B={frac*100:.0f}%) ===")
    for m in methods:
        print(f"  {m:14s}: DC-Cov={np.mean(res_f[m]):.4f}  Void={np.mean(res_vf[m]):5.1f} deg")
