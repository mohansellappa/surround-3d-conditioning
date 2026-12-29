import sys
import numpy as np
sys.path.insert(0, r"d:\AntiGravity\surround_sopcs\src")
from scenes import get_all_scenes, build_sparse_view_point_cloud, build_test_paths
from samplers import sample_sopcs_fib, sample_sopcs_hybrid
from spherical_math import dc_coverage, splat_point_cloud_cubemap_to_erp, fibonacci_sphere

s = get_all_scenes()[1]
pc = build_sparse_view_point_cloud(s, s.input_views, img_size=96, hfov_deg=90.0)
paths = build_test_paths(s, n_frames=9)
R, pos = paths["turn135"][4]
B = int(0.05 * len(pc["xyz"]))
print("pos:", pos, "anchor:", s.anchor_pos)
for name, kw in [
    ("fib_anchor", dict(anchor=s.anchor_pos, use_zone_mode="fibonacci")),
    ("iso_anchor", dict(anchor=s.anchor_pos, use_zone_mode="iso_eqarea")),
    ("fib_pos", dict(anchor=pos, use_zone_mode="fibonacci")),
    ("iso_pos", dict(anchor=pos, use_zone_mode="iso_eqarea")),
    ("fib_noconf", dict(anchor=s.anchor_pos, use_zone_mode="fibonacci", use_conf=False)),
    ("fib_os4", dict(anchor=s.anchor_pos, use_zone_mode="fibonacci", oversample_factor=4.0)),
    ("iso_os4", dict(anchor=pos, use_zone_mode="iso_eqarea", oversample_factor=4.0)),
]:
    idx = sample_sopcs_fib(pc["xyz"], pc["conf"], B, seed=0, **kw)
    _, _, msk = splat_point_cloud_cubemap_to_erp(pc["xyz"][idx], pc["rgb"][idx], R, pos, H=128, W=256, face_size=96, splat_radius_px=1)
    _, _, msk0 = splat_point_cloud_cubemap_to_erp(pc["xyz"][idx], pc["rgb"][idx], R, pos, H=128, W=256, face_size=96, splat_radius_px=0)
    print(f"{name:14s}: n={len(idx)}, unique_px={int(msk0.sum()):4d}, DC-Cov={dc_coverage(msk):.4f}")

idx_h = sample_sopcs_hybrid(pc["xyz"], pc["conf"], B, s.anchor_pos, seed=0, poses=paths["turn135"])
_, _, msk_h = splat_point_cloud_cubemap_to_erp(pc["xyz"][idx_h], pc["rgb"][idx_h], R, pos, H=128, W=256, face_size=96, splat_radius_px=1)
_, _, msk_h0 = splat_point_cloud_cubemap_to_erp(pc["xyz"][idx_h], pc["rgb"][idx_h], R, pos, H=128, W=256, face_size=96, splat_radius_px=0)
print(f"hybrid        : n={len(idx_h)}, unique_px={int(msk_h0.sum()):4d}, DC-Cov={dc_coverage(msk_h):.4f}")

_, _, msk_a = splat_point_cloud_cubemap_to_erp(pc["xyz"], pc["rgb"], R, pos, H=128, W=256, face_size=96, splat_radius_px=1)
print(f"ALL 100%      : n={len(pc['xyz'])}, DC-Cov={dc_coverage(msk_a):.4f}")
