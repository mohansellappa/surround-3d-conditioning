# GPU Validation Runbook: Plugging `SO-PCS` (Avenue D) & `PA-3DM` (Avenue B) into `facebook/surround`

This kit connects both finished IEEE Transactions papers directly to the official **Surround** codebase ([facebookresearch/surround](https://github.com/facebookresearch/surround), [HuggingFace `facebook/surround`](https://huggingface.co/facebook/surround)):

- **Paper 1 (Avenue D — `SO-PCS` & `DC-Cov`):** [main.pdf](file:///d:/AntiGravity/surround_sopcs/paper/main.pdf)
- **Paper 2 (Avenue B — `PA-3DM`):** [main.pdf](file:///d:/AntiGravity/surround_pmem/paper/main.pdf)

---

## 1. Environment Setup (B200 / H100 / A100 Linux GPU)

```bash
git clone https://github.com/facebookresearch/surround.git
cd surround
micromamba create -n surround -c conda-forge python=3.13 ffmpeg -y
micromamba activate surround
python -m pip install -r requirements/cu128.txt   # or cu130.txt
python -m pip install -e third_party/cosmos-framework -e ".[tools]"
python -m pip install lpips torchmetrics

# Authenticate to download gated FAIR Noncommercial Research weights:
hf auth login
```

Copy `surround_gpu_kit/`, `surround_sopcs/src/`, and `surround_pmem/src/` onto the GPU host.

---

## 2. Exact 3-Line Drop-In Hooks inside `facebookresearch/surround`

### Hook A — Avenue D (`SO-PCS` + `DC-Cov`)
1. **Before cube-face point-cloud splatting** (replacing random subsampling and the fixed 10% lowest-confidence drop in Surround Supp. A):
   ```python
   from surround_adapters import sparsify_for_surround
   xyz, rgb, conf, _ = sparsify_for_surround(
       xyz, rgb, conf,
       target_fraction=frac,          # test [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0]
       camera_positions=traj_centers,
       method="sopcs_geo",            # or "sopcs_fib" for ultra-low latency
       conf_alpha=0.25,               # use 0.80 under heavy MapAnything outliers
   )
   ```
2. **In the AdaRMSNorm render adapter** (replacing unweighted patch coverage fraction):
   ```python
   from surround_adapters import dc_patch_coverage_torch
   patch_cov = dc_patch_coverage_torch(render_mask, patch_h=ph, patch_w=pw)
   ```
3. **In dataset filtering** (replacing the 5% unweighted ERP clip filter in Supp. B):
   ```python
   from surround_adapters import clip_passes_dc_filter
   keep, dc_cov, erp_cov = clip_passes_dc_filter(render_mask_np, min_dc_cov=0.05)
   ```

### Hook B — Avenue B (`PA-3DM` for `Surround-AR` 249-Frame Loop Closure)
Initialize once from the initial MapAnything point cloud:
```python
from surround_adapters import create_pa3dm_streaming_memory
mem = create_pa3dm_streaming_memory(
    init_xyz, init_rgb, init_conf,
    voxel_size=0.22,   # 0.55 for outdoor Sekai2
    lam_h=0.65,        # sweep [0.0, 0.4, 0.65, 1.0]
    max_surfels=100000,
)
```
Before generating chunk $k$:
```python
cond_rgb, cond_dep, cond_msk, cond_rho, cond_hop = mem.render_erp(R_k, t_k, H=960, W=1920)
# Pass cond_rgb (and optionally cond_rho) into Surround-AR chunk k
```
After generating chunk $k$ and estimating its depth via MapAnything:
```python
mem.update(k, R_k, t_k, gen_rgb_k, est_dep_k, cond_msk, cond_hop, stride=4)
```

---

## 3. Recommended GPU Table Matrix to Finalize Journal Submissions

| Paper | Benchmark | Runs to Execute on GPU | Metrics to Add |
|---|---|---|---|
| **Avenue D (`SO-PCS`)** | Replica (11 scenes, 354 paths) & ScanNet++ (4 scenes) | `Random` vs `SO-PCS-Fib` vs `SO-PCS-Geo` at `1%, 2%, 5%, 10%, 20%, 100%` (Table 8 extension!) | `PSNR`, `SSIM`, `LPIPS`, `FVD`, `RotErr`, `ATE` (via `umeyama_sim3_align`), `DC-Cov` |
| **Avenue B (`PA-3DM`)** | Replica & Sekai2 (249-frame, 3–4 loop revisit paths, Fig. S6 extension!) | `OpenLoop` (`Surround-AR`) vs `Naive Overwrite` vs `PA-3DM` ($\lambda_h=0.65, 1.0$) | Visit-1 vs Visit-3/4 `PSNR`, `SSIM`, `LPIPS`, `MEt3R`, `3DGUT` downstream PSNR |

## 4. Local Verification Command

```bash
python d:\AntiGravity\surround_gpu_kit\run_surround_gpu_validation.py --dry-run
```
