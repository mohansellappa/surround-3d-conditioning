# Persistent 3D Conditioning for 360° Video Generation: `SO-PCS` & `PA-3DM`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)
[![GitHub](https://img.shields.io/badge/GitHub-surround--3d--conditioning-black.svg)](https://github.com/mohansellappa/surround-3d-conditioning)

Official reproducible codebase, experimental logs, Kaggle T4 GPU notebooks, and IEEEtran preprint manuscripts accompanying two research studies by **Mohan Sellappa Gounder** (*Department of Computer Science, College of Computer Science and Information Technology, King Faisal University, Al Hofuf, Saudi Arabia*, `mgounder@kfu.edu.sa`), building on the persistent 3D conditioning paradigm introduced by Vuong *et al.*, *Surround* (arXiv:2612.22924).

---

## Repository Contents

```text
surround-3d-conditioning/
├── so-pcs/                  # Paper 1 (Avenue D): Spherical-Optimal Point-Cloud Sparsification
│   ├── src/                 # spherical_math.py, scenes.py, samplers.py, run_experiments.py, make_figures.py
│   ├── results/             # Raw experimental JSON logs (CPU 8-scene + Kaggle T4 SD-1.5 GPU)
│   └── paper/               # main.tex, refs.bib, vector/raster figures, compiled main.pdf
├── pa-3dm/                  # Paper 2 (Avenue B): Provenance-Aware Closed-Loop 3D Memory
│   ├── src/                 # memory_engine.py, simulator.py, run_pmem_experiments.py, make_pmem_figures.py
│   ├── results/             # Raw experimental JSON logs (CPU 8-scene + Kaggle T4 SD-1.5/DA2 GPU)
│   └── paper/               # main.tex, refs.bib, vector/raster figures, compiled main.pdf
├── surround_gpu_kit/        # Drop-in PyTorch adapters for full 16B Surround integration
├── kaggle_notebooks/        # Self-contained Tesla T4 notebooks & builders
│   ├── sopcs_kaggle_t4.ipynb
│   ├── pa3dm_kaggle_t4.ipynb
│   ├── pa3dm_long_horizon_kaggle_t4.ipynb
│   └── real_tum_rgbd_kaggle_t4.ipynb
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Papers Included

### 1. *Spherical-Optimal Point-Cloud Sparsification and Distortion-Compensated Conditioning for Camera-Controllable 360° Video Generation* (`SO-PCS`)
- **PDF:** [`so-pcs/paper/main.pdf`](so-pcs/paper/main.pdf)
- **Contributions:** Exact ERP polar-cap bias bounds and distortion-compensated coverage (`DC-Cov`); strict Jensen-gap lower bound and `Θ(ln K)` coupon-collector penalty separating random vs. equal-solid-angle sampling; `(1 - 1/e)` submodular guarantees for trajectory coverage and active NBV (`SO-NBV`); bearing FIM / CRLB observability link; and three algorithms (`SO-PCS-Fib`, `SO-PCS-Multi`, `SO-PCS-Geo`).
- **Headline Results:**
  - `+61.5%` to `+81.4%` `DC-Cov` over `Random` across `0.5%–10%` budgets (8-scene CPU benchmark, Wilcoxon `p ≤ 0.023`).
  - Under heavy depth noise (`σ = 0.25`, `18%` outliers), soft reliability gating (`SO-PCS-Geo α=0.80`) cuts 3D error `4.3×` (`2.878 → 0.673 m`) and outlier rate `80.9% → 34.9%`.
  - Real pretrained `SD-1.5 Inpainting` GPU validation (`Tesla T4`): `+39.8%` to `+63.4%` `DC-Cov` over `Random` at `5%–20%`, matching full `100%` angular void (`29.2°`).

### 2. *Provenance-Aware Closed-Loop 3D Memory for Long-Horizon Occlusion-Persistent 360° Video Generation* (`PA-3DM`)
- **PDF:** [`pa-3dm/paper/main.pdf`](pa-3dm/paper/main.pdf)
- **Contributions:** Recursive bias/variance laws under correlated closed-loop generation (`Θ(K)` overwrite/EMA, `Θ(ln K)` Kalman, strictly bounded `O(1)` `PA-3DM`); loop-closure persistence bounds past fixed KV caches; `λ_h` bias–completion Pareto bound; `100%` real-anchor retention under bounded memory; and a voxel-hashed 3D surfel memory with hop tracking, `3×3` median edge gating, and conflict-aware ray carving.
- **Headline Results:**
  - Cuts Loop-3 3D depth drift `4.6×` vs. naive closed-loop fusion (`1.554 m` vs. `7.148–7.237 m`, `p = 0.0078`) and `2.3×` vs. `KV-Cache W=2` (`3.608 m`).
  - Improves unobserved revisit consistency `+1.89 dB` over open-loop *Surround* (`p = 0.0078`), retains `100%` real anchors under a `6k` cap (`+4.29 dB` over `FIFO`).
  - Long-horizon real neural GPU benchmark (`SD-1.5` + `Depth Anything V2 Small` on `Tesla T4`): at `Δk = 6, 12` past both `W=2` and `W=5` caches, leads memory-enabled methods in `SSIM`, `LPIPS`, and `Δk=12` `LC-PSNR` (`20.87 dB`); under `B_max = 6,000`, retains `100%` anchors (`FIFO/LRU = 0%`).

---

## Reproducing Experiments

### CPU Benchmarks (Local, no GPU required)
```bash
git clone https://github.com/mohansellappa/surround-3d-conditioning.git
cd surround-3d-conditioning
pip install -r requirements.txt

# Paper 1 (SO-PCS)
cd so-pcs/src
python run_experiments.py
python summarize_results.py
python make_figures.py

# Paper 2 (PA-3DM)
cd ../../pa-3dm/src
python run_pmem_experiments.py
python summarize_pmem.py
python make_pmem_figures.py
```

### Real Neural GPU Benchmarks (Kaggle `GPU T4 x2` / Colab T4)
Upload any notebook from `kaggle_notebooks/` with **Internet = ON** and **Accelerator = GPU T4**:
- `sopcs_kaggle_t4.ipynb` — `SO-PCS` + `stable-diffusion-v1-5/stable-diffusion-inpainting` (`~9m` wall time)
- `pa3dm_kaggle_t4.ipynb` — `PA-3DM` + `SD-1.5` + `depth-anything/Depth-Anything-V2-Small-hf` (`~7m` wall time)
- `pa3dm_long_horizon_kaggle_t4.ipynb` — Long-horizon `Δk ∈ {2, 6, 12}` + `B_max = 6,000` eviction (`~13.5m` wall time)
- `real_tum_rgbd_kaggle_t4.ipynb` — Real-sensor TUM RGB-D (`fr1/room`, `fr2/desk`, `fr3/office`) validation for both papers

### Compiling Papers
```bash
cd so-pcs/paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd ../../pa-3dm/paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Transparency & Scope
Full-scale fine-tuning/inference of *Surround*'s 16B Cosmos 3 Nano backbone requires ~80–96 GB VRAM (A100/H100/B200). All neural GPU metrics in this repository were measured directly on public un-gated pretrained models (`SD-1.5 Inpainting`, `Depth Anything V2 Small`, AlexNet `LPIPS`) on NVIDIA Tesla T4 GPUs; no unmeasured 16B *Surround* scores are reported or extrapolated. Drop-in PyTorch integration adapters are provided in [`surround_gpu_kit/`](surround_gpu_kit/).

## Citation
Please see [`CITATION.cff`](CITATION.cff) to cite this repository and associated preprints.

## License
Released under the [MIT License](LICENSE).
