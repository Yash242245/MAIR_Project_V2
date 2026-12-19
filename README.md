# Multi-Label Image Restoration via Tool Scheduling

Lightweight, reproducible multi-agent image restoration built around a ResNet-18 perception module, a deterministic scheduler, classical/physics-based operators, and a sequential executor.

This repository accompanies the paper *"Multi-Label Image Restoration via Tool Scheduling"* (Yash Pahariya, Rajkiya Engineering College, Kannauj; supervised by Dr. Naveen Tiwari).

## Key Findings (3 seeds: 42, 43, 44; 120 DIV2K test source images)

| Method | Mixed Exact Match | Mixed Micro-F1 | Mixed ΔPSNR (dB) | Mixed ΔSSIM | Clean FPR |
|---|---:|---:|---:|---:|---:|
| Single+Rule (v1, seed 42) | 4.31% | 0.6499 | +0.92 | +0.0894 | 4.17% |
| Argmax (v2) | 0.00 ± 0.00% | 0.6316 ± 0.0000 | +1.33 ± 0.01 | +0.0805 ± 0.0001 | 0.56 ± 0.96% |
| Single+Rule (v2) | 3.15 ± 1.19% | 0.6452 ± 0.0050 | +1.42 ± 0.06 | +0.0822 ± 0.0011 | 4.17 ± 1.67% |
| ML+Rule (v2, τ=0.5) | **93.10 ± 0.29%** | **0.9835 ± 0.0010** | +2.44 ± 0.04 | **+0.1043 ± 0.0005** | 5.28 ± 0.48% |
| ML+Gate (v2, val τ*) | — | — | +2.44 ± 0.01 | +0.1018 ± 0.0005 | **0.00 ± 0.00%** |
| ML+SuppressUnsharp (v2) | — | — | **+2.93 ± 0.02** | +0.1271 ± 0.0001 | 5.28 ± 0.48% |
| ML+SmartNLM (v2) | — | — | +2.89 ± 0.03 | **+0.1366 ± 0.0002** | 5.28 ± 0.48% |

## Repository Layout

- `degradations.py` — Synthetic degradation recipes (blur, noise, haze, low-light, JPEG)
- `create_dataset.py` / `split_dataset.py` — Single-label dataset creation & leak-free 70/15/15 source-image split (seed 42)
- `train_classifier.py` — Single-label softmax (`--mode single`) and 5-logit multi-label BCE (`--mode multilabel`) ResNet-18 training
- `tool_sweep.py` — Validation sweep across all 5 degradations (incl. guided-filter DCP & inverse gamma)
- `agent.py` — Tool registries (`v1`/`v2`), scheduler, order modes, and iterative re-classification
- `llm_scheduler.py` — Optional Groq LLM planner with rule fallback (reads `GROQ_API_KEY` from env)
- `evaluate_multi.py` — Multi-seed evaluation, ablations, planning metrics, runtime, and Wilcoxon tests
- `run_revision_fixes.py` — Validation τ sweep, two-stage argmax clean gate, conflict-aware rules, exact TP counts, per-class F1, and cluster-level Wilcoxon tests (`N=120`)
- `run_m2_external.py` — BM3D denoising baseline, OOD low-light sweep, and zero-shot real-world check
- `make_figures.py` / `make_grid.py` — Reproduces all plots and qualitative grids in `paper/figures/`
- `results/` — Compact summary CSVs and training histories

*Datasets (`clean_images/`, `dataset/`, `dataset_split/`, `real_images/`) and model weights (`models/*.pth`) are excluded via `.gitignore`.*

## Environment

Tested with Python + CUDA (`NVIDIA GeForce RTX 4050 Laptop GPU`):
- `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`
- `opencv-python==5.1.0`, `scikit-image==0.26.0`, `scipy==1.18.1`, `numpy==2.5.4`, `pandas==3.1.2`
- Optional: `bm3d` (for `run_m2_external.py`), `groq` (for `llm_scheduler.py`)

## Reproduce

```bash
# 1. Prepare DIV2K training images (800 images) in clean_images/, then:
python create_dataset.py
python split_dataset.py

# 2. Train single-label and multi-label classifiers (3 seeds)
for s in 42 43 44; do
  python train_classifier.py --mode single --seed $s
  python train_classifier.py --mode multilabel --seed $s
done

# 3. Validation tool sweep
python tool_sweep.py --n 30

# 4. Evaluation, ablations, and figures
python evaluate_multi.py --n 120 --seed 42
python evaluate_multi.py --n 120 --seed 43 --skip-v1
python evaluate_multi.py --n 120 --seed 44 --skip-v1
python run_revision_fixes.py
python run_m2_external.py --n-bm3d 30
python make_figures.py --seed 43
python make_grid.py --seed 43
```

## Datasets Used (Please Download Separately)

- **DIV2K** (source images): E. Agustsson and R. Timofte, *CVPR Workshops*, 2017.
- **LOL** (real low-light, zero-shot check): C. Wei et al., *BMVC*, 2018.
- **RealBlur** (real camera-shake blur, zero-shot check): J. Rim et al., *ECCV*, 2020.
- **RESIDE-RTTS** (real outdoor haze, zero-shot check): B. Li et al., *IEEE TIP*, 2019.
- **SIDD** (real smartphone noise, zero-shot check): A. Abdelhamed et al., *CVPR*, 2018.

*Note: `results/eval_*_seed42.csv` in this repo reflects the later `n=20` LLM test run; full `n=120` 3-seed ablation CSVs are in `results/eval_*_seed43.csv`, `results/eval_*_seed44.csv`, and `results/revision_*.csv`.*

## Citation

If you use this code or find the softmax-collapse analysis useful, please cite the accompanying paper and the dataset authors above.
