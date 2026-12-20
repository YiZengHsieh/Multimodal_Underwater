# Reproducible supplementary studies: multimodal underwater imaging and biometry

Run from this directory:
  python -m pip install -r requirements.txt
  python run_experiments.py

Python executes all three studies from the supplied data, writes CSV and JSON files, and regenerates all figures under results/. The supplied execution.log records the actual execution performed for this manuscript. The random seed and source data SHA-256 hashes are in results/provenance.json. The study is CPU-only and does not require GPU weights or internet access.

## Data provenance

- calibration.csv: four measured checkerboard mean disparities, square sizes and scale from original thesis Table 4-1 (PDF p. 50, printed p. 41).
- fish50.csv: all 50 original rows from Table A-1 (PDF p. 90, printed p. 81), including the left/right head and tail pixel coordinates, disparities, length, weight and relative deviations. Rounding is preserved exactly. The reference values are farmer-estimated stock averages (24 cm and 400 g), NOT individually measured fish ground truth.
- uieb_62_*.png, uieb_63_*.png, uieb_64_*.png: original 256x256 embedded image pixels of the three UIEB panels (Tables 5-6, 5-7 and 5-8, PDF pp. 62–64). Index 0 = original; 1 = reference; 16–19 = archived DWD configuration (c) CFG 1, 1.5, 2, 2.5, respectively. The image data were extracted at original pixel dimensions without spatial resizing. Gray-world correction is computed anew. These are selected examples, NOT the complete UIEB test split.
- f4-11.png–f4-18.png and f5-1.png, f5-2.png, f5-15.png, f5-16.png: original embedded pixels of auxiliary examples from the source, retained for traceability; not used as independent observations in the three numerical analyses.

## Three studies

1. Calibration transfer with leave-one-distance-out fits; direct inverse prediction of held-out reference depth using physically constrained and freely fitted intercept models. Real archived four-distance observations.
2. Replay of the 50 archival fish endpoint records and the known-length controlled model. Coordinate perturbation Monte Carlo: 2,000 trials per fish and noise level, 100,000 per level; simulated Gaussian coordinate noise, not new field measurement. Separate offset-convention sensitivity. See fish_replay_summary.json and fish_jitter_summary.csv.
3. Real-pixel diagnostic replay of three original UIEB visual panels, including a freshly implemented gray-world baseline; RGB PSNR, Gaussian-window luminance SSIM, gradient MAE and correlation. No new training/inference of DWD.

## Limitations

The attachment is a thesis PDF, not the original training source, checkpoint, raw video collection or local 1,346-sample length–weight database. Historical measurements, restoration outputs and benchmark scores are not claimed to have been rerun. The additional studies are executed computations on recoverable data. The noise perturbations are explicitly simulated. Do not claim individual live-fish accuracy from a batch reference. Confirm reuse and distribution rights for archived material before public release.
