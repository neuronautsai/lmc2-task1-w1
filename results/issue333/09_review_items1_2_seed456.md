## Review of 6 December, items 1 and 2: held-out decision score and post-processing choice, item 4 loss seed 456

### Item 4 loss, seed 456

The run stopped at epoch 36 of the planned 50 because the Colab GPU of the account was no longer available. Seeds 42 and 123 ran the full 50 epochs, so this is a protocol deviation. The checkpoint used is `best.pt`, epoch 16. In `history.csv` the held-out mean of macro SSIM and PCC is 0.5061 at epoch 16, and every later epoch up to 36 stays at or below 0.5014.

Validation split, single model, no TTA, Hann window with 128 px overlap, 532 images and 1,189 image and organelle rows. Columns `off_ssim_dr1` / `off_pcc`, as in records 03 and 08:

| Seed | Item 4 loss | Run A |
|---|---|---|
| 42 | 0.4957 / 0.6582 | 0.4767 / 0.6467 |
| 123 | 0.5031 / 0.6562 | 0.4550 / 0.6607 |
| 456 (epoch 16, stopped at 36) | 0.5031 / 0.6448 | 0.4716 / 0.6487 |

SSIM is higher than Run A for all three seeds. PCC is higher for seed 42 and lower for seeds 123 and 456.

### Held-out decision score (items 1 and 2)

Setup:
- **Model:** Run A, the three ResNet34 seeds (epochs 40, 45 and 47) and their ensemble, 8x TTA, Hann 128, uint8 output as the container writes it.
- **Data:** the held-out training studies of `smp_r34_s42_v2/heldout_studies.json`, 205 images and 391 image and organelle rows. Rows per organelle: Nucleus 172, Mitochondria 52, Tubulin 44, Actin 123.
- **Metrics:** the organizers' evaluator (`lmc_official_metrics.py`, byte-identical copy of `metrics.py`).
- **Decision score:** for each of the 14 ranked cells, (candidate mean minus Run A ensemble mean) divided by the standard deviation of that cell over the three Run A seeds on the same 391 rows. The sign is flipped for MAE, Euclidean and cosine distance. The score is the mean over the 14 cells.
- **Grid**, applied to the ensemble prediction:
  - offset 0.01 and 0.02,
  - gamma 1.1, 1.2, 1.25, 1.3, 1.4, 1.5 and 1.6,
  - every offset and gamma pair.
  That gives 23 settings plus the unchanged prediction.
- **Choice:** for each organelle, the setting with the largest positive contribution of that organelle's cells (sum of its z divided by 14), otherwise no change.

Run A seeds and ensemble on the held-out studies, macro over the four organelles (organizers' evaluator, SSIM / PCC):

| Model | SSIM | PCC |
|---|---|---|
| Seed 42 | 0.5431 | 0.5546 |
| Seed 123 | 0.5184 | 0.5678 |
| Seed 456 | 0.5117 | 0.5618 |
| Ensemble | 0.5294 | 0.5731 |

Contribution to the decision score per organelle, selected settings (full table in `plan_heldout/contribution.csv`):

| Setting | Nucleus | Mitochondria | Tubulin | Actin |
|---|---|---|---|---|
| gamma 1.1 | **+0.3562** | **+0.0632** | -0.0952 | +0.0102 |
| gamma 1.2 | +0.3392 | -0.0354 | -0.0916 | **+0.0229** |
| gamma 1.25 | +0.3375 | -0.6263 | -0.1020 | +0.0187 |
| gamma 1.3 | +0.2915 | -0.9628 | -0.1150 | +0.0120 |
| gamma 1.6 | -1.1857 | -2.3341 | -0.2530 | +0.0033 |
| offset 0.01 | -0.0495 | -0.0744 | -0.1138 | +0.0102 |
| offset 0.02 | -0.4374 | -2.3382 | -0.2366 | -0.0045 |

Every setting lowers the Tubulin contribution, and every offset and gamma pair is below the best gamma alone for each organelle.

**Chosen plan:**
```
{"Nucleus": {"gamma": 1.1}, "Mitochondria": {"gamma": 1.1}, "Actin": {"gamma": 1.2}}
```
Tubulin is left unchanged.

Run A ensemble, Mock 3 plan (gamma 1.25 on Mitochondria) and the chosen plan, per cell. The deltas are against the Run A ensemble.

| Cell | Seed std | Mock 3 delta | Mock 3 z | Chosen delta | Chosen z |
|---|---|---|---|---|---|
| Nucleus SSIM | 0.0038 | 0 | 0 | +0.0129 | +3.41 |
| Nucleus PCC | 0.0040 | 0 | 0 | -0.0007 | -0.19 |
| Nucleus MAE | 0.0035 | 0 | 0 | -0.0054 | +1.54 |
| Nucleus Euclidean | 13.45 | 0 | 0 | -11.37 | +0.85 |
| Nucleus cosine | 0.0034 | 0 | 0 | +0.0021 | -0.62 |
| Mitochondria SSIM | 0.0238 | +0.0793 | +3.32 | +0.0235 | +0.98 |
| Mitochondria PCC | 0.0023 | -0.0013 | -0.57 | -0.0006 | -0.26 |
| Mitochondria MAE | 0.0214 | -0.0408 | +1.91 | -0.0121 | +0.57 |
| Mitochondria Euclidean | 48.35 | -63.12 | +1.31 | -23.32 | +0.48 |
| Mitochondria cosine | 0.0009 | +0.0134 | -14.74 | +0.0008 | -0.89 |
| Tubulin SSIM | 0.0236 | 0 | 0 | 0 | 0 |
| Tubulin PCC | 0.0081 | 0 | 0 | 0 | 0 |
| Actin SSIM | 0.0217 | 0 | 0 | +0.0085 | +0.39 |
| Actin PCC | 0.0334 | 0 | 0 | -0.0024 | -0.07 |
| **Decision score** | | | **-0.626** | | **+0.442** |

- **The Mock 3 plan scores below the unchanged ensemble (-0.626).** Gamma 1.25 on Mitochondria raises SSIM (+0.0793, z +3.32) and lowers MAE and Euclidean distance. It also raises the cosine distance by 0.0134. The three seeds differ by only 0.0009 on that cell, so its z is -14.74 and that one cell adds -1.05 to the mean of 14.
- **The chosen plan scores +0.442.** Most of it comes from Nucleus SSIM (z +3.41). The chosen gammas lower PCC slightly for Nucleus, Mitochondria and Actin, and raise the cosine distance for Nucleus and Mitochondria.
- **Small n.** Mitochondria has 52 and Tubulin 44 rows on the held-out studies. The seed std of a cell is estimated from three seeds.

### Checks

- **Reproduced locally.** Plan and comparison were recomputed outside Colab from the per-image rows with `decision_score.py`. Same plan, same scores (-0.626275 and +0.442192).
- **Prediction consistency.** The unchanged rows of the sweep match the ensemble rows of the separate held-out scoring to 2e-13 (`lmc_ssim`) and 1.1e-13 (`lmc_pcc`). Those come from different runtimes, and part of them were computed on the CPU and part on the GPU.
- **Completeness.** 205 images, 24 variants, 9,384 rows. No duplicate image, organelle and variant keys, and no missing `lmc_ssim` or `lmc_pcc` value.

### GPU metric code

On a Colab T4 with 2 CPU cores, the CPU metrics took about a minute per held-out image. `metrics_gpu.py` computes the same columns with torch in float64 on the GPU:
- `off_*` columns,
- the organizers' `lmc_*` evaluator,
- the proxy SSIM and PCC.

`--gpu-metrics` turns it on in `score_official.py` and `postprocess.py`. `verify_gpu_metrics.py` compared GPU and CPU on 5 held-out images, 20 organelle and variant rows (unchanged prediction and offset 0.02 with gamma 1.3, uint8). The largest relative difference was 1.9e-12 (`lmc_euc`), so the check passed.

The held-out scoring used the CPU path for its first 100 images and the GPU path for the remaining 105. The sweep used the GPU path for all rows.

### Not done yet

- **Item 2, validation check of the chosen plan.** The same sweep on the validation split is the next GPU run, then `decision_score.py --check-plan`.
- **Item 3, item 4 ensemble.** Three-seed ensemble with 8x TTA against the Mock 3 package, and per-organelle mix weights between the loss families.

### Reproducibility

Run on Colab T4, partly on the personal account and partly on the Pro account, with interruptions resumed from `partial_rows.csv`. Code: `d8d573b`, which is `e332b9a` plus the Drive mount timeout and the GPU metrics.

```
python score_official.py --checkpoint L456/best.pt --window hann --overlap 128 --out L456/score --pairs-csv PAIRS --resume
python score_official.py --checkpoint S42 S123 S456 --window hann --overlap 128 --tta --uint8 --split heldout --heldout-json HELDOUT --pred-cache CACHE --out STEP8/runA_heldout --pairs-csv PAIRS --resume --gpu-metrics
python postprocess.py --checkpoint S42 S123 S456 --window hann --overlap 128 --tta --uint8 --tv --offset 0.01 0.02 --gamma 1.1 1.2 1.25 1.3 1.4 1.5 1.6 --combine --lmc-only --split heldout --heldout-json HELDOUT --pred-cache CACHE --out STEP8/postprocess_heldout --pairs-csv PAIRS --resume --workers 2 --gpu-metrics
python decision_score.py --std SEED_ROWS_x3 --choose STEP8/postprocess_heldout/per_image_postprocess.csv --out STEP8/plan_heldout
python decision_score.py --std SEED_ROWS_x3 --reference runA=PP@none --candidate mock3=PP@plan:MOCK3_PLAN chosen=PP@plan:STEP8/plan_heldout/plan.json --out STEP8/compare_heldout
```

`--tv` without values leaves TV out of the grid.
