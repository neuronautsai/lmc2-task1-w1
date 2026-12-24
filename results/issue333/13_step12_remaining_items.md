## Review of 6 December, remaining items: focus augmentation, ConvNeXt-Tiny, balanced sampling, Tubulin and Actin specialist, 512 px crops, top-3 averaging

All numbers come from `notebooks/lmc2_333_step12_remaining_items.ipynb`.

**Training:** five runs, each with the settings of Run A seed 42 (`--config-from`, ResNet34 U-Net, held-out selection, 50 epochs, seed 42). Each run changes one thing:

| Run | Change |
|---|---|
| Focus | focus augmentation, `--focus-aug-p 0.5` (item 5) |
| ConvNeXt | ConvNeXt-Tiny encoder, `--encoder tu-convnext_tiny` |
| Balanced | organelle-balanced sampling, `--balanced-sampling organelle` |
| Specialist | Tubulin and Actin only, `--train-organelles Tubulin,Actin` |
| 512 px | 512 px crops with `--crops-per-image 1`, the same pixels per step as 4 crops of 256 px |

Every run keeps its three best checkpoints (`--keep-top-k 3`). `average_checkpoints.py` averages their weights (top-3).

**Checkpoint choice:** `best.pt` and the top 3 are chosen on the mean of macro SSIM and macro PCC, scored each epoch on up to 100 images of the held-out training studies (205 images). The specialist is scored on Tubulin and Actin only, on held-out images that observe one of them.

**Scoring:**
- Validation split, 532 images, 1,189 image and organelle rows.
- Single model, no TTA, Hann window with 128 px overlap, uint8 output.
- The three Run A seeds were scored again with the same settings, as the reference and for the seed standard deviation.

### Validation scores

Columns `off_ssim_dr1` and `off_pcc`, organelle macro, as in record 09:

| Model | SSIM | PCC | Best epoch |
|---|---|---|---|
| Run A seed 42 | 0.4694 | 0.6465 | |
| Run A seed 123 | 0.4476 | 0.6605 | |
| Run A seed 456 | 0.4659 | 0.6486 | |
| Focus, best | 0.4441 | 0.6331 | 44 |
| Focus, top-3 | 0.4581 | 0.6440 | 44, 41, 40 |
| ConvNeXt, best | 0.4501 | 0.6702 | 25 |
| ConvNeXt, top-3 | **0.4886** | **0.6870** | 25, 37, 35 |
| Balanced, best | 0.4702 | 0.6423 | 45 |
| Balanced, top-3 | 0.4739 | 0.6519 | 45, 46, 42 |
| 512 px, best | 0.4552 | 0.6161 | 37 |
| 512 px, top-3 | 0.4318 | 0.6326 | 37, 35, 47 |

The specialist is not in this table: its macro over four organelles includes Nucleus and Mitochondria, on which it was not trained.

Per organelle, SSIM / PCC (`off_ssim_dr1` / `off_pcc`):

| Model | Nucleus | Mitochondria | Tubulin | Actin |
|---|---|---|---|---|
| Run A seed 42 | 0.6436 / 0.7642 | 0.4962 / 0.6582 | 0.3700 / 0.6481 | 0.3677 / 0.5157 |
| Focus, best | 0.5792 / 0.7509 | 0.4347 / 0.6403 | 0.4082 / 0.6489 | 0.3544 / 0.4924 |
| Focus, top-3 | 0.5973 / 0.7592 | 0.4660 / 0.6361 | 0.4172 / 0.6708 | 0.3519 / 0.5097 |
| ConvNeXt, best | 0.5956 / 0.7771 | 0.4719 / 0.6776 | 0.3696 / 0.6982 | 0.3631 / 0.5277 |
| ConvNeXt, top-3 | 0.6180 / 0.8080 | 0.5133 / 0.6765 | 0.4307 / 0.7354 | 0.3925 / 0.5281 |
| Balanced, best | 0.6339 / 0.7780 | 0.4886 / 0.6627 | 0.3849 / 0.6405 | 0.3734 / 0.4880 |
| Balanced, top-3 | 0.6452 / 0.7822 | 0.4745 / 0.6685 | 0.4093 / 0.6668 | 0.3666 / 0.4903 |
| Specialist, best | | | 0.3238 / 0.6388 | 0.3130 / 0.4383 |
| Specialist, top-3 | | | 0.3138 / 0.6480 | 0.3127 / 0.4364 |
| 512 px, best | 0.6488 / 0.7556 | 0.5102 / 0.6245 | 0.3239 / 0.5681 | 0.3377 / 0.5162 |
| 512 px, top-3 | 0.6224 / 0.7613 | 0.4579 / 0.6606 | 0.3105 / 0.5891 | 0.3362 / 0.5193 |

Rows per organelle: Nucleus 522, Mitochondria 326, Tubulin 128, Actin 213.

### Decision score

- **Setup:** 14 cells against Run A seed 42, organizers' evaluator columns (`lmc_*`), as in records 09 to 11.
- **Unit:** the standard deviation of each cell over the three Run A seeds (ddof 1).
- **Rows:** all 1,189 rows shared. No fallback columns were used.
- **Columns:** the SSIM cells use `lmc_ssim`, which differs from `off_ssim_dr1` in the tables above. `lmc_pcc` equals `off_pcc`.

| Model | Decision score, best | Decision score, top-3 | Cells above Run A s42, best / top-3 |
|---|---|---|---|
| Focus | -9.462 | -7.159 | 2 / 2 of 14 |
| ConvNeXt | +5.624 | **+15.585** | 7 / 10 of 14 |
| Balanced | +2.468 | +4.506 | 5 / 7 of 14 |
| 512 px | -9.506 | -3.089 | 7 / 3 of 14 |

z per cell (best / top-3):

| Cell | Seed std | Focus | ConvNeXt | Balanced | 512 px |
|---|---|---|---|---|---|
| Nucleus SSIM | 0.0115 | -5.06 / -3.82 | -4.45 / -2.35 | -0.91 / +0.11 | +0.57 / -1.74 |
| Nucleus PCC | 0.0010 | -12.88 / -4.84 | +12.43 / +42.34 | +13.32 / +17.41 | -8.39 / -2.83 |
| Nucleus MAE | 0.0011 | -13.20 / -8.71 | -9.77 / -1.55 | -3.77 / -1.86 | +4.75 / -3.51 |
| Nucleus Euclidean | 4.12 | -9.87 / -5.26 | -2.08 / +2.15 | -1.99 / -2.22 | +2.22 / -3.39 |
| Nucleus cosine | 0.00026 | -43.80 / -20.15 | +19.09 / +108.55 | +28.04 / +34.97 | -41.36 / -28.37 |
| Mitochondria SSIM | 0.0198 | -2.86 / -1.64 | -1.46 / +0.72 | -0.69 / -1.36 | +0.78 / -1.91 |
| Mitochondria PCC | 0.0025 | -7.15 / -8.85 | +7.79 / +7.34 | +1.81 / +4.13 | -13.47 / +0.96 |
| Mitochondria MAE | 0.0200 | -1.32 / -2.02 | -2.27 / -0.74 | -1.28 / -1.30 | +0.35 / -0.22 |
| Mitochondria Euclidean | 47.95 | -1.25 / -2.02 | -2.37 / -0.73 | -1.31 / -1.23 | +0.02 / -0.35 |
| Mitochondria cosine | 0.00030 | -35.56 / -45.32 | +59.97 / +54.02 | +2.70 / +13.26 | -70.36 / +6.35 |
| Tubulin SSIM | 0.0202 | +2.03 / +2.71 | 0.00 / +3.48 | +0.59 / +2.01 | -2.45 / -3.56 |
| Tubulin PCC | 0.0219 | +0.04 / +1.04 | +2.29 / +3.99 | -0.34 / +0.85 | -3.65 / -2.70 |
| Actin SSIM | 0.0212 | -0.49 / -1.07 | -0.99 / +0.40 | -0.34 / -0.52 | -2.11 / -2.16 |
| Actin PCC | 0.0216 | -1.08 / -0.28 | +0.56 / +0.58 | -1.28 / -1.18 | +0.03 / +0.17 |

- **Small seed std.** Nucleus PCC, Nucleus MAE and both cosine cells have a seed std of 0.0003 to 0.0011, so a small change gives a large z. Example: the ConvNeXt top-3 score of +15.585 includes Nucleus cosine (z +108.55) and Nucleus PCC (z +42.34). The same effect is noted in record 09.
- **ConvNeXt top-3** is above Run A seed 42 in 10 of 14 cells, with a median z of +1.44. Its four lower cells are Nucleus SSIM (z -2.35), Nucleus MAE (z -1.55), Mitochondria MAE (z -0.74) and Mitochondria Euclidean (z -0.73).
- **Specialist** (`lmc_*`, against Run A seed 42, delta and z):

| Cell | Best | Top-3 |
|---|---|---|
| Tubulin SSIM | -0.0546 (z -2.71) | -0.0640 (z -3.17) |
| Tubulin PCC | -0.0093 (z -0.42) | -0.0001 (z 0.00) |
| Actin SSIM | -0.0682 (z -3.22) | -0.0666 (z -3.15) |
| Actin PCC | -0.0774 (z -3.58) | -0.0792 (z -3.67) |

Its 14-cell scores (-321.076 best, -302.834 top-3) are not meaningful, because 10 of the 14 cells are Nucleus and Mitochondria.

### Focus sensitivity (item 5)

`defocus_eval.py` on the focus model and on Run A seed 42:
- **Inputs:** transmitted-light slices moved from the focal plane by -8 to +8 slices.
- **Settings:** the same 120 drawn validation images (seed 0), Hann window with 128 px overlap, no TTA.
- **Images:** 54 of the 120 have all nine offsets for both models and are used. Rows: Nucleus 54, Mitochondria 49, Actin 6, Tubulin 2.

Organelle macro, `off_ssim_dr1` / `off_pcc`:

| Offset | Run A seed 42 | Focus |
|---|---|---|
| -8 | 0.4448 / 0.5642 | 0.4254 / 0.5609 |
| -4 | 0.4756 / 0.5657 | 0.4364 / 0.5751 |
| -2 | 0.4850 / 0.5980 | 0.4452 / 0.5876 |
| -1 | 0.4854 / 0.6037 | 0.4529 / 0.5985 |
| 0 | 0.4825 / 0.6168 | 0.4512 / 0.6028 |
| +1 | 0.4854 / 0.6147 | 0.4488 / 0.5997 |
| +2 | 0.4765 / 0.6079 | 0.4439 / 0.5938 |
| +4 | 0.4726 / 0.5814 | 0.4393 / 0.5725 |
| +8 | 0.4481 / 0.4979 | 0.4232 / 0.5227 |

- **SSIM:** the focus model is lower than Run A at every offset. From offset 0 to ±8 its SSIM drops by 0.0258 and 0.0280, against 0.0377 and 0.0343 for Run A.
- **PCC:** the focus model is higher at -4 and +8 and lower at the other offsets. From offset 0 to +8 its PCC drops by 0.0801, against 0.1189 for Run A.
- **Few rows:** Tubulin (2 rows) and Actin (6 rows) weigh as much in the macro as Nucleus and Mitochondria.
- **Run A rows reused:** the Run A rows were computed on 23 November. Their `defocus_info.json` shows the same checkpoint (`smp_r34_s42_v2/best.pt`), offsets, number of drawn images, window and overlap as the focus run, so they were not computed again.

### Training cost

Colab Tesla T4:

| Run | Parameters | Training | Inference per image | Peak GPU memory |
|---|---|---|---|---|
| Focus | 24.4 M | 10.5 h | 0.48 s | 1.46 GB |
| ConvNeXt | 31.9 M | 11.7 h | 0.85 s | 2.64 GB |
| Balanced | 24.4 M | 10.4 h | 0.49 s | 1.46 GB |
| Specialist | 24.4 M | 4.7 h | 0.50 s | 1.46 GB |
| 512 px | 24.4 M | 10.5 h | 0.51 s | 1.58 GB |

### Code changes in this step

- **ConvNeXt on the T4:** the depthwise convolutions run in float32, because bfloat16 gave a cuDNN error on the T4 (commit `3db0005`).
- **Notebook restarts:** `score_official.py` writes `overview_macro.csv` only when it scores several checkpoints. The notebook now checks `official_score_info.json` to find finished single-checkpoint scores. Before, every restart rescored all checkpoints, with unchanged results thanks to `--resume`.
- **Focus slices:** these are now built only while the focus training is unfinished, because `defocus_eval.py` reads its images from the manifest (commit `1c185d9`).

### Status of the review of 6 December

| Item | Status |
|---|---|
| Decision score (14 cells, 20 cells) | Done, records 09 and 10 |
| Post-processing plan, held-out choice and validation check | Done, records 09 and 11 |
| Item 4 ensemble and mixture weights | Done, records 11 and 12 |
| Focus augmentation (item 5) | Done, this record |
| 512 px crops | Done, this record |
| ConvNeXt-Tiny encoder | Done, this record |
| Balanced sampling | Done, this record |
| Averaging the top 3 checkpoints | Done, this record |
| Tubulin and Actin specialist | Done, this record |
| Housekeeping (BiaPy reference, forum disclosure, dates) | Record 10 |

### Reproducibility

- **Notebook:** `notebooks/lmc2_333_step12_remaining_items.ipynb`, commit `1c185d9`.
- **Training options:** commit `7b04954`.
- **Environment:** torch 2.14.1+cu130, segmentation-models-pytorch 0.6.0, numpy 2.4.6, scikit-image 0.25.2, scipy 1.16.3, pandas 2.2.3, Tesla T4.
