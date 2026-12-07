## Review of 6 December, items 5 and 10: what the forum already says, focus augmentation code, step 10 status

### Forum (read on 7 December)

I read the threads of the challenge forum that bear on items 5 and 10 before writing new questions. Two of the three questions of the review are already answered there.

| Question of the review | Forum topic | Answer of the organizers |
|---|---|---|
| Are Task 1 test inputs always at best focus? (item 5) | "Task 1 - Z0" | No. The input "can be at any Z value" of the stack, and the test files do not carry the Z number in their names. The prediction is scored against the fluorescence at its best-focus plane. |
| | "Test set plane sampling: additional info requested" | One transmitted-light image per test case as input. The z deviation of each test image is kept for the analysis of the final paper. |
| Dates (item 10) | "Final test phase: dates and submissions" and "Debug phase extended until January 17, 2027" | Debug (Mock) phase until 17 January 2027. Final phase from 18 to 31 January 2027, one submission per task. The Mock phase closes after the final phase starts. Asked by another participant and not answered yet: the time zone of these dates. |

So the test inputs can be off focus. By the rule of item 5, focus augmentation is adopted in any case, and the forum question is not needed.

Two more points from the topic "Evaluation metrics and normalization":
- **Normalization.** The organizers will return to the first-edition normalization for the Mock and the final evaluation: percentile 2 and 99.8 in floating point, no clipping, no uint16 cast. `lmc_official_metrics.py` already does this, so our evaluator columns stay valid.
- **Metrics and ranking.** An organizer wrote that this year the 5 metrics are used for all organelles. The public `metrics.py` and the Mock leaderboard have MAE, Euclidean and cosine distance for Nucleus and Mitochondria only. The final ranking is the average of the ranks per metric score.

The 14-cell decision score of item 1 follows the public evaluator. If the final ranking uses all 5 metrics for all organelles, it has 20 cells.

### Code

- **`x_mae`, `x_euc`, `x_cos`** (`official_metrics.py`, `metrics_gpu.py`): the evaluator's own formulas applied to every organelle. For Nucleus and Mitochondria they equal `lmc_*`. CPU and GPU agree to 6.3e-15 relative, and `x_*` agrees with the `off_*` columns (same formulas) to 2.9e-15.
- **`decision_score.py --cells 20`** scores all 20 cells. The default stays 14. Rows written before `x_*` existed use `off_*` for Tubulin and Actin, and the output says so. With 14 cells the record 09 numbers are reproduced exactly (-0.626 and +0.442). The `--lmc-only` sweep of record 09 has no distances for Tubulin and Actin, so the 20-cell score refuses it instead of filling in values.
- **`focus_slices.py`** writes, for every training image, up to 4 transmitted-light slices at best focus + d (d from -4 to 4, not 0), half below and half above where the stack allows. Each is normalized with the declared input rule. They are stored as `<stem>_focus.npy` with `focus_index.csv`, and optionally as tar shards on Drive.
- **`train.py --focus-aug-p P --focus-dir DIR`**: with probability P a training crop takes its input from one of these slices, at the same position as the target crop. The targets stay at best focus. With P = 0 the random draws are unchanged.
- **Tests on synthetic stacks:**
  - The slice content equals the normalized TIFF at z_best + d.
  - With focus augmentation off, the training items are identical to the previous `dataset.py`.
  - With P = 1, all 6 crops of an image take their input from an off-focus slice at the target crop position.
  - A one-epoch training run writes `focus_aug_p` and `focus_dir` into the checkpoint config.
- **`notebooks/lmc2_333_step11_focus_aug.ipynb`:**
  1. Builds the slices. This step does not need a GPU.
  2. Trains with the settings of Run A seed 42 (`--config-from`), with `--focus-aug-p 0.5` as the only change.
  3. Scores the validation split as in record 08, and runs `defocus_eval.py` on the same 120 images and offsets as for Run A seed 42.

  Decision rule of item 5: keep it if best-focus validation drops by less than the seed std (about 0.01 SSIM) and the ±4 offsets improve clearly.

### Step 10 (items 2 and 3), running

`notebooks/lmc2_333_step10_val_mix.ipynb` runs on a Colab T4. Colab gives GPUs only intermittently to both accounts, and today's runtime is limited to about 1.5 hours. The notebook resumes from the rows saved on Drive every 50 images.

- **Stage 1:** Run A on the validation split. It was interrupted at 100 of 532 images and continued with the new code, so the later stages also write the `x_*` columns.
- **Next stages:**
  - the validation check of the held-out gamma plan (item 2),
  - the item 4 three-seed ensemble with 8x TTA,
  - per-organelle mix weights between Run A and the item 4 ensemble with `mix_cached.py`, chosen on the held-out studies and checked on validation (item 3).

### Other points of item 10

- **BiaPy reference.** The literature review of this task (`results/literature_review.md`) already cites arXiv 2406.01187 for RUNet and the BiaPy tutorial page for BiaPy. Only the issue body has the wrong link.
- **Forum disclosure of the ImageNet weights** (`smp-hub/resnet34.imagenet`, revision `7a57b34`, through segmentation-models-pytorch 0.6.0): the text is ready and will be posted from the team account.
- **Forum question on the metrics.** Do the final rankings use MAE, Euclidean and cosine distance for Tubulin and Actin as well? The text is ready.
- **"SSIM term on Tubulin and Actin only" run.** It stopped after 2 epochs (record 07). With GPU time this limited, I propose to drop it. The item 4 loss with the SSIM and PCC terms on all organelles covers the same idea and has three seeds.

### My mistakes

In an earlier comment on this issue (item 1 of the first review) I wrote that the Light My Cells 2 pages I read do not state the focal plane of the test inputs. The forum had answered this in the topic "Task 1 - Z0" before that. I had not read the forum, the same mistake as with the dates in record 08. I now read the forum before writing questions or assumptions about the challenge.

### Reproducibility

- **Code:**
  - `f73f253`: `x_*` columns and `--cells 20`.
  - `19462c1`, `f198399`, `937a3c2`, `0c5e926`: focus augmentation.
  - `3bb49da`: step 11 notebook.
- **Tests:** run locally on synthetic data, and the record 09 rows from step 9.
