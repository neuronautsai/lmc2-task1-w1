## Review of 6 December: held-out decisions for the step 12 models, ConvNeXt mixture, T4 timing, and a correction to record 13

All numbers come from `notebooks/lmc2_333_step13_heldout_convnext_mix.ipynb`.

### Correction to record 13

Record 13 marked items 4 to 9 of the review as done. That was wrong:
- The review asks for each keep decision on the held-out studies first and then on validation. Record 13 scored the step 12 models on validation only.
- Several runs did not follow the review's recipe. The gaps are listed under "Status" below.

This record adds the held-out scores, the item 6 mixture fit and the timing check.

### Held-out scores of the step 12 models

**Setup:**
- Held-out training studies: 205 images, 391 image and organelle rows.
- Single model, no TTA, Hann window with 128 px overlap, uint8 output.
- 14-cell decision score against Run A seed 42. The unit is the held-out standard deviation of each cell over the three Run A seeds, scored the same way. No fallback columns were used.
- The checkpoints were chosen on 100 of these 205 images. The same holds for Run A, so the comparison is like for like, but it is not independent of the selection.

| Model | Decision score, best | Decision score, top-3 | Cells above Run A s42, best / top-3 |
|---|---|---|---|
| Focus | -5.224 | -3.897 | 3 / 1 of 14 |
| ConvNeXt | -1.894 | -0.825 | 7 / 6 of 14 |
| Balanced | +3.045 | +1.706 | 7 / 6 of 14 |
| 512 px | -1.514 | -1.210 | 5 / 4 of 14 |
| Specialist | -67.676 | -68.672 | not meaningful, 10 of 14 cells are Nucleus and Mitochondria |

- **ConvNeXt:** on validation its top-3 was +15.585 (record 13). On the held-out studies it is -0.825. Its Nucleus MAE cell has z -12.77.
- **Balanced, best:** all five Nucleus cells are positive (z +3.60 to +25.92). All five Mitochondria cells are negative (z -0.57 to -2.02).
- **Top-3 averaging:** it raises the held-out score for Focus, ConvNeXt and 512 px, and lowers it for Balanced.

### Item 6: ConvNeXt mixed with the Run A ensemble

**Setup:**
- Group A: the three Run A seeds. Group B: ConvNeXt top-3, the better ConvNeXt checkpoint on the held-out studies.
- 8x TTA, Hann window with 128 px overlap.
- Weight of ConvNeXt per organelle: 0, 0.25, 0.5, 0.75 or 1, each with gamma none, 1.1, 1.2 or 1.25.
- The plan is chosen on the held-out studies (205 images) and checked unchanged on validation (532 images).
- Reference: the Run A ensemble with 8x TTA and no gamma. Unit: the Run A seed standard deviations of records 09 and 11, as in record 11.

Plan chosen on the held-out studies:

| Organelle | ConvNeXt weight | Gamma |
|---|---|---|
| Nucleus | 0.25 | 1.2 |
| Mitochondria | 0.25 | 1.2 |
| Tubulin | 0.5 | none |
| Actin | 0.5 | 1.25 |

Decision score against the Run A ensemble:

| Candidate | Held-out | Validation |
|---|---|---|
| ConvNeXt top-3 alone, 8x TTA | -1.279 (6 of 14 cells up) | +3.327 (9 of 14 cells up) |
| **ConvNeXt mixture, plan above** | **+3.330** (12 of 14 cells up) | **+6.724** (14 of 14 cells up) |
| Record 11 mixture, Run A and item 4 | +2.807 | +3.278 |

Contribution of each organelle to the plan:

| Organelle | Held-out | Validation |
|---|---|---|
| Nucleus | +0.674 | +4.685 |
| Mitochondria | +2.560 | +1.770 |
| Tubulin | +0.030 | +0.210 |
| Actin | +0.066 | +0.060 |

- Every organelle that the plan changes contributes positively on validation, so the plan holds there.
- The review's keep rule is a weight of at least 0.25 and a higher score. The plan gives ConvNeXt 0.25 to 0.5 on every organelle, and the score rises on both splits.
- **Cells with small seed std.** On validation the Nucleus cosine cell has z +29.71, Mitochondria PCC z +14.84 and Nucleus PCC z +12.96. These cells have small seed standard deviations (record 09). The median cell z of the mixture is +1.80 on the held-out studies and +3.35 on validation.
- **Not tested:** a three-way mixture of Run A, item 4 and ConvNeXt.

### T4 timing

- **Setup:** `time_inference.py`, synthetic 3000 x 3000 input, Hann window with 128 px overlap, two runs per setting, Colab Tesla T4.
- **Mixture behind the score:** the 4-model row (Run A and ConvNeXt) is the one that produced the mixture score above.
- **7-model row:** a timing check only, not a scored configuration.

| Models | TTA 1 | TTA 4 | TTA 8 | Peak GPU memory | Peak RAM |
|---|---|---|---|---|---|
| 4: Run A three seeds and ConvNeXt top-3 | 7.7 s | 27.9 s | 59.1 s | 0.98 GB | 2.07 GB |
| 7: Run A, item 4 and ConvNeXt top-3 | 12.6 s | 44.4 s | 96.7 s | 1.26 GB | 2.07 GB |

### Code since record 13

- **`train.py --term-min-range`** (item 3 guard): no SSIM or PCC term on target crops whose p99.8 - p2 range is below the given value. Those crops keep the L1 term. Off by default.
- **`train.py --balanced-sampling organelle_study`** (item 7 as specified): an observed organelle is drawn first, then a study carrying it with weight 1 / sqrt(its images that observe the organelle), then an image of that study.
- **`train.py --organelle-mean-loss`** (item 7): each loss term is averaged per organelle, then over the organelles.
- **Tests:**
  - With these options off, the loss equals the previous loss.
  - The per-organelle average is checked on a known example.
  - The guard leaves only L1 on flat crops.
  - The sampling probabilities match a 200,000-draw simulation of the rule to within 0.01 per study.
- Commits `de0ae5c` and `9da60cd`.

### Status of the review of 6 December

| Item | Status |
|---|---|
| 1. Official evaluator and decision score | Done, records 09 and 10 |
| 2. Gamma refit | Done for the record 11 mixture and for the ConvNeXt mixture (this record) |
| 3. Item 4 loss | Mixture done (record 11). Guard code done, no run with it yet |
| 4. 512 px crops | Held-out -1.514 / -1.210 and validation -9.506 / -3.089. Not kept. The run used the Run A loss, not the item 4 loss |
| 5. Focus augmentation | The forum says test inputs can be off focus (record 10), so the review's rule adopts it. Held-out -5.224 / -3.897, validation -9.462 / -7.159. Not yet in any mixture |
| 6. ConvNeXt-Tiny | Mixture weight 0.25 to 0.5, score up on both splits (this record). The three-seed version is not trained |
| 7. Balanced sampling | The run of record 13 is not the review's recipe. The recipe is now in the code, no run yet |
| 8. Checkpoint selection | Top-3 averaging is scored on both splits. Selection on all 205 held-out images needs new training runs |
| 9. Tubulin and Actin specialists | The run of record 13 trained from ImageNet weights on both organelles together. The review asks for a short low learning rate fine-tune of the best model, per organelle. Not done |
| 10. Housekeeping | Record 10 |

### Reproducibility

- **Notebook:** `notebooks/lmc2_333_step13_heldout_convnext_mix.ipynb`, commit `0467a9d`. The run used the repository at `9da60cd`.
- **Environment:** torch 2.14.1+cu130, segmentation-models-pytorch 0.6.0, Tesla T4.
