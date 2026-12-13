## Review of 6 December, items 2 and 3: post-processing plan on the validation split, item 4 ensemble and mixture weights

All numbers come from `notebooks/lmc2_333_step10_val_mix.ipynb`.

**Setup** (the same as record 09):
- 8x TTA, Hann window with 128 px overlap, uint8 output as the container writes it.
- Organizers' evaluator columns (`lmc_*`).
- 14-cell decision score against the Run A ensemble, with the Run A seed standard deviation of each cell as the unit.

**Data:**
- Validation split: 532 images, 1,189 image and organelle rows.
- Held-out training studies: 205 images, 391 rows.

**Models:**
- **Run A:** the three ResNet34 seeds of record 09.
- **Item 4 ensemble:** the three seeds trained with the item 4 loss (42, 123, 456).
- **Mixture:** per organelle, (1 - w) times the Run A ensemble plus w times the item 4 ensemble, w in {0, 0.25, 0.5, 0.75, 1}, each with gamma none, 1.1, 1.2 or 1.25.

### Item 2: the held-out gamma plan on the validation split

The plan chosen on the held-out studies in record 09 is:

```
{"Nucleus": {"gamma": 1.1}, "Mitochondria": {"gamma": 1.1}, "Actin": {"gamma": 1.2}}
```

On the validation split, the contribution of each organelle to the decision score is:

| Organelle | Setting | Contribution |
|---|---|---|
| Nucleus | gamma 1.1 | +0.530 |
| Mitochondria | gamma 1.1 | +0.340 |
| Tubulin | none | 0 |
| Actin | gamma 1.2 | +0.056 |
| **Total** | | **+0.926** |

Every organelle the plan changes has a positive contribution, so the choice holds on the validation split.

Decision score against the Run A ensemble on the validation split:

| Candidate | Decision score |
|---|---|
| Mock 3 plan (gamma 1.25 on Mitochondria) | +0.546 |
| Held-out gamma plan | +0.929 |

The Mock 3 plan scores +0.546 here and -0.626 on the held-out studies (record 09). On the held-out studies its cosine-distance cell for Mitochondria had z -14.74. On the validation split that cell has z +1.07.

The gamma plan total is +0.926 in the `--check-plan` output and +0.929 in the comparison. The comparison reads the rows of `mix_cached.py` (mixture weight 0), which recomputes the predictions.

### Item 3: item 4 ensemble and mixture weights, chosen on the held-out studies

Decision score against the Run A ensemble on the held-out studies:

| Candidate | Decision score |
|---|---|
| Mock 3 plan | -0.627 |
| Held-out gamma plan | +0.441 |
| Item 4 ensemble alone (w = 1, no gamma) | +2.230 |
| **Chosen mixture** | **+2.807** |

Scoring the item 4 ensemble with `score_official.py` against the Run A ensemble rows of record 09 gives +2.235, which agrees with the cached path.

The chosen mixture is the setting with the largest contribution for each organelle (full table in `plan_mix_heldout/contribution.csv`):

```
{"Nucleus": {"mix": 0.75, "gamma": 1.25}, "Mitochondria": {"mix": 0.75}, "Tubulin": {"mix": 0.5}, "Actin": {"gamma": 1.2}}
```

Contribution of a few settings per organelle, held-out studies:

| Setting | Nucleus | Mitochondria | Tubulin | Actin |
|---|---|---|---|---|
| gamma 1.1 | +0.357 | +0.062 | -0.095 | +0.011 |
| gamma 1.2 | +0.341 | -0.037 | -0.092 | **+0.022** |
| mix 0.5 | +0.760 | +1.465 | **+0.022** | -0.004 |
| mix 0.75 | +0.898 | **+1.565** | +0.003 | -0.010 |
| mix 0.75, gamma 1.25 | **+1.198** | +0.482 | -0.163 | -0.011 |
| mix 1 | +0.983 | +1.260 | +0.006 | -0.020 |

Per cell, held-out studies (delta against the Run A ensemble, z in seed standard deviations):

| Cell | Item 4 delta | Item 4 z | Mixture delta | Mixture z |
|---|---|---|---|---|
| Nucleus SSIM | +0.0264 | +6.98 | +0.0360 | +9.54 |
| Nucleus PCC | +0.0045 | +1.12 | +0.0021 | +0.51 |
| Nucleus MAE | -0.0111 | +3.18 | -0.0171 | +4.89 |
| Nucleus Euclidean | -26.77 | +1.99 | -41.63 | +3.10 |
| Nucleus cosine | -0.0017 | +0.50 | +0.0042 | -1.26 |
| Mitochondria SSIM | +0.1049 | +4.40 | +0.0767 | +3.22 |
| Mitochondria PCC | +0.0091 | +3.98 | +0.0148 | +6.44 |
| Mitochondria MAE | -0.0676 | +3.16 | -0.0541 | +2.53 |
| Mitochondria Euclidean | -149.22 | +3.09 | -121.28 | +2.51 |
| Mitochondria cosine | -0.0027 | +3.02 | -0.0065 | +7.22 |
| Tubulin SSIM | +0.0250 | +1.06 | +0.0113 | +0.48 |
| Tubulin PCC | -0.0079 | -0.97 | -0.0014 | -0.18 |
| Actin SSIM | +0.0163 | +0.75 | +0.0083 | +0.38 |
| Actin PCC | -0.0344 | -1.03 | -0.0024 | -0.07 |
| **Decision score** | | **+2.230** | | **+2.807** |

The choice on the held-out studies is optimistic, because the same rows choose the setting and score it. The validation split below checks it.

### Item 3: the same choice on the validation split

The mixture plan is applied unchanged. Contribution per organelle:

| Organelle | Setting | Contribution |
|---|---|---|
| Nucleus | mix 0.75, gamma 1.25 | +2.839 |
| Mitochondria | mix 0.75 | +0.349 |
| Tubulin | mix 0.5 | +0.034 |
| Actin | gamma 1.2 | +0.056 |
| **Total** | | **+3.278** |

Every organelle has a positive contribution.

Decision score against the Run A ensemble on the validation split:

| Candidate | Decision score |
|---|---|
| Mock 3 plan | +0.546 |
| Held-out gamma plan | +0.929 |
| Item 4 ensemble alone | +2.278 |
| **Chosen mixture** | **+3.278** |

`score_official.py` rows give +2.275 for the item 4 ensemble against the Run A ensemble.

Per cell, validation split:

| Cell | Item 4 delta | Item 4 z | Mixture delta | Mixture z |
|---|---|---|---|---|
| Nucleus SSIM | +0.0145 | +2.20 | +0.0503 | +7.62 |
| Nucleus PCC | +0.0077 | +5.05 | +0.0066 | +4.30 |
| Nucleus MAE | -0.0068 | +6.85 | -0.0156 | +15.67 |
| Nucleus Euclidean | -19.46 | +5.71 | -34.06 | +9.99 |
| Nucleus cosine | -0.0042 | +11.01 | -0.0008 | +2.18 |
| Mitochondria SSIM | +0.0038 | +0.19 | +0.0050 | +0.25 |
| Mitochondria PCC | -0.0006 | -0.53 | +0.0034 | +2.92 |
| Mitochondria MAE | -0.0114 | +0.57 | -0.0077 | +0.39 |
| Mitochondria Euclidean | -32.07 | +0.70 | -22.22 | +0.48 |
| Mitochondria cosine | +0.0010 | -0.50 | -0.0016 | +0.84 |
| Tubulin SSIM | -0.0137 | -0.63 | -0.0061 | -0.28 |
| Tubulin PCC | +0.0080 | +0.38 | +0.0161 | +0.76 |
| Actin SSIM | +0.0076 | +0.43 | +0.0153 | +0.87 |
| Actin PCC | +0.0122 | +0.46 | -0.0024 | -0.09 |
| **Decision score** | | **+2.278** | | **+3.278** |

- **The mixture is the best candidate on both splits:** +2.807 on the held-out studies and +3.278 on the validation split.
- **Cells:** 12 of the 14 cells improve on the validation split. Tubulin SSIM (z -0.28) and Actin PCC (z -0.09) are lower, both within one seed standard deviation.
- **Nucleus carries most of the gain on the validation split** (+2.839 of +3.278). On the held-out studies, Mitochondria contributes the most (+1.565, Nucleus +1.198).

### GPU check

The Colab GPU changed between sessions (T4 and L4). To measure the effect, the Run A held-out rows of record 09 were compared with the same models and images recomputed on an L4:

| Column | Mean abs. difference | Median | 99th percentile | Max |
|---|---|---|---|---|
| lmc_ssim | 0.00025 | 0.00008 | 0.0044 | 0.091 |
| lmc_pcc | 0.00004 | 0.00002 | 0.0004 | 0.0009 |

- **Outlier:** only one of 1,564 rows differs by more than 0.01 in SSIM: Study 56, image 2256, Nucleus, gamma 1.25.
- **Decision score:** the recomputed rows against the record 09 rows give +0.004. The GPU does not change any of the comparisons above.

### Notes

- In `postprocess.py --lmc-only`, the script's own "chosen per organelle" line and its `off_*` tables are NaN, because `off_*` columns are not computed in that mode. The choice is made by `decision_score.py`, so the results are not affected. The output is misleading and needs a fix.
- **Predictions recomputed:** the prediction caches were on the Colab local disk and were lost each time the runtime disconnected, so predictions were recomputed several times.

### Proposal for the final submission

The chosen mixture uses six checkpoints: Run A and item 4, three seeds each. Before it goes into a submission, `time_inference.py` measures the run time on a T4.

### Reproducibility

- **Code:** commit `526442f`.
- **Results:** `step10_results.tgz` on Drive (`outputs/w5/`).
- **Package versions:** torch 2.14.1+cu130, numpy 2.4.6, scikit-image 0.25.2, scikit-learn 1.6.1, scipy 1.16.3.
