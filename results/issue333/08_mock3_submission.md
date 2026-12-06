## Mock 3 submitted: Grand Challenge result of the final configuration

The Mock 3 package (record 07) now runs on Grand Challenge and has a Best Focus Mock score. The rule of the issue that the final container has passed the Mock phase is met.

### Steps on Grand Challenge (6 December)

- **Model:** `mock3_model.tar.gz` uploaded as the algorithm model (`2a14290a`), 272.3 MB, import completed, active. Container image `6a2ebbf3`, built from tag `v0.3.0` (commit `bba9138`).
- **Try-out job** `9c95cedc` on a synthetic 2048 x 2048 bright-field OME-TIFF, NVIDIA T4: succeeded, four outputs. The log shows the three checkpoints (`smp_r34_s42.pt` epoch 40, `smp_r34_s123.pt` epoch 45, `smp_r34_s456.pt` epoch 47), uint8 output, Hann window, overlap 128, 8x TTA, all three models for every organelle, post-processing `{"Mitochondria": {"gamma": 1.25}}`, and `(2048, 2048) uint16 -> 4 outputs in 15.31 s`. The first try-out was rejected at import because my synthetic file had no TIFF resolution tags (`Voxel width could not be determined`). With the tags added it passed the same panimg check locally and on Grand Challenge.
- **Submission** `fd592dc1` (evaluation `b9044ce5`), Best Focus Mock: succeeded, leaderboard position 23 when read. 2 Mock submissions are left.

### Mock scores against v0.1.0

Both submissions write uint8 outputs. v0.1.0 is the base U-Net seed 42 (record 13 of #323). The Mock phase has two cases, so a single case moves each number a lot.

| Organelle | Metric | v0.1.0 | Mock 3 | Change |
|---|---|---|---|---|
| Nucleus | SSIM | 0.4062 | 0.5405 | +0.1343 |
| Nucleus | PCC | 0.4353 | 0.5134 | +0.0781 |
| Nucleus | MAE | 9,321.09 | 7,170.76 | -23.1 % |
| Nucleus | Euclidean distance | 23,979,539 | 22,134,714 | -7.7 % |
| Nucleus | Cosine distance | 0.4094 | 0.3719 | -0.0375 |
| Mitochondria | SSIM | 0.3468 | 0.4077 | +0.0609 |
| Mitochondria | PCC | 0.2448 | 0.2947 | +0.0499 |
| Mitochondria | MAE | 11,288.30 | 9,752.89 | -13.6 % |
| Mitochondria | Euclidean distance | 27,690,166 | 23,872,673 | -13.8 % |
| Mitochondria | Cosine distance | 0.4201 | 0.3703 | -0.0498 |
| Actin | SSIM | 0.4513 | 0.6209 | +0.1696 |
| Actin | PCC | 0.6192 | 0.6579 | +0.0387 |
| Tubulin | SSIM | 0.1988 | 0.2500 | +0.0512 |
| Tubulin | PCC | 0.1454 | 0.1042 | -0.0412 |

- Every metric improves except Tubulin PCC, which goes down by 0.0412. On the validation split (128 Tubulin images) the ensemble is higher than the base U-Net seed 42 on every organelle's PCC, Tubulin included (record 03, per-organelle PCC of the v0.1.0 pipeline itself was not recorded). The drop comes from the two Mock cases, which cannot show more than that.

### Schedule correction

Record 07 and my earlier comments treated 1 to 13 December as the final test phase, from the timeline image. The organizers changed the dates on the forum on 1 December:

- the debug (Mock) phase is extended to 17 January 2027,
- the final phase runs from 18 January to 31 January 2027, with one submission per task,
- the Mock phase closes after the final phase starts.

I had not checked the forum before calling the package final. The final submission is therefore not made yet. Until 17 January the Mock phase stays open with 2 submissions left.

### Still open

- Item 4 loss (normalized SSIM and PCC terms), validation split, single model without TTA, macro SSIM / PCC (Run A from record 03, item 4 from `notebooks/lmc2_333_step5c_screening.ipynb` and `step5d_loss_seeds`):

| Seed | Item 4 loss | Run A |
|---|---|---|
| 42 | 0.4957 / 0.6582 | 0.4767 / 0.6467 |
| 123 | 0.5031 / 0.6562 | 0.4550 / 0.6607 |
| 456 | still training when last read | 0.4716 / 0.6487 |

  SSIM is higher for both finished seeds, PCC is higher for seed 42 and lower for seed 123. With the new dates seed 456 can be finished, and the three-seed ensemble with 8x TTA can be compared with the Mock 3 package on the validation split before the final.
- Forum disclosure of the ImageNet weights (`smp-hub/resnet34.imagenet`, revision `7a57b34`, through segmentation-models-pytorch 0.6.0): to be posted before the final phase.
