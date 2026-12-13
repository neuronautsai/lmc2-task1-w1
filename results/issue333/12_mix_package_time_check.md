## Item 3 follow-up: container files for the chosen mixture, time check on a T4

### Container files

`inference.py` already reads two optional files next to the weights:
- `members.json`: a weighted mean of the weight files per organelle.
- `postprocess.json`: a per-organelle gamma.

The new script `make_mix_package.py` writes both from the mixture plan of record 11. For each organelle:
- **Run A:** every file gets weight (1 - mix) / 3.
- **Item 4:** every file gets weight mix / 3.
- **Gamma:** goes to `postprocess.json`.
- **Weight 0:** files are left out, so Actin (mix 0) uses the three Run A files only.

The result, with placeholder file names:

| Organelle | Run A files, weight each | Item 4 files, weight each | Gamma |
|---|---|---|---|
| Nucleus | 1/12 | 1/4 | 1.25 |
| Mitochondria | 1/12 | 1/4 | none |
| Tubulin | 1/6 | 1/6 | none |
| Actin | 1/3 | not used | 1.2 |

Check: the container path (`load_plan`, `predict_ensemble`, `apply_all`) was run on six synthetic predictions of 64 x 80 px, compared with the formula of `mix_cached.py`:

| Quantity | Value |
|---|---|
| Largest difference | 1.8e-7 |
| uint8 pixels that differ, of 20,480 | 1 |

The one differing pixel is a rounding case at a half step.

### Time check

`time_inference.py` on a Colab Tesla T4 (15 GB), the GPU of the Grand Challenge runs:
- **Model:** ResNet34 U-Net with random weights, the same architecture as Run A and item 4. The run time does not depend on the weight values.
- **Image:** one synthetic image of 3,000 x 3,000 px, the largest image side in the training data.
- **Settings:** Hann tiling with 128 px overlap and 8x TTA, as in Mock 3.
- **Runs:** two per setting.

| Models | Seconds per case | Peak GPU memory | Peak RAM |
|---|---|---|---|
| 3 (Mock 3) | 35.0 (min 34.4) | 0.85 GB | 2.21 GB |
| 6 (chosen mixture) | 71.7 (min 70.8) | 1.13 GB | 2.19 GB |

- **3 models:** 35.0 s, close to the 34.1 s of record 05, so the two measurements agree.
- **6 models:** 71.7 s per case, under the limit of 5 minutes per case, and 1.13 GB of GPU memory against the 16 GB limit.
- **Not included:** model loading and file reading and writing. The end-to-end check runs on Grand Challenge itself, as for Mock 3 (record 08).

### Status of the review of 6 December

| Item | Status |
|---|---|
| Decision score (14 cells, 20 cells) | Done, records 09 and 10 |
| Post-processing plan, held-out choice and validation check | Done, records 09 and 11 |
| Item 4 ensemble and mixture weights | Done, records 11 and 12 |
| Focus question (forum) and focus augmentation | Forum answered (record 10). Code and notebook ready, training run not done |
| 512 px crops | Not done, needs a training run |
| ConvNeXt-Tiny encoder | Not done, needs a training run |
| Balanced sampling | Not done, needs a training run |
| Averaging the top 3 checkpoints | Not done |
| Tubulin and Actin specialist models | Not done, needs training runs |
| Housekeeping (BiaPy reference, forum disclosure, dates) | Record 10 |

The open items all need new training runs. The final phase runs from 18 to 31 January 2027, with one submission per task.

### Reproducibility

- **Script:** `make_mix_package.py`.
- **Timing:** `time_inference.py`, commit `e61237d`, torch 2.14.1+cu130.
