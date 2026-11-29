## Remaining items: code and runs before the freeze

This comment lists, for every item of the proposal comment and the I2I comment, what is done and what is running, so nothing is left out. The runs are prepared as notebooks and start now. Code `120cc52`. All runs keep the Run A setting (ResNet34, ImageNet weights, encoder learning rate 0.1x, held-out selection, Hann 128) and change one thing, unless stated. Results will be posted here.

### Runs

| Notebook | Item | What changes |
|---|---|---|
| [`step5a_resnet50`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step5a_resnet50.ipynb) | I2I comment: larger model of another architecture | Encoder ResNet50 (32.5M parameters against 24.4M), seed 42 |
| [`step5b_resnet34_longer`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step5b_resnet34_longer.ipynb) | Item 6 and I2I comment: longer training from the best checkpoint at a lower rate | Each ResNet34 seed continues from its best.pt for 20 epochs, learning rate 2e-5 with cosine decay, EMA decay 0.999 (`train.py --init-from`) |
| [`step5c_screening`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step5c_screening.ipynb) | Item 4 | SSIM term on per-crop p2 to p99.8 normalized prediction and target, plus a PCC term with beta 0.1, all organelles |
| | Item 4 | Normalized SSIM term for Tubulin and Actin only, plain L1 for Nucleus and Mitochondria |
| | Run C | L1 + 0.2 (1 - SSIM) on the raw output (`--ssim-weight 0.1667`, as the code weights L1 by 1 - w) |
| | Item 10 | 128 px training patches, same inference tiling |
| | Item 11 | BM3D time per image on 2 real validation inputs and on a 2048 x 2048 image |

### After the runs

- [`step6_weights`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step6_weights.ipynb): each ResNet34 seed keeps the longer run only if its held-out score is higher. Then `fit_weights.py` chooses, per organelle on the held-out studies, the weight w in w x mean(ResNet34) + (1 - w) x ResNet50 (w = 0, 0.25, 0.5, 0.75, 1, Mitochondria gamma 1.25 applied after mixing), and the chosen weights are scored on the validation split. Every run is scored on the validation split and drawn on the fixed example set of #323.
- [`step7_final_package`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step7_final_package.ipynb): T4 time of the final ensemble with 8x TTA at 3,000 px, model tarball with a weighted `members.json`, and the end-to-end check of the tarball on 20 real validation images.
- The container reads a weighted `members.json` (`{"Nucleus": {"a.pt": 0.25, "b.pt": 0.75}}`). CI covers it, and on a synthetic case the written file equals the hand-computed weighted mean exactly.

### Status of every item

| # | Item | Status |
|---|---|---|
| 1 | Focal plane | Robust within ±2 slices (record 03). The container logs the OME z fields and a sharpness value of every input. Read at Mock 3 if Grand Challenge shows the log |
| 2 | Pretrained encoder | Done (record 03). ResNet50 in step 5a |
| 3 | Per-organelle members | Done (record 03), ResNet34 ensemble for every organelle. Per-organelle mixture weights with ResNet50 in step 6 |
| 4 | Loss aligned with the metric | Two runs in step 5c |
| 5 | Held-out checkpoint selection | Done, used by every run |
| 6 | EMA, longer training, cosine | In step 5b, applied to the item 2 configuration |
| 7 | Ensemble, TTA, time check | Done (records 01, 03, 05): 34.1 s per 3,000 px case on a T4 with 8x TTA |
| 8 | Modality | Per-modality report done (record 03, DIC weakest). Conditioning not trained, see below |
| 9 | Post-processing | Done (record 04): gamma 1.25 for Mitochondria kept, TV dropped |
| 10 | Patch size | 128 px run in step 5c |
| 11 | BM3D input | Time measured in step 5c, training only if the time fits |
| 12 | Literature review | Done |
| 13 | Mock submission | Mock 3 package checked on 8 real images (PCC of the written uint8 files within 0.0001 of the validation run on the same images). Upload next |
| Run B | SSL encoder | Not run: the issue sets it only if Run A finishes early, which it did not |
| | Fixed example grids | Step 6, for every run |
| | Forum disclosure | ImageNet weights of `smp-hub/resnet34.imagenet` (revision `7a57b34`) and `smp-hub/resnet50.imagenet` (revision `00cb74e`) through segmentation-models-pytorch 0.6.0, to be posted on the forum before the final deadline |

Item 8: the container does not know the modality of an input. A conditioned model needs a modality label read from each input's OME-XML, and the Mock inputs have not shown which fields they carry. FiLM conditioning did not help the base U-Net in #323 Week 3. It is not trained before the freeze.
