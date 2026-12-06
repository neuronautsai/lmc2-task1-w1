## Results since 29 November: longer training, loss aligned with the metric, Mock 3 package check

Pretrained backbones were tried: Run A is a U-Net on an ImageNet-pretrained ResNet34 (record 03). With the same data and held-out selection it gains +0.0615 macro SSIM and +0.0437 PCC over the base U-Net (seed 42: 0.4767 / 0.6467 against 0.4152 / 0.6030), and its three-seed ensemble with 8x TTA reaches 0.5009 / 0.6774 on the validation split. Every run below starts from that configuration.

### Held-out scores of the new runs

Checkpoint score that train.py uses for selection: mean of official-style macro SSIM and PCC on 100 images of the held-out training studies (studies 7, 8, 16, 30, 56, 66, 74, 83), best epoch. Read from `history.csv` of each run on 30 November.

| Run | Change from Run A | Seeds | Held-out score | Best epoch / epochs |
|---|---|---|---|---|
| Run A (reference) | none | 42 / 123 / 456 | 0.4743 / 0.4676 / 0.4687 | 40, 45, 47 of 50 |
| Longer training (item 6, I2I comment) | continued from best.pt, 20 epochs, lr 2e-5 cosine, EMA 0.999 | 42 / 123 / 456 | 0.4659 / 0.4632 / 0.4649 | 1, 2, 1 of 20 |
| Loss aligned with the metric (item 4) | L1 + normalized SSIM term (w 0.1667) + PCC term (beta 0.1) | 42 | **0.5068** | 44 of 50 |
| Item 4, SSIM term on Tubulin and Actin only | as above without PCC, SSIM term for T and A | 42 | 0.3313 | 2, not finished |

- **Longer training does not help.** For every seed the continued run peaks at epoch 1 or 2 and stays below its starting checkpoint (-0.0084, -0.0044, -0.0038). The first runs keep their checkpoints. The comparison takes the best of 50 noisy epochs for the first runs and of 20 for the continued ones, which favours the first runs somewhat, but the early peak and the decline point the same way.
- **The loss aligned with the metric is the largest gain so far:** +0.0325 over Run A seed 42 on the held-out studies, while the three Run A seeds differ by at most 0.0067. Following the rule of the issue, the configuration is being trained with seeds 123 and 456 (`notebooks/lmc2_333_step5d_loss_seeds.ipynb`), and the three seeds are scored on the validation split before it can replace Run A.
- ResNet50, Run C, the 128 px patch run and the BM3D timing were not completed before the freeze, because of GPU time. They are not part of the final submission.

### Mock 3 package, end-to-end check on real images

`mock_check.py` on a Colab T4 (`notebooks/lmc2_333_step4_mock3_package.ipynb`, commit `bba9138`, container code of tag `v0.3.0`):

- Model tarball (272.3 MB): `smp_r34_s42.pt`, `smp_r34_s123.pt`, `smp_r34_s456.pt` and `postprocess.json` = `{"Mitochondria": {"gamma": 1.25}}`, sha256 `0e8d84e2b7ae690be2a356377bcd42a95be2c3a79c57d965b432cb1d2b0fde82`.
- `inference.py` on the first 8 validation inputs (Study 2, 1,024 px), 8x TTA: every output present, input shape, uint8. 54.9 s for 8 cases, 6.9 s per case with model loading.
- Scores of the written uint8 files against the same images scored earlier from float predictions:

| Same 8 images | Nucleus SSIM / PCC | Mitochondria SSIM / PCC |
|---|---|---|
| Container, uint8 files | 0.2624 / 0.6973 | 0.3971 / 0.6625 |
| Validation run, float predictions | 0.2666 / 0.6974 | 0.3878 / 0.6625 |

PCC agrees to 0.0001, so the container uses the same models, channel order and post-processing. SSIM moves by -0.0042 and +0.0093 from the uint8 rounding of the output.

### Final configuration

The final submission uses the Mock 3 package (three ResNet34 seeds, 8x TTA, gamma 1.25 on Mitochondria, uint8, container `v0.3.0`), validation macro SSIM 0.5147 and PCC 0.6783 (record 04). The item 4 ensemble replaces it only if all three seeds finish and score higher on the validation split before the submission.
