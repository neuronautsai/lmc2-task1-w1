## Item 7: time check on a T4, and the Mock 3 configuration

`time_inference.py` with the three ResNet34 checkpoints (seeds 42, 123, 456) on a Colab Tesla T4 (15 GB), the GPU of the Grand Challenge runs. It runs the container code path (normalization, Hann tiling with 128 px overlap, TTA, ensemble mean, uint8 conversion) on one synthetic uint16 image of 3,000 x 3,000 px, the largest image side in the training data. One run per setting. Model loading and file reading and writing are not included.

| Setting | Seconds per case | Peak GPU memory | Peak RAM |
|---|---|---|---|
| 3 models, no TTA | 4.6 | 0.82 GB | 2.14 GB |
| 3 models, 4x TTA (flips) | 15.0 | 0.82 GB | 2.20 GB |
| 3 models, 8x TTA (flips and rotations) | 34.1 | 0.85 GB | 2.20 GB |
| 1 model, no TTA, CPU only (4 threads) | 18.9 | | 1.47 GB |

- 8x TTA with three models takes 34.1 s per case against the limit of 5 minutes per case, and well under 1 GB of GPU memory against the 16 GB limit. 8x TTA is used for Mock 3.
- The measurement used torch 2.14.1 on Colab. The container uses the `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` image, so the end-to-end check below runs the real files with model loading included.
- Without a GPU, one model without TTA already takes 18.9 s, so the CPU row is only a fallback reference.

### Mock submission 3

| Part | Value |
|---|---|
| Container | tag `v0.3.0`: image default `LMC2_TTA=8`, otherwise the code of `160be67` (Hann 128 blending, uint8 output, OME z fields and sharpness in the log) |
| Model tarball | `smp_r34_s42.pt`, `smp_r34_s123.pt`, `smp_r34_s456.pt` and `postprocess.json` = `{"Mitochondria": {"gamma": 1.25}}`, built with `mock_check.py build` |
| Local validation macro | SSIM 0.5147, PCC 0.6783 (official-style, 8x TTA, [record 04](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/results/issue333/04_item9_postprocess_validation.md)) |
| Check before upload | `mock_check.py check`: unpacks the tarball, runs `inference.py` on 8 real validation images as the container does, checks every output file (present, input shape, uint8), and reports the wall time per case and the official-style scores of the written files |

`mock_check.py` was tested on synthetic data: tarball contents, member and post-processing plan read by `inference.py`, all outputs present with the input shapes, Actin skipped where it is not observed. The run on real images and the Mock 3 result will be posted here.

### On the I2I CT denoising comment

Already in place: the three-seed ensemble with 8x TTA, now on a pretrained ResNet34 encoder, and checkpoint selection on held-out studies. Not yet tried: a larger model of a different architecture and a mixture with weights chosen on held-out data. Before the freeze on 2 December, as far as GPU time allows: one U-Net on a ResNet50 encoder (deeper and wider than ResNet34, same training rule and held-out selection), then ensemble weights for the ResNet34 and ResNet50 members chosen on the held-out studies, judged against the three-seed spread (SSIM ± 0.0099, PCC ± 0.0076 with 8x TTA), and the same T4 time check. With four or more models and 8x TTA the time grows roughly with the number of forward passes, so it is measured again before any submission.

### Reproducibility

- Code `160be67`. Notebooks: [`notebooks/lmc2_333_t4_timing.ipynb`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_t4_timing.ipynb) (this table), [`notebooks/lmc2_333_step4_mock3_package.ipynb`](https://github.com/neuronautsai/lmc2-task1-w1/blob/main/notebooks/lmc2_333_step4_mock3_package.ipynb) (tarball and check).
- Environment: Colab Tesla T4 15 GB, torch 2.14.1+cu130, 4 CPU threads, segmentation-models-pytorch 0.6.0.

```
python time_inference.py --checkpoint W5/smp_r34_s42_v2/best.pt W5/smp_r34_s123/best.pt W5/smp_r34_s456/best.pt --size 3000 --tta 1 4 8
python time_inference.py --checkpoint W5/smp_r34_s42_v2/best.pt --size 3000 --tta 1 --device cpu
```
