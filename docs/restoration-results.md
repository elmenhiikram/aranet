# ARANet restoration pilot

## What the CPU run established

All 1,002 experiments completed using the two compact epoch-3 denoisers from the corrected BSDS500 pilot. Higher PSNR indicates lower squared error. **None of the 1,002 reconstructions improved PSNR over the initial estimate.** These weights are unsuitable for final image-quality claims. The data solver and the learned prior have separate tests. Passing the numerical checks does not establish that the prior removes noise.

The pilot used two CPU threads on an Intel i7-1260P, Python 3.13.17, PyTorch 2.15.0+cpu and seed 42. An exact decoded-RGB audit found no matches between the 86 distinct source files and the 200 training or 32 validation images. The audit cannot rule out transformed duplicates.

## Published examples and measurements

Cells give PSNR in dB followed by SSIM. For deblurring the initial image is the degraded observation. For super-resolution it is bicubic upsampling of the degraded input. The last column transcribes the ARANet rows of [Hafsi et al., Tables 3 and 4](https://doi.org/10.1016/j.ins.2026.123741). The named public files and kernels were available. Their exact match to the authors' original preprocessing is unverified. The pilot uses different weights, a short schedule and an assumed noise variance for Table 4. No matched-protocol deltas are claimed.

| Table | Image | Kernel ID | Initial | Restored pilot | Published |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 | Woman | 6 | 17.16 / 0.4138 | 8.36 / 0.4198 | 19.70 / 0.7424 |
| 3 | Bird | 4 | 18.33 / 0.2408 | 6.81 / 0.1786 | 32.37 / 0.9163 |
| 3 | Butterfly | 3 | 17.55 / 0.3831 | 7.82 / 0.4065 | 26.55 / 0.8992 |
| 4 | Butterfly | 2 | 18.86 / 0.4484 | 12.75 / 0.2603 | 30.36 / 0.9589 |
| 4 | Leaves | 4 | 16.54 / 0.4317 | 7.64 / 0.2436 | 30.14 / 0.9681 |
| 4 | Starfish | 8 | 18.89 / 0.2773 | 13.25 / 0.1461 | 27.99 / 0.8902 |

## Gaussian super-resolution grid

Each image contributes six cases per scale, combining three Gaussian widths and two noise variances. Each cell averages case scores. The three additional Table 4 cases use numbered kernels and are excluded from these means.

| Dataset | Scale | Cases | Bicubic PSNR / SSIM | Pilot PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: |
| Set12 | 2 | 72 | 16.11 / 0.1415 | 6.58 / 0.2648 |
| Set12 | 3 | 72 | 15.96 / 0.1592 | 6.30 / 0.2832 |
| Set3C | 2 | 18 | 14.56 / 0.1912 | 10.34 / 0.1137 |
| Set3C | 3 | 18 | 14.35 / 0.1993 | 10.17 / 0.1096 |
| BSD68 | 2 | 408 | 16.34 / 0.1276 | 6.01 / 0.1784 |
| BSD68 | 3 | 408 | 16.23 / 0.1446 | 5.67 / 0.1946 |

## Reproduction records

- [Run configuration, version and checkpoint hashes](../results/restoration/run.json)
- [Per-case metrics, image digests, sampling seeds and HQS diagnostics](../results/restoration/cases.csv)
- [All 42 settings and means](../results/restoration/summary.csv)
- [Setup, data sources and numerical choices](reproduction.md)

The integration check combined commits 2d09e10, 5059181 and d39d297 with the restoration code in an isolated directory. All 45 tests passed. The 42 smoke cases matched the corresponding complete-run records exactly. The full run used six named examples and 996 grid cases. Every score was finite.

## Remaining work

The full-capacity checkpoint handoff from issue #2 is pending. Repeat the experiment with those approved weights, keeping inputs and settings fixed. The final project assessment also needs member 3's full Gaussian, paired real-noise and ablation results. Independent review and merging of all four PRs are still required.
