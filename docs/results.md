# Evaluation pilot

The two compact models each saw nine optimizer updates. One image per dataset was evaluated at each requested sigma. This is a pipeline check. PSNR fell below the noisy baseline in all 14 cases. The results cannot be used to estimate performance on an entire benchmark.

Each cell lists PSNR in dB followed by SSIM. The last column reproduces the ARANet row of Table 1 from [Hafsi, Ignammas and Ghazdali, Information Sciences 754, 123741](https://doi.org/10.1016/j.ins.2026.123741). A dash indicates no matching row. Deltas are omitted because the data coverage, model capacity and training protocol differ.

| Dataset | Sigma | Noisy pilot | Restored pilot | Published Table 1 |
| --- | ---: | ---: | ---: | ---: |
| BSD68 | 15 | 24.79 / 0.728 | 10.17 / 0.506 | — |
| BSD68 | 25 | 20.51 / 0.537 | 9.94 / 0.401 | 28.23 / 0.819 |
| BSD68 | 30 | 19.01 / 0.464 | 9.80 / 0.358 | — |
| BSD68 | 50 | 15.08 / 0.284 | 9.15 / 0.242 | 25.33 / 0.701 |
| Set12 | 15 | 24.87 / 0.502 | 9.83 / 0.471 | — |
| Set12 | 25 | 20.57 / 0.350 | 9.77 / 0.350 | — |
| Set12 | 30 | 19.04 / 0.303 | 9.76 / 0.304 | — |
| Set12 | 50 | 14.89 / 0.192 | 9.59 / 0.189 | — |
| CBSD68 | 25 | 20.53 / 0.534 | 13.89 / 0.348 | 31.98 / 0.893 |
| CBSD68 | 50 | 15.12 / 0.280 | 12.67 / 0.202 | 28.84 / 0.814 |
| Kodak24 | 25 | 20.27 / 0.494 | 12.91 / 0.319 | 33.02 / 0.894 |
| Kodak24 | 50 | 14.59 / 0.248 | 11.93 / 0.180 | 30.00 / 0.824 |
| Urban100 | 25 | 20.75 / 0.389 | 12.94 / 0.257 | 32.80 / 0.933 |
| Urban100 | 50 | 15.14 / 0.192 | 11.93 / 0.148 | 29.87 / 0.892 |

## Provenance

The audit found 68 CBSD68 images in the initial BSDS500 validation split. After excluding those images, both pilots used 200 training and 32 validation sources. There were zero exact decoded RGB matches between these sources and the 272 benchmark inputs. No test scores were used to select checkpoints.

The RGB pilot follows PR #6. The grayscale pilot uses the same compact configuration with image_channels set to 1. Both used epoch 3 and seed 42 on CPU. Inputs were Set12/01.png, BSD68/test001.png, CBSD68/101085.png, Kodak24/kodim01.png and Urban100/img_001.png. See [the protocol](benchmarks.md) and the local eval_gray and eval_pilot folders under %LOCALAPPDATA%/ARANet for per-image records and panels.

| File | SHA-256 |
| --- | --- |
| Benchmark manifest | 7e71cecb49fddd5b929a591654d9e625cb28f16e25c7d53fb2724dadaf41407e |
| Grayscale pilot | 553b1722058c4c03488a85b63512c8b252c4caede9c7ee1e6d8e9bcf899583f5 |
| RGB pilot | 7db8a4ecda44f62a29a713b0bce9585a63a219545a26690d4b5b9292bebb0fc5 |
