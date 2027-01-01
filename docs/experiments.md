# Gaussian training pilot

This run checks issue #2 on CPU. Its checkpoint is for integration tests only.

| Setting | Observed value |
| --- | --- |
| Source | Official BSDS500. 200 train, 100 validation, 200 held out. 300 tiles, zero rejected train or validation images. |
| Hardware | Intel Core i7-1260P, two PyTorch CPU threads |
| Runtime | Python 3.13.17, torch 2.15.0+cpu, Pillow 13.0.0, NumPy 2.5.5, TensorBoard 2.22.0 |
| Architecture | PR #5 commit 2d09e10. Compact RGB widths 8, 16, 32, 64 with one block per scale. Both attention modules enabled. |
| Sampling | Seed 42, 30 × 30 patches, batch 64. Three full batches per epoch, eight leftover training samples dropped after shuffling. |
| Optimization | Adam, fixed learning rate 0.0001, L1, three epochs, nine updates |
| Selection | Minimum validation L1 over all 100 validation patches at sigma 25 |

| Epoch | Step | Training L1 | Validation L1 |
| ---: | ---: | ---: | ---: |
| 1 | 3 | 0.264779 | 0.234032 |
| 2 | 6 | 0.259518 | 0.230061 |
| 3 | 9 | 0.254738 | 0.226161 |

The noisy input itself scored 0.078019 on the same validation patches. The pilot's best epoch was 3, but it still increased the error relative to leaving the input unchanged. Do not use these weights for quality benchmarks or HQS.

After stopping at epoch 1 and resuming, all 74 model tensors and the metric history matched a continuous run exactly. TensorBoard contained nine training losses and three validation losses. A separate full-size RGB model completed one CPU Adam update on a single 30 × 30 patch with finite loss 0.120962 and changed weights.

The local run is under `%LOCALAPPDATA%/ARANet/pilot` with best.pt, last.pt, run.json, metrics.jsonl and events/. The manifest is in the adjacent tiles directory. See [training instructions](training.md) to reproduce it.

- Manifest SHA-256 `99e9737507597045cff199c670879e550457ccbc0695d6d09f58723174f4fda3`
- Pilot best.pt SHA-256 `37740759778648a7e0fb962df2404769cd96cae9c3022347d6c591329cee78ab`

Production training remains pending. The pilot omits Waterloo, DIV2K and Flickr2K and uses a smaller BSD training split, a compact model and a short CPU schedule. Complete the corpus audit, confirm hardware and the C01 evaluation protocol, then record the full training run and provide its selected weights to the evaluators.
