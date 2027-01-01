# Gaussian training pilot

This run checks issue #2 on CPU. Its checkpoint is for integration tests only.

| Setting | Observed value |
| --- | --- |
| Source | Official BSDS500. 200 train, 32 validation, 200 test held out. 68 validation images excluded for exact overlap with CBSD68, leaving 232 tiles. |
| Hardware | Intel Core i7-1260P, two PyTorch CPU threads |
| Runtime | Python 3.13.17, torch 2.15.0+cpu, Pillow 13.0.0, NumPy 2.5.5, TensorBoard 2.22.0 |
| Architecture | PR #5 commit 2d09e10. Compact RGB widths 8, 16, 32, 64 with one block per scale. Both attention modules enabled. |
| Sampling | Seed 42, 30 × 30 patches, batch 64. Three full batches per epoch, eight leftover training samples dropped after shuffling. |
| Optimization | Adam, fixed learning rate 0.0001, L1, three epochs, nine updates |
| Selection | Minimum validation L1 over all 32 validation patches at sigma 25 |

| Epoch | Step | Training L1 | Validation L1 |
| ---: | ---: | ---: | ---: |
| 1 | 3 | 0.264779 | 0.233296 |
| 2 | 6 | 0.259518 | 0.229316 |
| 3 | 9 | 0.254738 | 0.225406 |

An earlier pilot used all 100 BSDS500 validation images. The benchmark audit found all 68 CBSD68 images in that validation split. We reserved the five benchmark sets and repeated training and selection from scratch. The 200 training images were unchanged. The earlier pilot is superseded.

The noisy input itself scored 0.077871 on the same validation patches. The pilot's best epoch was 3, but it still increased the error relative to leaving the input unchanged. Do not use these weights for quality benchmarks or HQS.

After stopping at epoch 1 and resuming, all 74 model tensors and the metric history matched a continuous run exactly. TensorBoard contained nine training losses and three validation losses. A separate full-size RGB model completed one CPU Adam update on a single 30 × 30 patch with finite loss 0.120962 and changed weights.

The local run is under `%LOCALAPPDATA%/ARANet/clean_pilot` with best.pt, last.pt, run.json, metrics.jsonl and events/. The manifest is in the adjacent clean_tiles directory. See [training instructions](training.md) to reproduce it.

- Manifest SHA-256 `11cd18abb088b1e9b989bb67ae009f5f22940e3e4ae1e4b2e444c99bb58103c3`
- Pilot best.pt SHA-256 `7db8a4ecda44f62a29a713b0bce9585a63a219545a26690d4b5b9292bebb0fc5`

Production training remains pending. The pilot omits Waterloo, DIV2K and Flickr2K and uses a smaller BSD training split, a compact model and a short CPU schedule. Complete the corpus audit, confirm hardware and the C01 evaluation protocol, then record the full training run and provide its selected weights to the evaluators.
