# Gaussian denoising evaluation

## Inputs and split audit

The evaluator expects Python 3.13, the versions in requirements-eval.txt and the architecture from [PR #5](https://github.com/elmenhiikram/aranet/pull/5). The training manifest and checkpoints follow [PR #6](https://github.com/elmenhiikram/aranet/pull/6). Keep images and run directories outside the repository.

| Dataset | Images | Mode | Sigma in 8-bit units |
| --- | ---: | --- | --- |
| Set12 | 12 | Gray | 15, 25, 30, 50 |
| BSD68 | 68 | Gray | 15, 25, 30, 50 |
| Kodak24 | 24 | RGB | 25, 50 |
| CBSD68 | 68 | RGB | 25, 50 |
| Urban100 | 100 | RGB | 25, 50 |

The first four sets come from [FFDNet](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets). Urban100 uses [CUrban100](https://github.com/majedelhelou/denoising_datasets/tree/58234876fef6f1b56306705c78dfd40cdb837b86/CUrban100). The downloader verifies the source Git blob identifier for every file. Check original terms before reuse.

Fetch the images before preparing training tiles, then include them in the exclusion pool. File order is lexicographic within each dataset. The manifest rejects unexpected counts, duplicates within a set and decoded RGB matches to training or validation sources. BSD68 and CBSD68 are separate grayscale and color protocols. Check source identities separately for transformed copies. Each checkpoint is tied to its own training manifest.

## Commands

Run from the repository root in PowerShell. The local training environment exposes the pinned ARANet model while PR #5 is open.

```powershell
$work = Join-Path $env:LOCALAPPDATA "ARANet"
$py = "$work/venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
& $py -m pip install -r requirements-eval.txt
& $py -m unittest discover -s tests -v
& $py -m aranet.eval.fetch "$work/benchmarks"
& $py -m aranet.eval.benchmarks "$work/benchmarks" "$work/clean_tiles/manifest.json" "$work/benchmark_manifest.json"
& $py -m aranet.eval.gaussian "$work/benchmarks" "$work/benchmark_manifest.json" "$work/gray_pilot/best.pt" "$work/preview_gray" --limit 1
& $py -m aranet.eval.gaussian "$work/benchmarks" "$work/benchmark_manifest.json" "$work/clean_pilot/best.pt" "$work/preview_rgb" --limit 1
```

Use a fresh output directory. Remove the limit and provide trained grayscale and RGB checkpoints for full runs. These would produce 320 grayscale and 384 RGB measurements. Each run exports image-level and mean CSV files, a JSON record with checkpoint digest and settings, and labeled panels for the first image at each noise level.

## Protocol

Pillow applies EXIF orientation and decodes RGB. Grayscale uses Pillow L conversion. Divide by 255 and preserve full resolution. Each image receives independent Gaussian noise from a NumPy generator seeded with the first eight SHA-256 bytes of the seed, dataset, filename and sigma joined with slashes. The default seed is 42. Condition the model on sigma divided by 255. Clip only at scoring and display time.

PSNR uses unit range and one MSE across all pixels and channels. Identical images return positive infinity. SSIM uses an 11 × 11 Gaussian window with standard deviation 1.5, population covariance and constants 0.01² and 0.03². Exclude the five-pixel window border and average over the remaining positions and channels. Compare against scikit-image with matching settings. Aggregate image scores using the arithmetic mean.

## Remaining experiments

SIDD and OPPO_R11 require paired, registered noisy and clean images. Verify scene and crop identifiers, dimensions and color encoding before scoring. No paired files were supplied for this run. Keep the same trained weights without fine-tuning and record the noise-map convention.

For the attention study, train all four CSA/FSA combinations with matched initial seeds, splits, optimization and duration. Benchmark at sigma 25 using Set12 and BSD68. Report trainable parameters and synchronized latency with input resolution, device, precision, batch size and warm-up count. Disabling attention in a checkpoint trained with both modules would change the experiment.
