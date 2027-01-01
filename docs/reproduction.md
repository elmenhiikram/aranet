# Non-blind restoration with ARANet

This branch implements issue #4. It follows [Hafsi, Ignammas and Ghazdali, Information Sciences 754, 123741](https://doi.org/10.1016/j.ins.2026.123741), equations 5–8, 11–12 and 14, with the explicit solver choices below. See the [pilot results](restoration-results.md) for observations and limitations.

## Install and test

Use Python 3.13 from the repository root. The core tests need no weights or image downloads. The commands below use PowerShell.

```powershell
$work = Join-Path $env:LOCALAPPDATA "ARANet-restoration"
python -m venv "$work/venv"
$py = "$work/venv/Scripts/python.exe"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
& $py -m pip install -r requirements-restoration.txt
& $py -m unittest discover -s tests -p "test_restoration*.py" -v
```

If the other PRs are still open, fetch their pinned model and metric modules separately. Extracting only these files keeps the branch diff independent. Skip the next block once both modules are present in the checkout.

```powershell
git fetch origin
git archive --format=zip -o "$work/model.zip" 2d09e10 aranet/models
git archive --format=zip -o "$work/eval.zip" d39d297 aranet/eval/metrics.py aranet/eval/fetch.py
Expand-Archive "$work/model.zip" "$work/dependencies" -Force
Expand-Archive "$work/eval.zip" "$work/dependencies" -Force
$env:PYTHONPATH = "$work/dependencies"
```

## Inputs and checkpoint handoff

Run the following commands to fetch the pinned inputs outside Git. The restoration downloader checks SHA-256. The benchmark downloader checks Git blob IDs. Retain publisher licenses and access restrictions.

```powershell
& $py -m aranet.restoration.assets "$work/restoration_assets"
& $py -m aranet.eval.fetch "$work/benchmarks"
```

- [DPIR](https://github.com/cszn/DPIR/tree/15bca3fcc1f3cc51a1f99ccf027691e278c19354) supplies the Set5 originals, Set3C, Levin09.mat and kernels_12.mat. The latter matches [USRNet](https://github.com/cszn/USRNet/blob/7e4338ff33d8e897c4229dcc224c1f3ecb12d8e6/kernels/kernels_12.mat) byte for byte. Set12 and BSD68 come from [FFDNet](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets).
- Obtain the selected grayscale and RGB checkpoints from [PR #6](https://github.com/elmenhiikram/aranet/pull/6). Use only trusted weights with model_config, model_state_dict, epoch and manifest_sha256. The runner loads weights strictly with weights_only enabled, switches to evaluation mode and uses no task-specific fine-tuning.
- To repeat the pilot, use the corrected BSDS500 split in PR #6 and the compact config twice, with image_channels 1 then 3. Use seed 42 and three epochs. Save the two best.pt files under gray_pilot and clean_pilot respectively. Keep the manifest and verify all benchmark references are excluded before training. Raw files and weights are external to Git.

## Run

```powershell
$inputs = @(
  "--assets", "$work/restoration_assets",
  "--benchmarks", "$work/benchmarks",
  "--gray", "$work/gray_pilot/best.pt",
  "--rgb", "$work/clean_pilot/best.pt",
  "--config", "configs/restoration.json"
)
& $py -m aranet.eval.restoration @inputs --output "$work/smoke" --limit 1
& $py -m aranet.eval.restoration @inputs --output "$work/full"
```

Each destination must be new. Smoke mode keeps all six named cases and the first image of each dataset for every grid setting. The complete run writes 1,002 cases. The runner checks file counts and fails on missing inputs. For full checkpoints, replace both paths and choose a fresh output. Use `--device cuda` only on a compatible installation.

- run.json records the schedule, runtime, kernel hashes, model configurations and checkpoint provenance.
- cases.csv records each input hash, image size, channels, degradation, seed, initial and restored metrics, and per-iteration diagnostics. summary.csv averages image scores within each setting.
- Six local PNG strips show the initial estimate, restored output and reference from left to right. No reference image enters the solver.

## Numerical contract

**Operators.** Inputs are real NCHW float32 or float64 tensors in normalized image units. Identity preserves the input. Convolution uses an odd nonnegative point-spread function normalized to unit sum and shifted so the kernel center is at index zero. The blur is circular, independently per channel. Forward multiplication uses its Fourier transform K and the adjoint uses its complex conjugate. The solver preserves the original shape even at odd widths.

**HQS.** Each step solves the data subproblem first, then calls ARANet on the new estimate with a constant N×1×H×W map of sqrt(lambda / mu). The inputs are already normalized. No second division by 255 is applied. Return the final prior output. The pilot uses two iterations, lambda 0.0016 and geometric mu from 0.04 to 0.64, giving effective sigma 0.2 then 0.05. These are configurable CPU pilot choices. No padding, multi-offset averaging or intermediate clipping is applied.

**Deblurring.** Start from the noisy observation. Equation 12 is implemented as the real inverse FFT of (conj(K)Y + mu Z) / (|K|² + mu). Mu is the equation's alpha for our unweighted data term. Set5 Woman, Bird and Butterfly are converted to grayscale. The one-based Levin indices are 6, 4 and 3. The HDF5 MATLAB arrays are transposed to restore MATLAB orientation. Interpret 2%, 4% and 6% as Gaussian standard deviations 0.02, 0.04 and 0.06 of unit range.

**Super-resolution.** Crop only the bottom and right edges to multiples of 2 or 3. Apply circular blur, then sample the upper-left pixel of each block. The adjoint inserts zeros at unsampled locations and applies the blur adjoint. Phase is configurable. Initialize by bicubic interpolation with align_corners disabled. The Gaussian grid uses standard deviations 2, 3 and 7.65 pixels. Truncate at ceil(3 sigma) on each side. Section 5.4 labels 0.01 and 0.05 as variances, so the generator takes their square roots. Table 4 uses the separate one-based USRNet kernels 2, 4 and 8 at scale 2. The example noise variance is unspecified and set to 0.01.

The SR solver uses four regularized back-projection steps per data update. With x initialized to z, subtract step_size times [Hᵀ(Hx − y) + mu(x − z)] / (1 + mu). This explicitly accounts for decimation, which equation 15 leaves ambiguous. For normalized blur and sampling, the squared operator norm is at most one. Use a relaxation in (0, 2), default 1. Stop early when the maximum absolute change is at most 1e-6. Set tolerance to zero to use every step.

**Scoring.** Draw iid Gaussian noise on CPU using a seed derived from the first eight SHA-256 bytes of the run seed, task, dataset, file, scale, kernel family, kernel parameter and variance. Use [PR #7](https://github.com/elmenhiikram/aranet/pull/7) for unit-range PSNR and SSIM. Clip estimates only for reporting. Evaluate all channels, with no extra border shaving beyond the valid 11×11 SSIM window. Scores are arithmetic means over images. The exact paper schedules, random draws, preprocessing and weights are unavailable, so direct reproduction claims are premature.
