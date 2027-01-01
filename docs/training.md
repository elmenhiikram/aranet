# ARANet training

## Environment

Use Python 3.13. The reference CPU run used Python 3.13.17 on Windows. The model comes from [PR #5](https://github.com/elmenhiikram/aranet/pull/5). Until it lands on main, expose only its model directory in the training environment. The following commands assume PowerShell in the repository root.

```powershell
$work = Join-Path $env:LOCALAPPDATA "ARANet-reproduction"
python -m venv "$work/venv"
$py = "$work/venv/Scripts/python.exe"
& $py -m pip install -r requirements-train.txt
git archive --format=zip -o "$work/model.zip" 2d09e10 aranet/models
Expand-Archive "$work/model.zip" "$work/architecture"
$env:PYTHONPATH = "$work/architecture"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
& $py -m unittest discover -s tests -v
```

Skip the archive, extraction and PYTHONPATH steps when the checkout already includes the model. For GPU use, install the compatible PyTorch build and record its version. Run parameters and library versions are saved in run.json.

## Sources and splits

Keep images outside Git. Under a clean input directory, use the following layout. Populate only the indicated folders with clean images. Put all benchmark references in eval/ before preparing a full run.

| Folder | Acquisition and split |
| --- | --- |
| bsd/train, bsd/val | [Berkeley BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) official train and validation. Keep test in eval/bsds500. |
| waterloo/train | [Waterloo Exploration Database](https://ece.uwaterloo.ca/~z70wang/publications/TIP_WaterlooExplorationDatabase.pdf) pristine originals only. |
| div2k/train, div2k/val | [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) high-resolution training and validation images in separate folders. |
| flickr2k/train | [Flickr2K](https://github.com/limbee/NTIRE2017) original high-resolution release. |
| eval/ | Exclusion references for Set12, BSD68, CBSD68, Kodak24, Urban100 and any additional held-out data. |

The paper's section 5.1 lists 400 BSD, 4,744 Waterloo, 900 DIV2K and 2,750 Flickr2K images. Verify the selected releases and actual counts before making a reproduction claim. Respect the publishers' conditions. Use the official training splits only. Keep full-image derivatives and alternate encodings out of training. The preparation tool excludes exact decoded RGB duplicates across all supplied sources with priority eval, val, train. It cannot identify all re-encodings, crops or missing reference sets. A human split audit is still required.

Run `python -m aranet.data.prepare INPUT NEW_OUTPUT` to generate physical PNG tiles and manifest.json. Full mode requires training examples from all four sources, a validation split and exclusion images. The manifest links each tile to a source index, decoded pixel digest, dimensions, relative path, split and top-left coordinates. Inspect per-source counts and exclusions before training.

Use a non-overlapping 480 × 480 grid from the upper left. Discard incomplete right and bottom remainders. Reflect-pad a side shorter than 480 once to the required size to retain BSD images. Reject a side shorter than 30, unreadable files and reserved paths. These edge rules are implementation choices.

## CPU pilot

Use an empty destination. Before preparation, stage all 272 benchmark images under `$work/benchmarks`. Use Set12, BSD68, Kodak24 and CBSD68 from [FFDNet](https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets) and CUrban100 from [denoising_datasets](https://github.com/majedelhelou/denoising_datasets/tree/58234876fef6f1b56306705c78dfd40cdb837b86/CUrban100). These files act as exclusions. The expected pilot split is 200 train and 32 validation. Verify 68 duplicate exclusions from the original validation split. The official archive SHA-256 for the pilot is `97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e`.

```powershell
curl.exe -fL https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz -o "$work/BSR_bsds500.tgz"
& $py -m aranet.data.bsds "$work/BSR_bsds500.tgz" "$work/clean_bsds"
if ((Get-ChildItem "$work/benchmarks" -Recurse -File).Count -ne 272) { throw "Missing benchmark images" }
Copy-Item -LiteralPath "$work/benchmarks" -Destination "$work/clean_bsds/eval/benchmarks" -Recurse
& $py -m aranet.data.prepare "$work/clean_bsds" "$work/clean_tiles" --pilot
$split = (Get-Content "$work/clean_tiles/manifest.json" -Raw | ConvertFrom-Json).counts.bsd
if ($split.train -ne 200 -or $split.val -ne 32 -or $split.excluded -ne 68) { throw "Unexpected split" }
& $py -m aranet.train --config configs/bsds_cpu.json --manifest "$work/clean_tiles/manifest.json" --output "$work/clean_pilot" --until 1
& $py -m aranet.train --config configs/bsds_cpu.json --manifest "$work/clean_tiles/manifest.json" --output "$work/clean_pilot" --resume
& $py -m tensorboard.main --logdir "$work/clean_pilot/events"
```

## Full training and review

Run `python -m aranet.train --config configs/train.json --manifest TILES/manifest.json --output NEW_RUN` after the data audit and hardware approval. Use the same command with `--resume` to continue at the next completed epoch boundary from last.pt. Config and manifest digest must match. Keep the original tile files, run directory and runtime environment together.

- The JSON schema follows Config in aranet/config.py. Omitted values use the defaults. Seed 42, automatic CUDA/CPU selection, zero loader workers, 100 epochs, one patch per tile per epoch and a constant learning rate are implementation choices. Set lr_decay in (0, 1] to multiply the rate after each epoch. Increase repeats for more independent crops. Training drops the final partial batch.
- Each sample uses a seeded 30 × 30 crop, independent horizontal and vertical flips, a random multiple of 90 degrees and iid Gaussian noise. Draw sigma uniformly in [0, 75] and divide by 255. Use a constant single-channel map and leave noisy values unclipped. Image channels are RGB by default or grayscale with image_channels set to 1.
- Train with mean L1, Adam, initial learning rate 0.0001 and batch size 64. Validation uses fixed patches, no augmentation and fixed noise draws at sigma 25. Record train/l1, train/lr and validation/l1 in TensorBoard. Keep the earliest minimum validation L1 as best.pt. Benchmark PSNR and SSIM belong to C01.
- Each checkpoint includes model_config, model_state_dict, Adam and scheduler states, epoch, step, best score, config, environment, manifest digest and RNG states. Use `torch.load(path, map_location="cpu", weights_only=True)`, construct `ARANet(**state["model_config"])` and load `state["model_state_dict"]` strictly before calling eval().
- Member 3 should rerun the tests and pilot, audit the split and review [the experiment record](experiments.md). Leave issue #2 open until the full run and evaluation handoff are complete.
