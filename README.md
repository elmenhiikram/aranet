# ARANet

Scientific reproduction of **Hybrid channel-frequency attention and grouped residual learning for efficient image restoration** using Python and PyTorch.

The team will implement a noise-conditioned ARANet denoiser, evaluate Gaussian and real-world denoising, and reuse the trained model as a prior for non-blind deblurring and single-image super-resolution.

## Repository status

The repository currently contains the project plan and task specifications. Model code, training code, tests, datasets and checkpoints are planned deliverables.

| Path | Purpose |
| --- | --- |
| `README.md` | Project overview and team workflow |
| `issues.json` | Detailed planning catalog with subtask IDs and dependencies |
| `issues/` | Markdown specifications for the planning subtasks |

The four [GitHub issues](https://github.com/elmenhiikram/aranet/issues) are the active work packages. The 30 planning entries are subtask specifications within those four issues.

## Team responsibilities

| Member | Work package | Branch | Reviewer |
| --- | --- | --- | --- |
| 1 | [#1 Architecture](https://github.com/elmenhiikram/aranet/issues/1) — encoder, decoder, grouped residual blocks, CSA and FSA | `feature/aranet-architecture` | Member 2 |
| 2 | [#2 Dataset and training](https://github.com/elmenhiikram/aranet/issues/2) — data preparation, AWGN, training and checkpoints | `feature/training-pipeline` | Member 3 |
| 3 | [#3 Evaluation](https://github.com/elmenhiikram/aranet/issues/3) — PSNR, SSIM, benchmarks and reports | `feature/denoising-evaluation` | Member 4 |
| 4 | [#4 HQS and restoration](https://github.com/elmenhiikram/aranet/issues/4) — degradation operators, deblurring and super-resolution | `feature/hqs-restoration` | Member 1 |

## Branch and pull request workflow

1. Each member creates their branch from the latest `main` and works on their assigned issue.
2. Commit changes to the branch and add tests for the implemented modules.
3. Open a pull request targeting `main` and include `Closes #N` with the issue number.
4. The next member in the table reviews the diff, checks tests and requests fixes when needed.
5. After approval and passing checks, the reviewer merges the pull request. Authors do not merge their own PRs.
6. Update local `main` after each merge. Coordinate shared interfaces before integrating dependent work.

The review cycle is 1 → 2 → 3 → 4 → 1. Evaluation metric tests can start early. Training requires the model and data pipeline, while benchmark runs and HQS integration require a usable checkpoint.

## Scientific protocol

The article specifies PyTorch, L1 loss, Adam, initial learning rate `1e-4`, batch size 64 and random 30×30 patches from 480×480 tiles. Training uses BSD, Waterloo, DIV2K and Flickr2K with horizontal and vertical flips, 90° rotations and iid Gaussian noise with sigma sampled uniformly from 0 to 75. A noise-level map conditions the network.

Evaluate with PSNR and SSIM on Set12, BSD68, Kodak24, CBSD68 and Urban100. Real-noise evaluation targets SIDD and OPPO_R11 when paired data are available. Deblurring and super-resolution reuse the trained denoiser without task-specific fine-tuning.

Record architectural widths, group counts, attention details, padding, noise scaling, training duration and HQS schedules as implementation choices wherever the article leaves them unspecified. Record dataset access, seeds, hardware and deviations alongside results.

## Project milestones

1. Project Setup and Architecture
2. Training Pipeline
3. Gaussian Denoising Reproduction
4. HQS and Advanced Restoration
5. Final Evaluation and Documentation

## Reference

H. Hafsi, W. Ignammas and A. Ghazdali, *Hybrid channel-frequency attention and grouped residual learning for efficient image restoration*, Information Sciences 754, 123741. [DOI](https://doi.org/10.1016/j.ins.2026.123741)
