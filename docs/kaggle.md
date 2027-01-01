# Kaggle training guide

Import notebooks/aranet_kaggle.ipynb into Kaggle. Enable Internet and GPU in Settings. Attach a clean dataset through Add Input and set DATA_ROOT to its actual path. The notebook clones feature/training-pipeline from GitHub. Private repositories require authenticated access via Kaggle Secrets or an attached source archive.

Prepare the following layout from licensed official releases.

    aranet-training-data/
      bsd/train/
      bsd/val/
      waterloo/train/
      div2k/train/
      flickr2k/train/
      eval/  (Set12, BSD68, CBSD68, Kodak24, Urban100 reference images)

The article lists 400 BSD, 4744 Waterloo, 900 DIV2K and 2750 Flickr2K images. Record actual split counts and exclusions. Exact duplicates are removed during preparation. Audit near duplicates manually. The split, 100 epochs and constant schedule are implementation choices. Training uses 30x30 patches, uniform AWGN sigma 0–75, L1, Adam, initial LR 1e-4 and batch size 64.

Run notebook cells in order. Review counts and disk space before training. Temporary tiles are stored in /tmp. Save a version with outputs enabled. Attach its output as input in a later notebook session, set RESUME_DIR to the saved aranet-run folder and increase END_EPOCH beyond the completed epoch. Keep configuration and data unchanged. Use last.pt for resuming and best.pt for evaluation. Save run.json, metrics.jsonl and events/ with the checkpoints.

Kaggle quotas and session limits may require several versions. Report held-out PSNR/SSIM against the article only after training and evaluation. The old CPU pilot is unsuitable for quality comparison.
