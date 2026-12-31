# Changelog

## Unreleased

- Replace the root scripts and global Python configuration with the installable `realsr` package,
  three YAML recipes and the `download`, `predict`, `evaluate` and `train` commands.
- Download the 2×, 3× and 4× RealSR-RCAN models from the v1.0.0 weights release. Check SHA-256
  before loading and use the same portable model format for training exports.
- Report full-image RealSR V3 scores by camera and scale. Compare RealSR-RCAN, LP-KPN and bicubic
  interpolation on the same full images or center crops.
- Use PyTorch window views for the per-pixel kernels. Handle arbitrary input dimensions by padding
  the expanded image and cropping the final reconstruction.
- Train all three recipes on registered pairs from the pinned `ChangyuLiu/RealSRV1` train split.
  Use the `ChangyuLiu/RealSRV3` test split for full-image validation.
- Read custom LR/HR pairs by filename or Parquet row and apply aligned random crops during training.
- Add CPU, CUDA and distributed training, EMA validation, independent best PSNR and SSIM exports,
  and epoch checkpoints with random streams and data provenance.
- Add automated checks for packaging, model outputs, metrics, data pairing, interruption recovery,
  distributed training and the public archives.

## Migrating from the original scripts

| Previous entry point | Replacement |
| --- | --- |
| `requirements.txt` | `python -m pip install -e ".[train]"` for all commands |
| `config.py` | [Built-in YAML recipes](realsr/configs/) or a custom path passed to `--config` |
| `inference.py` | `realsr predict --input assets/nikon_lr.png --output results/nikon.png` |
| `test.py` | `realsr evaluate --config realsr-rcan-x4` |
| `train.py` | `realsr train --config realsr-rcan-x4` |
| `scripts/run.py` | Training and evaluation fetch the required [Hugging Face shards](docs/experiments.md#parquet) automatically |
| `model.RealSRRCAN` | `realsr.RealSRRCAN` |

Use legacy `state_dict` archives for inference or initialization. Resume training from a new
`last.pt` checkpoint. See the [experiment guide](docs/experiments.md) for changes to sampling and validation.
