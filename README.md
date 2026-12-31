# RealSR

Upscale RGB photographs by 2×, 3× or 4× with RealSR-RCAN in PyTorch. Each scale has its own
[pretrained weights](#pretrained-weights) and [training recipe](realsr/configs/). The model predicts
a separate 5 × 5 filter for each pixel and color channel at three levels of a Laplacian pyramid.

[Prediction](#quick-start) · [Evaluation](#evaluate) · [Training](#train) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later. From the repository root, install the package,
download the 4× model and upscale the bundled Nikon example.

```bash
python -m pip install -e .
realsr download realsr-rcan-x4
realsr predict --input assets/nikon_lr.png --output results/nikon-x4.png
```

<table>
<tr><th>Input (737 × 412)</th><th>Original 4× example (2948 × 1648)</th></tr>
<tr>
<td><img src="assets/nikon_lr.png" width="360" alt="Original Nikon photograph"></td>
<td><img src="assets/nikon_sr.png" width="360" alt="Bundled RealSR-RCAN 4× reconstruction"></td>
</tr>
</table>

The same commands work through `python -m realsr`. Device selection defaults to CUDA when available
and CPU otherwise. Use `--device cpu` or `--device cuda:0` to choose a device.

```bash
realsr download all
realsr predict --scale 2 --input assets/nikon_lr.png --output results/nikon-x2.png
realsr predict --scale 3 --input photos --output results/photos --batch-size 2
realsr predict --scale 4 --input assets/nikon_lr.png --output results/tiled.png --tile-size 128 --tile-overlap 32
```

Folder prediction groups equal-sized images within each batch. Tiling processes one image at a time and
uses 32 low-resolution pixels of context per edge by default. A tile has its own channel attention
statistics, so it can produce slightly different results from full-image inference.

## Pretrained weights

The downloader uses the [original Google Drive archives][weights] and verifies the full
[SHA-256 digest](realsr/SHA256SUMS) before publishing each file under `results/pretrained_models/`.
It reuses verified files and leaves conflicting files untouched.

| Scale | Recipe and download name | Original archive |
| --- | --- | --- |
| 2× | [`realsr-rcan-x2`](realsr/configs/realsr-rcan-x2.yaml) | [`RealSR_RCAN_x2-RealSR_V3-b8326cb6.pth.tar`][x2] |
| 3× | [`realsr-rcan-x3`](realsr/configs/realsr-rcan-x3.yaml) | [`RealSR_RCAN_x3-RealSR_V3-1b181748.pth.tar`][x3] |
| 4× | [`realsr-rcan-x4`](realsr/configs/realsr-rcan-x4.yaml) | [`RealSR_RCAN_x4-RealSR_V3-e52b03e4.pth.tar`][x4] |

With `--weights`, prediction reads the scale from a training export or identifies an original archive
by its checksum. The three networks have identical parameter shapes. Supply `--scale` for an unrecognized
legacy `state_dict` archive from the default architecture.

## Evaluate

Install the data dependencies and evaluate the matching model on [ChangyuLiu/RealSR][benchmark].
Each recipe pins the same snapshot and requests the shard for one scale. The test split contains
50 Canon and 50 Nikon pairs per scale. Training uses a separate source.

```bash
python -m pip install -e ".[data]"
realsr evaluate --config realsr-rcan-x4
realsr evaluate --config realsr-rcan-x3 --output results/eval/x3
realsr evaluate --config realsr-rcan-x2 --weights results/best.pt --datasets ./datasets/RealSR_V3
```

Evaluation runs on full images in FP32, removes a border equal to the scale and reports mean per-image
PSNR and SSIM on BT.601 luminance. `--output` saves the corresponding RGB images. See the
[measurement protocol and historical results](docs/experiments.md#evaluation) before comparing scores.

## Train

Install the training dependencies and supply registered training pairs. The default root is
`datasets/RealSR_V3`. In the 4× recipe, place matching filenames under `train/x4/LR` and `train/x4/HR`.
[Camera folders and paired Parquet snapshots](docs/experiments.md#datasets) are also supported.

```bash
python -m pip install -e ".[train]"
realsr train --config realsr-rcan-x4
realsr train --config realsr-rcan-x2 --train-dataset ./data/RealSR_V3
```

Each run writes its recipe, data hashes, metrics, logs, portable weights and recovery checkpoint to
`results/train/<recipe>/<timestamp>/`. Use `best.pt` for prediction and `last.pt` to resume.
See [experiments](docs/experiments.md#training-and-resume) for initialization, distributed training and resume examples.

## Python API

```python
from pathlib import Path

from realsr import Predictor

predictor = Predictor(scale=4, device="auto")
image = predictor(Path("assets/nikon_lr.png"))  # HWC uint8 BGR
predictor.predict("photos", "results/photos")
```

Use `RealSRRCAN` directly for floating-point NCHW RGB tensors in [0, 1].
The package also exports `Config`, `load_config`, `train` and `evaluate`.

## References

- Cai et al., [Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model][paper], ICCV 2019.
- [RealSR dataset project](https://github.com/csjcai/RealSR) and [kernel prediction implementation](https://github.com/Alan-xw/RealSR).
- [Apache License 2.0](LICENSE) covers this code. Refer to the upstream terms for the datasets and pretrained weights.

[paper]: https://openaccess.thecvf.com/content_ICCV_2019/papers/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.pdf
[benchmark]: https://huggingface.co/datasets/ChangyuLiu/RealSR/tree/3a2afb9d842eb6020afbe5764c544fb751e01671
[weights]: https://drive.google.com/drive/folders/10WrsX0vpjMtWctr-GTTFNG5lYcj8vGGf
[x2]: https://drive.google.com/file/d/1frjqToKRomk9EqwLJaSAHecsfcpWZCg7/view
[x3]: https://drive.google.com/file/d/1dYEgEdJ5LOuldEI45ivElLhDXDX9HgeD/view
[x4]: https://drive.google.com/file/d/1G988DPN5oHMwuCG1r-Rz5slTygJ7M5HJ/view
