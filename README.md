# RealSR

Upscale RGB photographs by 2×, 3× or 4× with RealSR-RCAN in PyTorch. The network combines residual
channel attention with the Laplacian pyramid approach in [Cai et al.][paper]. It predicts a 5 × 5
filter for each pixel and color channel at three resolutions.

[Model weights](#model-weights) · [Datasets](#datasets) · [Benchmarks](#benchmark-results) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download the 4× model and upscale the sample Nikon photograph.

```bash
git clone https://github.com/Lornatang/realsr.git
cd realsr
python -m pip install -e .
realsr download realsr-rcan-x4
realsr predict --input assets/nikon_lr.png --output results/nikon-x4.png
```

<table>
<tr><th>Input (737 × 412)</th><th>RealSR-RCAN 4× (2948 × 1648)</th></tr>
<tr>
<td><img src="assets/nikon_lr.png" width="360" alt="Low-resolution Nikon photograph"></td>
<td><img src="assets/nikon_sr.png" width="360" alt="Nikon photograph upscaled by RealSR-RCAN at 4×"></td>
</tr>
</table>

Prediction defaults to the 4× model. Use `--scale 2` or `--scale 3` after downloading the matching
model. Pass `--weights` to select a training export. For large images, `--tile-size 128` adds
32 input pixels of context per side. Channel attention can produce slightly different results on tiles.

Prediction uses FP16 on CUDA and FP32 on CPU. Select a device with `--device cpu` or `--device cuda:1`.
Use `--batch-size` to process same-sized images in a folder together.

## Model weights

[Release v1.0.0][release] provides one standalone model per scale.
`realsr download all` saves them in `results/pretrained_models/` and checks each file against the
[SHA-256 manifest](realsr/SHA256SUMS). It reuses verified files and stops on a mismatch.

| Scale | Recipe and download name | Weight file |
| --- | --- | --- |
| 2× | `realsr-rcan-x2` | [realsr-rcan-x2.pt](https://github.com/Lornatang/realsr/releases/download/v1.0.0/realsr-rcan-x2.pt) |
| 3× | `realsr-rcan-x3` | [realsr-rcan-x3.pt](https://github.com/Lornatang/realsr/releases/download/v1.0.0/realsr-rcan-x3.pt) |
| 4× | `realsr-rcan-x4` | [realsr-rcan-x4.pt](https://github.com/Lornatang/realsr/releases/download/v1.0.0/realsr-rcan-x4.pt) |

The [loader](realsr/utils/checkpoint.py) reads `kind="realsr.model.v1"`, `architecture` and `parameters`.
Training exports `best.pt` and `model.pt` in the same format.

## Datasets

The first evaluation or training run downloads the matching RealSR V3 test shard from Hugging Face.
Supply [local training pairs](docs/experiments.md#local-images) or a [Parquet snapshot](docs/experiments.md#parquet)
for training.

| Dataset | Split | Use |
| --- | --- | --- |
| [RealSR V3](https://github.com/csjcai/RealSR#dataset) | `train` | Registered LR and HR pairs under `datasets/RealSR_V3/train/x{scale}/` |
| [ChangyuLiu/RealSR](https://huggingface.co/datasets/ChangyuLiu/RealSR) | `test` | 50 Canon and 50 Nikon pairs per scale for evaluation and checkpoint selection |

## Evaluate

Download the three models and evaluate each with its matching [recipe](realsr/configs/).

```bash
python -m pip install -e ".[data]"
realsr download all
for model in realsr-rcan-x2 realsr-rcan-x3 realsr-rcan-x4; do
  realsr evaluate --config "$model" --device cpu
done
```

Use `--weights` to score a training export, `--datasets` to select benchmarks and `--output` to save
predictions. The evaluator runs full images in FP32 and removes `scale` pixels from each edge
before scoring BT.601 luminance.

### Benchmark results

**Measured results on RealSR V3 center crops.** Each [v1.0.0 model][release] processed 100 paired
crops on CPU in FP32. Each 192 × 192 prediction was scored on its central 144 × 144 pixels.
See the [crop protocol and reproduction command](docs/experiments.md#pretrained-model-comparison).

Each cell shows **PSNR (dB) / SSIM**. Higher is better for both metrics.

| Model | Scale | Canon | Nikon | RealSR V3 |
| --- | ---: | ---: | ---: | ---: |
| RealSR-RCAN | 2× | 35.12 / 0.9281 | 33.96 / 0.8978 | 34.54 / 0.9129 |
| RealSR-RCAN | 3× | 31.78 / 0.8590 | 31.15 / 0.8358 | 31.46 / 0.8474 |
| RealSR-RCAN | 4× | 29.89 / 0.8166 | 29.89 / 0.7964 | 29.89 / 0.8065 |

## Train

The three recipes use aligned 192 × 192 HR crops, a global batch size of 16 and RGB L1 loss.
Adam starts at a learning rate of 1e-4 and halves it every 200 epochs for 1,000 epochs.

```bash
python -m pip install -e ".[train]"
realsr train --config realsr-rcan-x4
```

Use `realsr-rcan-x2` or `realsr-rcan-x3` to train at another scale. To fine-tune, supply the matching
model with `--initial-weights`. The CLI prints the run directory when training finishes.

### Distributed training

```bash
torchrun --standalone --nproc-per-node=2 --module realsr train --config realsr-rcan-x4 --device cuda
```

### Resume training

Each run saves its files in `results/train/<recipe>/<timestamp>/`. The default `best.pt` tracks
validation PSNR. To [resume training](docs/experiments.md#training-and-resume), pass the run's
`config.yaml` to `--config` and `last.pt` to `--resume`. Keep the same device type and process count.

## Python API

### Prediction

```python
from realsr import Predictor

predictor = Predictor("results/pretrained_models/realsr-rcan-x4.pt")
predictor.predict("assets/nikon_lr.png", "results/nikon-x4.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts and
returns a `uint8` NumPy array in HWC layout with BGR channels.

### Evaluation

```python
from realsr import evaluate

scores = evaluate("realsr-rcan-x4")
print(scores["mean"]["psnr"])
```

### Training

```python
from realsr import train

if __name__ == "__main__":
    run_dir = train("realsr-rcan-x4")
```

## Citation

```bibtex
@inproceedings{cai2019toward,
    title={Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model},
    author={Cai, Jianrui and Zeng, Hui and Yong, Hongwei and Cao, Zisheng and Zhang, Lei},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
    year={2019}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://openaccess.thecvf.com/content_ICCV_2019/papers/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.pdf
[release]: https://github.com/Lornatang/realsr/releases/tag/v1.0.0
