# RealSR experiments

## Datasets

Use the prepared LR and HR images from the same capture. Each HR dimension must equal its LR counterpart
multiplied by the requested scale. The loader checks image dimensions before cropping. It never creates a
synthetic LR training image or silently resizes a mismatched target.

### Local images

The standard layout for a training and evaluation root is shown below for 4×. Repeat the structure under
`x2` and `x3` for other scales. Files on both sides must have identical basenames, including the extension.

```text
datasets/RealSR_V3/
├── train/x4/
│   ├── LR/Nikon_001.png
│   └── HR/Nikon_001.png
└── test/x4/
    ├── LR/Nikon_037.png
    └── HR/Nikon_037.png
```

A root may instead contain `Canon/train/x4/{LR,HR}` and `Nikon/train/x4/{LR,HR}`, with the same convention
for `test`. Use unique filenames across cameras. The loader selects a combined split first, then looks for
camera folders. Existing patches from the original preparation scripts also work if their dimensions and
filenames match. No preprocessing script is required.

```bash
realsr train --config realsr-rcan-x4 --train-dataset ./data/RealSR_V3
realsr evaluate --config realsr-rcan-x4 --datasets ./data/RealSR_V3
```

The training override changes only the training source and clears its revision. To use local data for
validation too, change `evaluation.benchmarks` in a copy of the [recipe](../realsr/configs/realsr-rcan-x4.yaml).

### Parquet

A Hub repository ID or local snapshot root can be used for either split. For scale 3, the reader prefers
`data/train-x3.parquet` or `data/test-x3.parquet`. It also supports complete numbered splits such as
`data/train-00000-of-00002.parquet` and `data/train-00001-of-00002.parquet`, filtered by the integer scale.
Parquet takes precedence over loose files under the same root.

| Column | Required contents |
| --- | --- |
| `filename` | Unique image basename at the selected scale |
| `scale` | Integer 2, 3 or 4 |
| `degradation` | Acquisition label matching the recipe, normally `real_capture` |
| `lr`, `gt` | Image structs containing embedded `bytes` for the two images in the row |

The [RealSR V3 snapshot](https://huggingface.co/datasets/ChangyuLiu/RealSR/tree/3a2afb9d842eb6020afbe5764c544fb751e01671)
also includes a `camera` column. It provides only the test split. The recipes use its 100 registered pairs
per scale for validation. Supply separate training data from the [dataset project](https://github.com/csjcai/RealSR)
in one of the formats above. For a custom split, edit the source and optional per-scale `expected_count`.
Omit `revision` for local snapshots. Hub snapshots can be pinned by commit.

```yaml
evaluation:
  selection_metric: psnr
  y_only: true
  benchmarks:
    - dataset: ./datasets/RealSR_V3
      split: test
      degradation: real_capture
```

Training rejects byte-identical images shared with a validation source. This check cannot detect all
re-encoded copies, crops or overlapping scenes. Verify the scene split before comparing experiments.

## Training and resume

The packaged recipes use a 64-channel trunk with 10 residual groups, 20 channel attention blocks per
group and reduction factor 16. Training draws one 192 × 192 HR patch and the aligned LR patch per pair
per epoch. Both patches receive the same rotation and reflection. The crop depends on the seed, epoch and
filename, so worker scheduling does not change it. Pre-cut datasets yield one crop per stored pair.

Training minimizes RGB L1 loss with Adam, an initial learning rate of 0.0001 and a factor of 0.5 every
200 completed epochs. The target is 1,000 epochs. The default global batch of 16 is divided across
ranks. Incomplete global batches are dropped. CUDA uses channels-last convolutions, fused Adam and
automatic mixed precision. The default EMA decay is 0.99998. Only accepted optimizer updates advance
the average. Set `train.ema_decay` to `null` to validate and export the current model directly.

```bash
realsr train --config realsr-rcan-x4 --output results/train
realsr train --config realsr-rcan-x4 --initial-weights results/pretrained_models/realsr-rcan-x4.pt
torchrun --standalone --nproc-per-node=2 -m realsr train --config realsr-rcan-x4 --device cuda
```

A new run creates `results/train/<recipe>/<timestamp>/` by default. Set `RUN` to the directory printed
by the training command. To resume, use the same data, architecture, optimizer, precision, device type
and process count. Increase `train.epochs` in a copy of the YAML to extend a completed run.

```bash
realsr train --config "$RUN/config.yaml" --resume "$RUN/last.pt"
realsr evaluate --config "$RUN/config.yaml" --weights "$RUN/best.pt"
realsr predict --weights "$RUN/model.pt" --input assets/nikon_lr.png --output results/nikon.png
tensorboard --logdir "$RUN/tensorboard"
```

| File | Purpose |
| --- | --- |
| `config.yaml`, `data.json`, `environment.json`, `history.jsonl` | Resolved recipe, data hashes, environment and resume events |
| `metrics.csv`, `tensorboard/` | Validation history and step logs |
| `best_psnr.pt`, `best_ssim.pt` | Independent best validation models |
| `best.pt` | Best model by `evaluation.selection_metric`, PSNR by default |
| `model.pt` | Final validation model |
| `last.pt` | Complete epoch recovery point, including optimizer, scheduler, scaler, EMA when enabled, RNG streams and best snapshots |

The [v1.0.0 models](https://github.com/Lornatang/realsr/releases/tag/v1.0.0) and training exports
use `kind=realsr.model.v1` and carry their architecture. Use these files for prediction, evaluation
or initialization. For a legacy `state_dict` without a recognized digest, specify the scale via
`predict --scale` or the matching recipe. Only a `realsr.training.v1` checkpoint contains all state required by
`--resume`. A resume rebuilds the CSV and best exports from the committed checkpoint.

## Evaluation protocol

The network first enlarges RGB input with nearest-neighbor interpolation. It pads the right and bottom
edges by replication as needed for 4× pixel unshuffle, then crops the reconstruction to the requested
size. The full RCAN trunk sees the entire image. Pixel kernels and SSIM are evaluated in overlapping
strips with enough context for their local filters. Explicit `predict --tile-size` also partitions the
trunk, which changes channel attention, so benchmark evaluation always uses full images.

For each pair the evaluator removes a border of 2, 3 or 4 HR pixels according to scale. It computes
PSNR and SSIM on unrounded limited-range BT.601 Y values, or on all RGB channels if `y_only` is false.
The SSIM window is 11 × 11 with Gaussian standard deviation 1.5. Each image contributes equally within
a dataset. When multiple datasets are configured, their means have equal weight. Scores on datasets used
to select checkpoints are validation results.

### Pretrained model comparison

We compared the [v1.0.0 models](https://github.com/Lornatang/realsr/releases/tag/v1.0.0) with the
[authors' LP-KPN checkpoints for PSNR and SSIM](https://github.com/csjcai/RealSR/tree/f8c724ad8363b6f51c1ccfe8ccd9a08f9c845e7c/Test/Models).
RealSR-RCAN achieved higher mean PSNR and SSIM at all three scales on the V3 crops.
The recipes use mean PSNR for model selection.

Each row averages 100 aligned **center crops** from the pinned V3 test split, 50 per camera.
These scores measure how the two sets of available weights perform with V3 inputs. Full-image
evaluation uses different image context and borders.

| Scale | RealSR-RCAN PSNR / SSIM | LP-KPN PSNR / SSIM | Bicubic PSNR / SSIM |
| --- | ---: | ---: | ---: |
| 2× | 34.54 / 0.9129 | 29.68 / 0.8524 | 32.44 / 0.8745 |
| 3× | 31.46 / 0.8474 | 31.13 / 0.8386 | 29.38 / 0.7913 |
| 4× | 29.89 / 0.8065 | 29.19 / 0.7836 | 27.94 / 0.7407 |

1. Select the central 96 × 96, 64 × 64 or 48 × 48 LR patch for 2×, 3× or 4× respectively. Round the
   starting coordinates down and use the matching 192 × 192 region of the HR image.
2. Pass the LR RGB values directly to RealSR-RCAN. The authors [designed the released Caffe models
   for V2](https://github.com/csjcai/RealSR/issues/8#issuecomment-532906445), where the input and
   target are already the same size. For V3, convert the LR patch to Y, enlarge it with PyTorch
   bicubic interpolation (`align_corners=False`, `antialias=True`) and apply the LP-KPN weights.
   The bicubic column measures this enlarged input before LP-KPN.
3. Score both FP32 predictions against the same unrounded BT.601 Y target. Discard 24 HR pixels on
   each edge to limit crop boundary effects, leaving 144 × 144 pixels. Average PSNR in dB and SSIM
   per image, then round the means.

To reproduce the comparison from the repository root, run the following commands. The
[comparison script](../tools/compare_pretrained.py) verifies the authors' graph and weight hashes
and evaluates the LP-KPN operations in PyTorch. Only the Caffe importer needs OpenCV 4.
The temporary uv override keeps the installed package environment unchanged.

```bash
uv sync --locked --no-dev --extra data --extra cpu
uv run --no-sync --with opencv-python==4.12.0.88 python -m tools.compare_pretrained
```

Use `--scale 3` to run a single scale. The script writes one row per image to
`results/pretrained_comparison/x{scale}.csv`. On GitHub, select `compare_pretrained` in the
**Pretrained weights and data** workflow to run all three comparisons after the integration tests.

### Historical results

The [previous README](https://github.com/Lornatang/realsr/blob/f91d0a2/README.md) reported the following
project values in parentheses. The other values in that table came from the RCAN row of
[Table 3 of the ICCV paper](https://csjcai.github.io/papers/RealSR.pdf#page=7). The paper evaluated
LP-KPN separately on V1. The [authors' project](https://github.com/csjcai/RealSR#dataset) also reports
separate V2 and V3 results. The [previous preparation script](https://github.com/Lornatang/realsr/blob/f91d0a2/scripts/run.py)
cropped Nikon images to 228 × 228 HR patches. The exact inputs used for the old project scores are unverified.

| Scale | Reported PSNR (dB) | Reported SSIM |
| --- | ---: | ---: |
| 2× | 34.15 | 0.913 |
| 3× | 31.28 | 0.858 |
| 4× | 29.68 | 0.820 |
