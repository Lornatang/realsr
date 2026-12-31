# RealSR experiments

## Datasets

### RealSR V1

The three training recipes use [RealSR V1](https://github.com/csjcai/RealSR#dataset), the release
used in the [ICCV 2019 paper](https://csjcai.github.io/papers/RealSR.pdf). Table 1 gives the number
of pairs per camera and scale. Section 5 holds out 15 pairs per camera at each scale. The archive
contains 204 training scenes, with different numbers of usable pairs at each scale.

| Scale | Canon Train | Nikon Train | Total Train | Total Test |
| --- | ---: | ---: | ---: | ---: |
| 2× | 71 | 82 | 153 | 30 |
| 3× | 102 | 102 | 204 | 30 |
| 4× | 71 | 77 | 148 | 30 |

Download [RealSR (ICCV2019).tar.gz](https://drive.google.com/file/d/1gKnm9BdgyqISCTDAbGbpVitT-QII_unw/view).
The archive has SHA-256 `7703a18501a0cd0f9ac079ced1267a2af3b91a636efc800416da3615da098abf`.
Run these commands from the repository root, adjusting the archive path as needed.

```bash
mkdir -p datasets
tar -xzf "$HOME/Downloads/RealSR (ICCV2019).tar.gz" -C datasets
realsr train --config realsr-rcan-x4
```

The loader pairs images by camera and scene number in the selected scale directory.
Keep the original names and capitalization. For example, the 4× recipe reads these paths.

```text
datasets/RealSR (ICCV2019)/
├── Canon/Train/4/
│   ├── Canon_001_LR4.png
│   └── Canon_001_HR.png
└── Nikon/Train/4/
    ├── Nikon_039_LR4.png
    └── Nikon_039_HR.png
```

V1 stores each LR capture on the HR pixel grid. The optical scale selects the files and the model.
The loader takes the same 192 × 192 crop from each side, and the network skips its initial enlargement.
For a direct call on a registered V1 tensor, use `model(lr, same_size=True)`. Prediction on an ordinary
low-resolution photograph still enlarges it by the model's scale.
The packaged recipes check the total number of training pairs for the selected scale. Only `Train`
supplies optimizer updates. The separate `Test` folders are available for explicit evaluation.

```bash
realsr train --config realsr-rcan-x4 --train-dataset "/data/RealSR (ICCV2019)"
realsr evaluate --config realsr-rcan-x4 --datasets "/data/RealSR (ICCV2019)"
```

Training uses the project's RealSR-RCAN architecture, loss and epoch schedule. The default
validation and standalone benchmark remain on the pinned RealSR V3 test split. Treat its scores
as validation results when selecting checkpoints. Report V1 and V3 separately because their
test sets can include the same scenes. The README table reports the released weights.

### Local images

For custom pairs with smaller LR images, each HR dimension must equal the corresponding LR
dimension multiplied by the scale. The loader checks both axes before cropping. The 4× example
below uses identical filenames, including extensions, on both sides. Repeat it under `x2` and `x3`.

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

To train on this layout, replace the entire `data.train` mapping in a copy of the recipe. Set
`expected_count` to your pair count or omit it to accept any count that fills a batch.

```yaml
data:
  train:
    dataset: ./datasets/RealSR_V3
    split: train
```

The `--train-dataset` override changes the training root and clears its revision. It retains the
configured split and count. To use local data for validation, change `evaluation.benchmarks` in
the [recipe](../realsr/configs/realsr-rcan-x4.yaml).

### Parquet

A Hub repository ID or local snapshot root can supply scaled pairs for either split. For scale 3, the reader prefers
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
per scale for validation. For a custom split, edit the source and optional per-scale `expected_count`.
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

For V3 and smaller LR inputs, the network first enlarges RGB input with nearest-neighbor interpolation.
For V1 camera folders, the input already has the target size. The network pads the right and bottom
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

We evaluated the [v1.0.0 models](https://github.com/Lornatang/realsr/releases/tag/v1.0.0), the
[authors' LP-KPN checkpoints](https://github.com/csjcai/RealSR/tree/f8c724ad8363b6f51c1ccfe8ccd9a08f9c845e7c/Test/Models)
and bicubic interpolation on the same 100 RealSR V3 test pairs per scale, 50 Canon and 50 Nikon.
Each table reports the mean per-image PSNR (dB) and SSIM on unrounded BT.601 Y. The recipes
select models by mean PSNR.

RealSR-RCAN takes LR RGB images directly. The authors [designed their Caffe models for V2](https://github.com/csjcai/RealSR/issues/8#issuecomment-532906445),
where inputs and targets have the same dimensions. To run LP-KPN on V3, we converted LR images
to Y and enlarged them with PyTorch bicubic interpolation (`align_corners=False`, `antialias=True`).
The bicubic column scores this input before LP-KPN. For dimensions not divisible by four, LP-KPN
replicates the right and bottom edges and discards the padding after reconstruction. These scores
measure the V3 adaptation and depend on the chosen interpolation.

The [comparison script](../tools/compare_pretrained.py) verifies the Caffe graph and weight hashes
and runs LP-KPN in PyTorch. The isolated OpenCV 4 dependency provides the Caffe importer.

#### Full images

The [full-image benchmark](https://github.com/Lornatang/realsr/actions/runs/52914013706) ran on
GitHub Actions with four CPU threads per worker and FP32 inference. We used the same border as
`realsr evaluate` and processed each LR frame in one pass. RealSR-RCAN had the highest
mean PSNR and SSIM at every scale for both cameras.

| Scale | RealSR-RCAN PSNR / SSIM | LP-KPN PSNR / SSIM | Bicubic PSNR / SSIM |
| --- | ---: | ---: | ---: |
| 2× | 33.78 / 0.9219 | 28.51 / 0.8592 | 31.68 / 0.8870 |
| 3× | 30.48 / 0.8576 | 30.27 / 0.8509 | 28.63 / 0.8087 |
| 4× | 29.02 / 0.8222 | 28.50 / 0.8033 | 27.23 / 0.7641 |

To reproduce the overall and per-camera means, run the following commands from the repository root.

```bash
uv sync --locked --no-dev --extra data --extra cpu
OMP_NUM_THREADS=4 uv run --no-sync --with opencv-python==4.12.0.88 python -m tools.compare_pretrained --full-image
```

Use `--scale 3` to run a single scale. The script writes one row per image to
`results/full_comparison/x{scale}.csv`. The [Benchmark workflow](../.github/workflows/benchmark.yml)
checks image counts and unique filenames before reporting the mean for each camera and scale.

#### Center crops

For the [crop comparison](https://github.com/Lornatang/realsr/actions/runs/52912426515), we selected
the central 96 × 96, 64 × 64 or 48 × 48 LR patch at 2×, 3× or 4× respectively. We rounded the starting
coordinates down and used the matching 192 × 192 HR region. Removing 24 HR pixels from each edge
left a central 144 × 144 region for scoring. This changes both the image context and the scored area.

| Scale | RealSR-RCAN PSNR / SSIM | LP-KPN PSNR / SSIM | Bicubic PSNR / SSIM |
| --- | ---: | ---: | ---: |
| 2× | 34.54 / 0.9129 | 29.68 / 0.8524 | 32.44 / 0.8745 |
| 3× | 31.46 / 0.8474 | 31.13 / 0.8386 | 29.38 / 0.7913 |
| 4× | 29.89 / 0.8065 | 29.19 / 0.7836 | 27.94 / 0.7407 |

```bash
uv sync --locked --no-dev --extra data --extra cpu
uv run --no-sync --with opencv-python==4.12.0.88 python -m tools.compare_pretrained
```

Crop scores go to `results/pretrained_comparison/x{scale}.csv`. On GitHub, select `compare_pretrained`
in the [Pretrained weights and data](../.github/workflows/release-tests.yml) workflow to run the
crop comparison after the integration tests.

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
