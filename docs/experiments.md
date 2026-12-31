# RealSR experiments

## Datasets

### RealSR V1

Training uses the `train` split from [ChangyuLiu/RealSRV1][train] on Hugging Face.
It contains the registered training pairs from both cameras, as described in
[Table 1 and Section 5 of the ICCV 2019 paper](https://csjcai.github.io/papers/RealSR.pdf). There are
204 training scenes. The number of usable pairs varies by scale. The 15 held-out pairs per camera
and scale from V1 are excluded from training.

| Scale | Canon | Nikon | Training pairs | Training shard |
| --- | ---: | ---: | ---: | --- |
| 2× | 71 | 82 | 153 | `data/train-x2.parquet` |
| 3× | 102 | 102 | 204 | `data/train-x3.parquet` |
| 4× | 71 | 77 | 148 | `data/train-x4.parquet` |

V1 stores each LR capture on the HR pixel grid. The optical scale selects the shard and the model.
With `data.train.same_size: true`, the loader checks that both dimensions match and takes the same
192 × 192 crop from each image. The network skips its initial enlargement. For a direct call on
an already registered tensor, use `model(lr, same_size=True)`.

### Dataset versions

Each version has separate `train` and `test` splits. The counts below refer to image pairs.

| Dataset | Train (2× / 3× / 4×) | Test per scale | `same_size` |
| --- | ---: | ---: | --- |
| [ChangyuLiu/RealSRV1][train] | 153 / 204 / 148 | 30 | `true` |
| [ChangyuLiu/RealSRV2][extended] | 406 / 459 / 400 | 100 | `true` |
| [ChangyuLiu/RealSRV3](https://huggingface.co/datasets/ChangyuLiu/RealSRV3) | 406 / 459 / 400 | 100 | `false` |

V1 and V2 store LR and GT at equal dimensions. In V3, each GT dimension is `scale` times the
corresponding LR dimension. V2 and V3 share all 1,565 pair names and scales within their splits,
but 535 of the GT images have different dimensions across versions. Keep both images from the
same row and version.

The [pinned V3 test split][test] contains 50 Canon and 50 Nikon pairs at each scale. The README table reports
the released weights on this split. Scores used for checkpoint selection are validation results.
Report the versions separately because their test sets can include the same scenes.

To select another version, pass its full Hub ID. For example, these commands train on V2
and evaluate the released weights on V1. The training command keeps the recipe's V3 validation set.

```bash
realsr train --config realsr-rcan-x4 --train-dataset ChangyuLiu/RealSRV2
realsr evaluate --config realsr-rcan-x4 --datasets ChangyuLiu/RealSRV1
```

Selecting a different RealSR version uses that repository's current revision, image dimensions
and pair count. To repeat a run, keep its saved configuration and pin the revisions in `data.json`.

### Parquet

`realsr train` fetches only the selected scale's training and test shards. For example, the 4×
recipe requests `data/train-x4.parquet` from V1 and `data/test-x4.parquet` from V3. Standalone
`realsr evaluate` only requests the test shard. Each recipe pins the two repositories independently.

All three versions use the same schema. Each row embeds PNG bytes for one LR/GT pair.
The key is `(filename, scale)` within each split. Scene numbers are independent across splits.

| Column | Type | Contents |
| --- | --- | --- |
| `filename` | string | Shared pair name, such as `Canon_001.png` |
| `scale` | int16 | Optical scale, 2, 3 or 4 |
| `degradation` | string | `real_capture` |
| `camera` | string | `Canon` or `Nikon` |
| `lr` | Image | Low-resolution camera capture |
| `gt` | Image | Registered reference from the same row |

Use `HF_HOME` to choose a cache location. Once the required files are cached, set
`HF_HUB_OFFLINE=1` to reuse them offline. The run's `data.json` records the resolved revisions,
image counts and SHA-256 digests of the selected shards.

For a custom snapshot, the reader accepts scale-specific files or a complete sequence such as
`data/train-00000-of-00002.parquet` and `data/train-00001-of-00002.parquet`. It filters numbered
shards by scale. A local snapshot root must contain `data/` and omit `revision`. Parquet files
take precedence over image folders.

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
    same_size: false
```

For a local path, `--train-dataset` changes the training root and clears its revision. It retains
the configured split, count and `same_size` setting. To use local data for validation, change
`evaluation.benchmarks` in the [recipe](../realsr/configs/realsr-rcan-x4.yaml).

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
For V1 training pairs, the input already has the target size. The network pads the right and bottom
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

[train]: https://huggingface.co/datasets/ChangyuLiu/RealSRV1/tree/3763d7db1e679c9667a2ee930b0aace145eb07f7
[extended]: https://huggingface.co/datasets/ChangyuLiu/RealSRV2
[test]: https://huggingface.co/datasets/ChangyuLiu/RealSRV3/tree/3feaa8a148ac2f7990d598eb91c5dab5353b3f88
