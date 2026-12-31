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
realsr train --config realsr-rcan-x4 --initial-weights results/pretrained_models/RealSR_RCAN_x4-RealSR_V3-e52b03e4.pth.tar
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

Portable exports use `kind=realsr.model.v1` and carry their architecture. Use these files for
prediction, evaluation or initialization. The original `.pth.tar` files with a `state_dict` can
initialize matching models. Only a `realsr.training.v1` checkpoint contains all state required by
`--resume`. A resume rebuilds the CSV and best exports from the committed checkpoint.

## Evaluation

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

### Historical results

The [previous README](https://github.com/Lornatang/realsr/blob/f91d0a2/README.md) reported the following
project values. The previous preparation script cropped Nikon images to 228 × 228 HR patches. The exact
evaluation inputs of that table are unverified. These values should be kept separate from new full-image results.

| Scale | Reported PSNR (dB) | Reported SSIM |
| --- | ---: | ---: |
| 2× | 34.15 | 0.913 |
| 3× | 31.28 | 0.858 |
| 4× | 29.68 | 0.820 |
