# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import argparse
import json
import os
from pathlib import Path

from .config import SUPPORTED_SCALES, TRAIN_DIR
from .utils.files import WEIGHTS, download_weights


def get_opts(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse commands without importing PyTorch or TensorBoard for help.

    Args:
        argv (list[str] | None): Command arguments without the executable. Defaults to the process arguments.

    Returns:
        argparse.Namespace: Parsed options for the selected task.
    """
    parser = argparse.ArgumentParser(prog="realsr", description="Image super-resolution with RealSR-RCAN in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    download.add_argument(
        "model",
        choices=[*WEIGHTS, "all"],
        help="Pretrained model name",
    )
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score paired LR and GT images")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument(
            "--device",
            default="auto",
            help="Device such as cpu or cuda:0. Defaults to auto.",
        )
    for command in (training, evaluation):
        command.add_argument(
            "--config",
            default=Path("realsr-rcan-x4"),
            type=Path,
            help="Built-in recipe name or YAML path. Defaults to realsr-rcan-x4.",
        )
    training.add_argument(
        "--output",
        default=TRAIN_DIR,
        type=Path,
        help="Root for new run directories. Defaults to results/train.",
    )
    training.add_argument(
        "--train-dataset",
        help="Training dataset directory or Hub ID. Defaults to the recipe source.",
    )
    start = training.add_mutually_exclusive_group()
    start.add_argument(
        "--resume",
        type=Path,
        help="Continue training from last.pt. Defaults to a new run.",
    )
    start.add_argument(
        "--initial-weights",
        type=Path,
        help="Initialize a new run from a weight file. Defaults to the recipe setting.",
    )
    for command in (evaluation, prediction):
        command.add_argument(
            "--weights",
            type=Path,
            help="Model weights. Defaults to the released model for the selected scale.",
        )
    evaluation.add_argument(
        "--datasets",
        nargs="+",
        help="Benchmark names, Hub IDs or local paired datasets. Defaults to all configured benchmarks.",
    )
    evaluation.add_argument(
        "--output",
        type=Path,
        help="Save reconstructed images in this directory. Defaults to scoring only.",
    )
    prediction.add_argument(
        "--scale",
        type=int,
        choices=SUPPORTED_SCALES,
        help="Model scale (default: infer from weights, or 4)",
    )
    prediction.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Source file or directory",
    )
    prediction.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination file or directory",
    )
    prediction.add_argument(
        "--batch-size",
        default=1,
        type=int,
        help="Maximum folder batch size. Defaults to 1.",
    )
    prediction.add_argument(
        "--tile-size",
        type=int,
        help="Tile side in input pixels. Defaults to full-image inference.",
    )
    prediction.add_argument(
        "--tile-overlap",
        type=int,
        help="LR context per edge (default: 32)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch a command with only the dependencies needed for that task.

    Args:
        argv (list[str] | None): Command and options, excluding the program name. Defaults to the process arguments.
    """
    args = get_opts(argv)
    if args.task == "download":
        for model in WEIGHTS if args.model == "all" else [args.model]:
            print(download_weights(model))
    elif args.task == "train":
        from .engine.trainer import train

        run = train(
            args.config,
            device=args.device,
            output=args.output,
            resume=args.resume,
            initial_weights=args.initial_weights,
            train_dataset=args.train_dataset,
        )
        if int(os.environ.get("RANK", "0")) == 0:
            print(run)
    elif args.task == "evaluate":
        from .engine.evaluator import evaluate

        scores = evaluate(args.config, weights=args.weights, device=args.device, output=args.output, datasets=args.datasets)
        print(json.dumps(scores, indent=2))
    else:
        from .engine.predictor import Predictor

        predictor = Predictor(
            args.weights,
            args.device,
            scale=args.scale,
            batch_size=args.batch_size,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
        predictor.predict(args.input, args.output)
        print(args.output)
