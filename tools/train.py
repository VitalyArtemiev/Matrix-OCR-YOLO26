"""Train the matrix detector with Ultralytics' own trainer.

    python -m tools.train --model yolo26n --data ~/data/train_v0/dataset.yaml
    python -m tools.train --model yolo26n --epochs 3 --name smoke

Training starts from the COCO weights of the model. The output goes to runs/ in
the repository, which git ignores. The environment that can run this is in
requirements-train.txt.

The trainer's defaults include four augmentations that would show the detector
what the classes forbid. They are switched off here (see `OVERRIDES`). What
stays on, the changes of colour and brightness, is safe: the set varies them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# The side of the image the app will give the detector.
APP_IMGSZ = 416

# What is passed to the trainer on top of its defaults.
# - mosaic cuts matrices at the borders of its tiles, and a cut matrix must be
#   labelled misaligned;
# - fliplr turns brackets the wrong way round;
# - translate and scale can move a matrix to the edge of the frame, or change
#   how much of the frame it fills, and either makes a matrix misaligned.
# The other defaults that move or turn the image (flipud, degrees, shear,
# perspective, mixup, cutmix, copy_paste) are already off.
OVERRIDES = {
    "mosaic": 0.0,
    "fliplr": 0.0,
    "translate": 0.0,
    "scale": 0.0,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the matrix detector.")
    parser.add_argument("--model", default="yolo26n", help="a YOLO26 size, n or s; training starts from its COCO weights")
    parser.add_argument("--data", type=Path, default=Path("data/generated/train_v0/dataset.yaml"),
                        help="the description file of a training set")
    parser.add_argument("--imgsz", type=int, default=APP_IMGSZ, help="the side of the image the detector sees")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=30,
                        help="stop after this many epochs without a better validation score")
    parser.add_argument("--workers", type=int, default=8, help="images read at once")
    parser.add_argument("--name", help="the name of the run; the model and the image size by default")
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # only the training environment has it

    model = YOLO(f"{args.model}.pt")
    model.train(
        data=str(args.data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        patience=args.patience, workers=args.workers,
        project=str(REPO / "runs"), name=args.name or f"{args.model}-{args.imgsz}",
        **OVERRIDES,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
