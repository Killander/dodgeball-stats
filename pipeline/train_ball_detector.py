"""Train a dedicated local YOLO11s foam-ball detector on the RTX 3080."""
from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(_v2 / "datasets" / "balls_v1" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--project", default=str(_v2 / "runs"))
    ap.add_argument("--name", default="dodgeball_yolo11s_1280")
    args = ap.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=4,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=15,
        # Augmentations tailored for small fast-moving indoor dodgeballs:
        hsv_h=0.04,       # mild hue shift for lighting variations (keep green distinct from teal/red)
        hsv_s=0.45,       # handles motion-blur desaturation!
        hsv_v=0.35,       # handles glare and shadows!
        scale=0.35,       # ball size variation across depth
        translate=0.1,
        fliplr=0.5,
        flipud=0.0,       # court perspective is always upright
        mosaic=0.8,
        close_mosaic=10,
        amp=True,
        verbose=True,
    )
    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nTraining finished! Best weights: {best_pt}")


if __name__ == "__main__":
    main()
