#!/usr/bin/env python3
"""
export_models.py
Exports trained PyTorch YOLO weights to ONNX for deployment acceleration.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="onnx", choices=["onnx", "torchscript"])
    args = parser.parse_args()

    for name in ("detection", "ppe"):
        pt = BASE_DIR / "model_weights" / name / "best.pt"
        if pt.exists():
            model = YOLO(str(pt))
            out = model.export(format=args.format)
            print(f"Exported {name} -> {out}")
        else:
            print(f"Skipping {name}: {pt} not found.")


if __name__ == "__main__":
    main()
