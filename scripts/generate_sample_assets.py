"""Generate small synthetic test images for local cleaning/splitting/API smoke tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def generate_synthetic_dataset(out_dir: Path, per_class: int = 4) -> int:
    classes = {
        "blue_rect": (240, 180, 60),
        "amber_circle": (40, 190, 250),
        "green_triangle": (140, 210, 60),
    }
    count = 0
    rng = np.random.default_rng(42)
    for cls_name, color in classes.items():
        cls_dir = out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            canvas = np.full((160, 160, 3), 25 + i * 8, dtype=np.uint8)
            jitter = int(rng.integers(-12, 12))
            if cls_name == "blue_rect":
                cv2.rectangle(canvas, (30 + jitter, 35), (130, 125 + jitter), color, -1)
                cv2.putText(canvas, f"R{i}", (60, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            elif cls_name == "amber_circle":
                cv2.circle(canvas, (80 + jitter, 80), 42, color, -1)
                cv2.putText(canvas, f"C{i}", (66, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
            else:
                pts = np.array([[80, 28 + jitter], [28, 132], [132 + jitter, 132]], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], color)
                cv2.putText(canvas, f"T{i}", (68, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
            cv2.imwrite(str(cls_dir / f"{cls_name}_{i:02d}.png"), canvas)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/_synthetic_smoke")
    parser.add_argument("--per-class", type=int, default=4)
    args = parser.parse_args()
    n = generate_synthetic_dataset(Path(args.output), per_class=args.per_class)
    print(f"Generated {n} synthetic images at {args.output}")


if __name__ == "__main__":
    main()
