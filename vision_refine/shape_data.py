"""Controlled instance masks with overlapping geometric objects and held-out scenes."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


NAMES = ["ellipse", "quadrilateral"]
COLORS = np.array([[78, 146, 208], [183, 92, 67]], dtype=np.float32)


def scene(rng, side, clutter):
    canvas = rng.normal(28, 5, (side, side, 3)).clip(0, 255).astype(np.uint8)
    objects = []
    center = rng.uniform(side * .33, side * .67, size=2)
    count = rng.integers(2, 5)
    for _ in range(count):
        kind = int(rng.integers(2))
        radius = rng.uniform(side * .11, side * .22, size=2)
        angle = rng.uniform(-np.pi, np.pi)
        axes = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        loc = center + rng.normal(0, side * .16, size=2) if clutter else rng.uniform(side*.18, side*.82, 2)
        theta = np.linspace(0, 2 * np.pi, 42, endpoint=False)
        poly = (np.c_[np.cos(theta), np.sin(theta)] if kind == 0
                else np.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1]]))
        contour = np.rint((poly * radius) @ axes.T + loc).clip(1, side - 2).astype(np.int32)
        bitmap = np.zeros((side, side), dtype=np.uint8)
        cv2.fillPoly(bitmap, [contour], 1)
        for _, prev in objects:
            prev[bitmap > 0] = 0
        color = (COLORS[kind] + rng.uniform(-22, 22, 3)).clip(0, 255).astype(np.uint8)
        canvas[bitmap > 0] = color
        objects.append((kind, bitmap))
    cv2.GaussianBlur(canvas, (3, 3), .45, dst=canvas)
    lines = []
    for kind, visible in objects:
        outlines, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not outlines:
            continue
        poly = max(outlines, key=cv2.contourArea)
        if cv2.contourArea(poly) >= side * side * .003 and len(poly) >= 3:
            points = " ".join(f"{x:.6f}" for x in poly.ravel() / side)
            lines.append(f"{kind} {points}")
    return canvas, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--val", type=int, default=96)
    parser.add_argument("--side", type=int, default=128)
    args = parser.parse_args()
    root = args.out.resolve()
    for split, quantity, seed in (("train", args.train, 23), ("val", args.val, 1701)):
        rng = np.random.default_rng(seed)
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index in range(quantity):
            image, label = scene(rng, args.side, clutter=bool(rng.integers(2)))
            name = f"{index:05d}"
            cv2.imwrite(str(images / (name + ".png")), image)
            (labels / (name + ".txt")).write_text(label)
    (root / "dataset.yaml").write_text(yaml.safe_dump(dict(
        path=str(root), train="images/train", val="images/val", names=NAMES,
    ), sort_keys=False))


if __name__ == "__main__":
    main()
