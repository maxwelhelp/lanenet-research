"""Prepare fixed, disjoint COCO 2017 subsets with the original image IDs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from ultralytics.data.converter import merge_multi_segment
import yaml

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
SMOKE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip"


def download(url, path):
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as source, tmp.open("wb") as target:
                shutil.copyfileobj(source, target)
            tmp.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise


def subset(root, split, size, archive, seed, workers):
    with archive.open(f"annotations/instances_{split}.json") as source:
        annotations = json.load(source)
    categories = sorted(annotations["categories"], key=lambda x: x["id"])
    indices = {c["id"]: i for i, c in enumerate(categories)}
    by_image = defaultdict(list)
    for entry in annotations["annotations"]:
        polygons = entry["segmentation"]
        if not entry["iscrowd"] and isinstance(polygons, list) and polygons:
            by_image[entry["image_id"]].append(entry)
    images = sorted((x for x in annotations["images"] if x["id"] in by_image), key=lambda x: x["id"])
    images = random.Random(seed).sample(images, size)
    image_root = root / "images" / split
    label_root = root / "labels" / split
    image_root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)

    def write(image):
        name = image["file_name"]
        path = image_root / name
        download(f"{COCO}/{split}/{name}", path)
        labels = []
        for entry in by_image[image["id"]]:
            segments = [p for p in entry["segmentation"] if len(p) >= 6]
            if not segments:
                continue
            polygon = (np.concatenate(merge_multi_segment(segments)) if len(segments) > 1
                       else np.asarray(segments[0]).reshape(-1, 2))
            polygon = (polygon / [image["width"], image["height"]]).clip(0, 1)
            coords = " ".join(f"{n:.7g}" for n in polygon.ravel())
            labels.append(f'{indices[entry["category_id"]]} {coords}')
        (label_root / f"{path.stem}.txt").write_text("\n".join(labels) + "\n")
        return path.relative_to(root)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(write, images))
    (root / f"{split}.txt").write_text("".join(f"./{path}\n" for path in paths))
    return [c["name"] for c in categories]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--train", type=int, default=768)
    parser.add_argument("--val", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        archive = root / "coco8-seg.zip"
        download(SMOKE, archive)
        with ZipFile(archive) as zipped:
            zipped.extractall(root)
        base = root / "coco8-seg"
        from ultralytics.utils import ROOT
        cfg = yaml.safe_load((ROOT / "cfg/datasets/coco8-seg.yaml").read_text())
        cfg.update(path=str(base), train="images/train", val="images/val")
        cfg.pop("download", None)
    else:
        archive = root / "annotations_trainval2017.zip"
        download(f"{COCO}/annotations/annotations_trainval2017.zip", archive)
        base = root / f"coco-{args.train}-{args.val}"
        with ZipFile(archive) as zipped:
            names = subset(base, "train2017", args.train, zipped, 0, args.workers)
            subset(base, "val2017", args.val, zipped, 1, args.workers)
        cfg = dict(path=str(base), train="train2017.txt", val="val2017.txt", names=names)
    target = base / "dataset.yaml"
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(target)


if __name__ == "__main__":
    main()
