"""Make a reproducible, smaller-label pilot from prepared COCO train and val splits."""
import argparse
from collections import Counter
import os
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--classes", nargs="+", default=["person", "car", "dog"])
    args = parser.parse_args()
    cfg = yaml.safe_load(args.dataset.read_text())
    original = Path(cfg["path"])
    root = original.with_name(original.name + "-" + "-".join(args.classes))
    names = cfg["names"]
    source_ids = {name: index for index, name in enumerate(names)}
    class_map = {source_ids[name]: i for i, name in enumerate(args.classes)}
    target = dict(path=str(root), names=args.classes, original_class_ids=list(class_map))
    for partition in ("train", "val"):
        image_dir = root / "images" / partition
        label_dir = root / "labels" / partition
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        count = Counter()
        selected = []
        for name in (original / cfg[partition]).read_text().splitlines():
            source = original / name
            label = original / "labels" / source.parent.name / (source.stem + ".txt")
            filtered = []
            for row in label.read_text().splitlines():
                raw, _, body = row.partition(" ")
                if raw and int(raw) in class_map:
                    index = class_map[int(raw)]
                    filtered.append(f"{index} {body}")
                    count[args.classes[index]] += 1
            if not filtered:
                continue
            image = image_dir / source.name
            if not image.exists():
                os.link(source, image)
            (label_dir / label.name).write_text("\n".join(filtered) + "\n")
            selected.append(f"./{image.relative_to(root)}")
        (root / f"{partition}.txt").write_text("\n".join(selected) + "\n")
        target[partition] = f"{partition}.txt"
        print(partition, len(selected), dict(count))
    path = root / "dataset.yaml"
    path.write_text(yaml.safe_dump(target, sort_keys=False))
    print(path)


if __name__ == "__main__":
    main()
