"""Build a read-only, stratified Manikur view and check for split duplicates."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import yaml


def signature(path):
    data = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable image {path}")
    height, width = img.shape
    coeff = cv2.dct(cv2.resize(img, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
    fingerprint = int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")
    return hashlib.sha256(data).hexdigest(), fingerprint, width / height


def rows(root, split):
    for img in sorted((root / split / "images").iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        label = root / split / "labels" / (img.stem + ".txt")
        polygons = [[float(v) for v in line.split()] for line in label.read_text().splitlines() if line.strip()]
        if not polygons or any(len(p) < 7 or len(p) % 2 == 0 or p[0] != 0
                               or any(not 0 <= v <= 1 for v in p[1:]) for p in polygons):
            raise ValueError(f"expected normalized class-0 polygons in {label}")
        smallest = min(min(max(p[1::2]) - min(p[1::2]), max(p[2::2]) - min(p[2::2])) for p in polygons)
        yield img, label, (min(len(polygons), 6), min(int(smallest * 20), 3))


def stratified(data, size, seed):
    rng = random.Random(seed)
    strata = defaultdict(list)
    for row in data:
        strata[row[2]].append(row)
    bins = list(strata.values())
    for group in bins:
        rng.shuffle(group)
    ordered = sorted(((i / len(group), rng.random(), record) for group in bins
                      for i, record in enumerate(group)))
    return [t[2] for t in ordered[:size]]


def prepare(source, output, count, val_count, seed):
    cv2.setNumThreads(1)
    train, val = list(rows(source, "train")), list(rows(source, "valid"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        val_hashes = list(pool.map(signature, (r[0] for r in val)))
        train_hashes = list(pool.map(signature, (r[0] for r in train)))
    val_sha = {x[0] for x in val_hashes}
    removed = {"exact": 0, "near": 0}
    allowed = []
    seen = set()
    for row, (sha, phash, aspect) in zip(train, train_hashes):
        if sha in val_sha or sha in seen:
            removed["exact"] += 1
        elif any(abs(aspect / ratio - 1) < .08 and (phash ^ other).bit_count() <= 4
                 for _, other, ratio in val_hashes):
            removed["near"] += 1
        else:
            allowed.append(row)
            seen.add(sha)
    selected = {"train": stratified(allowed, count, seed),
                "val": stratified(val, val_count, seed) if val_count else val}
    if len(selected["train"]) != count or not selected["val"]:
        raise ValueError("dataset is too small after duplicate screening")
    manifest = {"source": str(source), "removed": removed, "seed": seed}
    for split, records in selected.items():
        imgs = output / "images" / split
        labs = output / "labels" / split
        imgs.mkdir(parents=True, exist_ok=True)
        labs.mkdir(parents=True, exist_ok=True)
        manifest[split] = []
        for index, (image, label, bucket) in enumerate(records):
            image_name = f"{index:05d}{image.suffix.lower()}"
            label_name = f"{index:05d}.txt"
            shutil.copyfile(image, imgs / image_name)
            shutil.copyfile(label, labs / label_name)
            manifest[split].append({"sample": image_name, "original": str(image), "stratum": bucket})
    (output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dataset = {"path": str(output), "train": "images/train", "val": "images/val", "names": ["nail"]}
    path = output / "dataset.yaml"
    path.write_text(yaml.safe_dump(dataset))
    return path
