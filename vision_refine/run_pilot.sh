#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

cudnn_args=()
if [[ "${VISION_NO_CUDNN:-0}" == 1 ]]; then
  cudnn_args=(--no-cudnn)
fi
if [[ -n "${VISION_CUDNN_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$VISION_CUDNN_LIB:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="$VISION_CUDNN_LIB/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
fi

python -m pytest -q vision_refine/test_refiner.py
root=vision_refine/data
out=${VISION_OUTPUT:-vision_refine/results/repro}
python -m vision_refine.prepare_data --smoke
python -m vision_refine.prepare_data
python -m vision_refine.shape_data --out "$root/shapes"

shapes="$root/shapes/dataset.yaml"
python -m vision_refine.train "${cudnn_args[@]}" --data "$shapes" --out "$out/shapes_anchor" \
  --epochs 24 --batch 16 --imgsz 128 --workers 2 --variants base
python -m vision_refine.cached "${cudnn_args[@]}" --dataset "$shapes" \
  --anchor "$out/shapes_anchor/base/weights/last.pt" --out "$out/shapes_refine" \
  --epochs 4 --imgsz 128 --batch 16 --workers 2

if [[ -n "${VISION_YOLO_SEG:-}" ]]; then
  coco="$root/coco-768-256/dataset.yaml"
  python -m vision_refine.cached "${cudnn_args[@]}" --dataset "$coco" \
    --anchor "$VISION_YOLO_SEG" --out "$out/coco_pretrained" \
    --epochs 2 --batch 16 --imgsz 320 --train-fraction .3333334 --workers 2
  seg="$out/coco_pretrained"
  python -m vision_refine.benchmark "${cudnn_args[@]}" --checkpoints \
    "$seg/base/weights/last.pt" "$seg/dense2/weights/last.pt" \
    "$seg/moe2/weights/last.pt" "$seg/lanes2/weights/last.pt" \
    "$seg/mixed2/weights/last.pt" "$seg/spatial2/weights/last.pt" \
    "$seg/spatial-fixed2/weights/last.pt" --out "$out/latency.json"
  python -m vision_refine.evaluate "${cudnn_args[@]}" --dataset "$coco" \
    --archive "$root/annotations_trainval2017.zip" --imgsz 320 --checkpoints \
    "$seg/base/weights/last.pt" "$seg/dense2/weights/last.pt" "$seg/moe2/weights/last.pt" \
    "$seg/lanes2/weights/last.pt" "$seg/feedback2/weights/last.pt" \
    --out "$out/coco_interventions/metrics.json"
fi

if [[ -n "${VISION_YOLO_DETECT:-}" ]]; then
  python -m vision_refine.cached "${cudnn_args[@]}" --dataset "$root/coco-768-256/dataset.yaml" \
    --anchor "$VISION_YOLO_DETECT" --out "$out/coco_detect" \
    --epochs 2 --batch 16 --imgsz 320 --train-fraction .3333334 --workers 2 \
    --task detect --variants base dense2 moe2 lanes2 mixed2
fi
