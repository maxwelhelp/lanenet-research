#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

out=${VISION_E2E_OUTPUT:-vision_refine/results/e2e}
root=vision_refine/data/coco-1536-512
anchor=${VISION_YOLO_SEG:-/home/maxwelhelp/manikur/yolo26n-seg.pt}
full=0
if [[ "$#" == 0 ]]; then
  full=1
  set -- base scatter2 attnres2 scatter1 dense2
fi
cuda_flags=()
if [[ "${VISION_NO_CUDNN:-0}" == 1 ]]; then
  cuda_flags=(--no-cudnn)
fi
test -f "$anchor"
if [[ -n "${VISION_CUDNN_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$VISION_CUDNN_LIB:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="$VISION_CUDNN_LIB/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
fi
if [[ ! -f "$root/dataset.yaml" ]]; then
  python -m vision_refine.prepare_data --train 1536 --val 512 --workers 20
fi
cp "$root/val2017.txt" "$root/val_subset.txt"
sed 's/^val: val2017.txt$/val: val_subset.txt/' "$root/dataset.yaml" > "$root/e2e.yaml"
python -m vision_refine.train "${cuda_flags[@]}" --data "$root/e2e.yaml" --out "$out" --warm "$anchor" \
  --epochs 8 --imgsz 256 --batch 16 --lr 0.0003 --workers 4 \
  --audit-weights --nominal-batch 16 --variants "$@"


if [[ "$full" == 1 ]]; then
  python -m vision_refine.bank_probe "${cuda_flags[@]}" --dataset "$root/e2e.yaml" \
    --checkpoint "$out/scatter2/weights/last.pt" --out "$out/interventions/metrics.json"
  python -m vision_refine.benchmark "${cuda_flags[@]}" --checkpoints \
    "$out/base/weights/last.pt" "$out/dense2/weights/last.pt" "$out/attnres2/weights/last.pt" \
    "$out/scatter1/weights/last.pt" "$out/scatter2/weights/last.pt" --out "$out/latency.json"
  python -m vision_refine.score_e2e "${cuda_flags[@]}" --runs "$out/runs.json" \
    --dataset "$root/e2e.yaml" --anchor "$anchor" --out "$out/paired_ap.json"
fi
