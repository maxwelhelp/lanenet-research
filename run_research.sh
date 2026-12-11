#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
mkdir -p results

run() {
    python series.py "$@"
    python report_series.py
}

cycle() {
    run base loop --long --shuffle --steps 220 --eval-n 2048 --out results/series_t3.json
    run base loop stack4 --long --hidden 300 --out results/h2_width.json
    run base loop stack4 loop-exit loop-aux01 loop-aux03 --out results/h2_params.json
}

following() {
    local opts=(--steps 180 --eval-every 45)
    run base read-keyed read-dynq read-topk write-topk write-topk-erase "${opts[@]}" --out results/h1_route.json
    run base mix-static mix-keyed mix-sinkhorn ffn-grouped ffn-grouped-mix ffn-lowrank "${opts[@]}" --out results/h5_mix.json
    run ffn-none "${opts[@]}" --out results/h5_ffn_light.json
    run branch-one branch-same branch-mixed branch-act branch-gated "${opts[@]}" --out results/h4_branches.json
    run base wide6 many12 many24 many24-topk many24-topk8 many24-read-topk many24-zoo hom-diag "${opts[@]}" --out results/h6_zoo.json
    run base erase-gain erase-e1 erase-rank1 --overwrite "${opts[@]}" --out results/h7_params.json
    run base erase-gain erase-e1 erase-rank1 --overwrite "${opts[@]}" --hidden 300 --out results/h7_width.json
    run loop stack4-untied --hidden 300 --out results/h2_same_start.json
    run wide6-op8 many24-core many24 "${opts[@]}" --out results/h6_palette.json
    run many24-zoo-strong "${opts[@]}" --out results/h6_sparse_follow.json
}

python -m pytest -q
case "${1:-all}" in
    all) cycle; following ;;
    cycle) cycle ;;
    following) following ;;
    *) printf 'Usage: %s [all|cycle|following]\n' "$0" >&2; exit 2 ;;
esac
