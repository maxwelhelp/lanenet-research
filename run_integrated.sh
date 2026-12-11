#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python -m pytest -q
python integrated_flow_run.py --out results/integrated_flows.json
saved=results/integrated_checkpoints
python integrated_handoff.py --checkpoint "$saved/full-2.pt" "$saved/4-mixed.pt" "$saved/6-mixed.pt" "$saved/4-hybrid.pt" "$saved/4-guard.pt" "$saved/4-mix.pt" --out results/integrated_handoff.json
python integrated_answer_routes.py --out results/integrated_answer_routes.json
python integrated_ablate.py --checkpoint "$saved/full-2.pt" "$saved/4-mixed.pt" "$saved/6-mixed.pt" "$saved/4-hybrid.pt" "$saved/4-mix.pt" --out results/integrated_ablate.json
python integrated_fast.py --checkpoint "$saved/full-2.pt" --out results/integrated_fast.json
python integrated_train_ablate.py --out results/integrated_train_ablate.json
