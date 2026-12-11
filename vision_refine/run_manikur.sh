#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -n "${VISION_CUDNN_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$VISION_CUDNN_LIB:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="$VISION_CUDNN_LIB/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec python -m vision_refine.nail_run "$@"
