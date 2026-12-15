#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
export PYTHONPATH="$repo"
python_bin=${PYTHON_BIN:-/home/yinqian/msmodeling-nightly/.venv/bin/python}
exec "$python_bin" -u -m cli.inference.throughput_optimizer \
  --model-id "$repo/experiments/step5-decode-6596/model" \
  --tp-sizes 4 --pp-sizes 1 --ep-sizes 32 \
  --input-length 131072 --output-length 1024 --prefix-cache-hit-rate 0.9 \
  --max-batched-tokens 16384 --disagg --tpot-limit 20 \
  --speculative-method mtp --num-speculative-tokens 3 --acceptance-length 1.8 \
  --quantize-linear-action FP8 --quantize-non-expert-linear-action NONE \
  --compilation-config multistream_overlap_shared_expert enable_sequence_parallel \
  --compile --batch-range 8 8 --log-level info \
  --device ATLAS_950_486T_96G --num-devices 32 --reserved-memory-gb 3.84 \
  --op-efficiency-profile "$repo/experiments/step5-decode-6596/mbu-profile.xlsx" \
  --op-efficiency-match operator
