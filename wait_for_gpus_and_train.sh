#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/mnt/data/jfu/workspace/StripMoE-SparK
REQUIRED_COMMIT=2acd5091dcb70f3e02c477e93c7355fe1f4d4440

cd "$PROJECT_ROOT"
echo "[$(date '+%F %T')] waiting for large compute processes to release GPUs 0-7"
while true; do
  if ! GPU_ROWS="$(nvidia-smi \
      --query-compute-apps=pid,used_gpu_memory \
      --format=csv,noheader,nounits 2>/dev/null)"; then
    echo "[$(date '+%F %T')] nvidia-smi unavailable; waiting rather than launching blindly"
    sleep 60
    continue
  fi
  # Ignore small persistent services (for example the ~700 MiB retrieval
  # server on GPU0) that were present during the verified smoke test.
  ACTIVE_PIDS="$(printf '%s\n' "$GPU_ROWS" \
    | awk -F, '$2 + 0 >= 2048 {gsub(/[[:space:]]/, "", $1); print $1}' \
    | sort -u | paste -sd, -)"
  if [[ -z "$ACTIVE_PIDS" ]]; then
    break
  fi
  echo "[$(date '+%F %T')] GPUs busy; compute pids=$ACTIVE_PIDS"
  sleep 60
done

if ! git merge-base --is-ancestor "$REQUIRED_COMMIT" HEAD; then
  echo "Refusing to train: HEAD=$(git rev-parse HEAD) does not contain $REQUIRED_COMMIT" >&2
  exit 3
fi
if ! rg -q -- '--modality_weights rgb=0.50,ir=0.50,sar=0.0' run_multimodal_pretrain.sh \
    || ! rg -q -- '--bs 128' run_multimodal_pretrain.sh \
    || ! rg -q 'static_graph=True' pretrain/main.py; then
  echo "Refusing to train: verified 1:1/batch128/static-graph settings changed" >&2
  exit 3
fi

echo "[$(date '+%F %T')] GPUs free; starting verified StripMoE 200M training"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec bash run_multimodal_pretrain.sh train
