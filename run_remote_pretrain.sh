#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/mnt/data/jfu/workspace
PROJECT_ROOT="$WORKSPACE/StripNet-SparK"
MANIFEST="$PROJECT_ROOT/manifests/mixed_rgb_train.final.tsv"
INIT_BACKBONE="$WORKSPACE/Strip-R-CNN/stripnet_s.pth"
FORMAL_DIR="$PROJECT_ROOT/experiments/stripnet_s_remote_200m_stable_v2"
SMOKE_DIR="$PROJECT_ROOT/experiments/stripnet_s_remote_stable_v2_smoke"
RUN_MODE="${1:-train}"
GPU_LIST="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

source "$WORKSPACE/miniconda3/etc/profile.d/conda.sh"
conda activate striprcnn
PYTHON_BIN="$CONDA_PREFIX/bin/python"
export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_LIST"
NPROC=${#GPU_ARRAY[@]}
if [[ "$NPROC" -lt 1 ]]; then
  echo "No GPU selected" >&2
  exit 2
fi
if [[ ! -s "$MANIFEST" || ! -s "$INIT_BACKBONE" ]]; then
  echo "Manifest or initial backbone is missing" >&2
  exit 2
fi

cd "$PROJECT_ROOT/pretrain"

echo "python=$PYTHON_BIN"
"$PYTHON_BIN" -c 'import sys, torch; print(f"executable={sys.executable}"); print(f"torch={torch.__version__}, cuda={torch.version.cuda}, available={torch.cuda.is_available()}")'

COMMON_ARGS=(
  --data_path "$MANIFEST"
  --model stripnet_s
  --input_size 224
  --mask 0.60
  --opt adamw
  --ada 0.95
  # Global batch 1024 scales this to lr=1e-4.  This is deliberately half of
  # the first run because we are continuing from a strong ImageNet backbone.
  --base_lr 0.000025
  --wd 0.05
  --wde 0.05
  --dp 0.10
  --clip 5
  --dataloader_workers 6
  --domain_weights target_remote=0.35,static_remote=0.30,aerial_video=0.15,road=0.10,general=0.10
  # FP16 produced repeated Inf/NaN gradient norms in the first run.  Use FP32
  # and make non-finite gradients fatal in pretrain/main.py.
  --no-amp
)

if [[ "$RUN_MODE" == "smoke" ]]; then
  exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" main.py \
    "${COMMON_ARGS[@]}" \
    --exp_name stripnet_s_remote_stable_v2_smoke \
    --exp_dir "$SMOKE_DIR" \
    --init_backbone "$INIT_BACKBONE" \
    --bs 1024 \
    --samples_per_epoch 8192 \
    --ep 1 \
    --wp_ep 0 \
    --milestone_samples ''
fi

if [[ "$RUN_MODE" != "train" ]]; then
  echo "Usage: $0 [smoke|train]" >&2
  exit 2
fi

RESUME_ARGS=(--init_backbone "$INIT_BACKBONE")
LATEST="$FORMAL_DIR/stripnet_s_remote_withdecoder_latest.pth"
if [[ -s "$LATEST" ]]; then
  RESUME_ARGS=(--resume_from "$LATEST")
  echo "Resuming from $LATEST"
fi

exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" main.py \
  "${COMMON_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  --exp_name stripnet_s_remote_200m_stable_v2 \
  --exp_dir "$FORMAL_DIR" \
  --bs 1024 \
  --samples_per_epoch 1000000 \
  --ep 200 \
  --wp_ep 10 \
  --milestone_samples 25000000,50000000,100000000,150000000,200000000
