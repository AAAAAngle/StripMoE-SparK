#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/mnt/data/jfu/workspace
PROJECT_ROOT="$WORKSPACE/StripMoE-SparK"
RGB_MANIFEST="$WORKSPACE/StripNet-SparK/manifests/mixed_rgb_train.final.tsv"
INFRARED_ROOT="$WORKSPACE/data/红外"
MANIFEST="$PROJECT_ROOT/manifests/mixed_rgb_ir_train.json"
IR_MANIFEST="$PROJECT_ROOT/manifests/infrared_train.tsv"
HOLDOUT_MANIFEST="$PROJECT_ROOT/manifests/infrared_holdout.tsv"
INIT_BACKBONE="$WORKSPACE/StripNet-SparK/experiments/stripnet_s_remote_200m_stable_v2/stripnet_s_remote_pretrained.pth"
FORMAL_DIR="$PROJECT_ROOT/experiments/stripmoe_s_rgb_ir_200m"
SMOKE_DIR="$PROJECT_ROOT/experiments/stripmoe_s_rgb_ir_smoke"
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

if [[ "$RUN_MODE" == "manifest" || ! -s "$MANIFEST" ]]; then
  "$PYTHON_BIN" "$PROJECT_ROOT/tools/build_multimodal_manifest.py" \
    --rgb-manifest "$RGB_MANIFEST" \
    --infrared-root "$INFRARED_ROOT" \
    --output "$IR_MANIFEST" \
    --index-output "$MANIFEST" \
    --holdout-output "$HOLDOUT_MANIFEST" \
    --holdout-fraction 0.02 \
    --verify
  if [[ "$RUN_MODE" == "manifest" ]]; then
    exit 0
  fi
fi

if [[ ! -s "$MANIFEST" || ! -s "$IR_MANIFEST" || ! -s "$INIT_BACKBONE" ]]; then
  echo "Manifest, IR manifest or RGB initial backbone is missing" >&2
  exit 2
fi

cd "$PROJECT_ROOT/pretrain"
echo "python=$PYTHON_BIN"
"$PYTHON_BIN" -c 'import sys, torch; print(f"executable={sys.executable}"); print(f"torch={torch.__version__}, cuda={torch.version.cuda}, available={torch.cuda.is_available()}")'

COMMON_ARGS=(
  --data_path "$MANIFEST"
  --model stripmoe_s
  --input_size 224
  --mask 0.60
  --opt adamw
  --ada 0.95
  # With global batch 128 this gives an actual peak LR of 2.5e-6. The
  # conservative LR is intentional while new adapters/experts stabilize.
  --base_lr 0.000005
  --wd 0.05
  --wde 0.05
  --dp 0.10
  --clip 5
  --dataloader_workers 6
  --modality_weights rgb=0.50,ir=0.50,sar=0.0
  --domain_weights target_remote=0.35,static_remote=0.30,aerial_video=0.15,road=0.10,general=0.10,infrared=1.0
  --moe_stages 3,4
  --num_collaborative 4
  --moe_top_k 2
  --balance_loss_weight 0.01
  --phase_a_epochs 5
  --phase_b_epochs 25
  --shared_lr_scale 0.10
  --no-amp
)

if [[ "$RUN_MODE" == "smoke" ]]; then
  exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" main.py \
    "${COMMON_ARGS[@]}" \
    --exp_name stripmoe_s_rgb_ir_smoke \
    --exp_dir "$SMOKE_DIR" \
    --init_backbone "$INIT_BACKBONE" \
    --bs 32 \
    --samples_per_epoch 64 \
    --ep 1 \
    --wp_ep 0 \
    --milestone_samples ''
fi

if [[ "$RUN_MODE" != "train" ]]; then
  echo "Usage: $0 [manifest|smoke|train]" >&2
  exit 2
fi

RESUME_ARGS=(--init_backbone "$INIT_BACKBONE")
LATEST="$FORMAL_DIR/stripmoe_s_multimodal_withdecoder_latest.pth"
if [[ -s "$LATEST" ]]; then
  RESUME_ARGS=(--resume_from "$LATEST")
  echo "Resuming from $LATEST"
fi

exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" main.py \
  "${COMMON_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  --exp_name stripmoe_s_rgb_ir_200m \
  --exp_dir "$FORMAL_DIR" \
  --bs 128 \
  --samples_per_epoch 1000000 \
  --ep 200 \
  --wp_ep 5 \
  --milestone_samples 5000000,25000000,50000000,100000000,150000000,200000000
