#!/usr/bin/env bash
set -euo pipefail

# Run from project root.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

for var in HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE TORCH_HOME XDG_CACHE_HOME DD_ROOT DD_DATA_ROOT DD_TRAIN_DATA DD_VAL_DATA; do
  if [[ -z "${!var:-}" ]]; then
    echo "Missing required env var: $var" >&2
    exit 1
  fi
done

python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA required for this script'; print('cuda_available=True')"

export PYTHONPATH="$ROOT_DIR/external/DriveDreamer/dreamer-train:$ROOT_DIR/external/DriveDreamer/dreamer-datasets:$ROOT_DIR/external/DriveDreamer/dreamer-train/projects/DriveDreamer:${PYTHONPATH:-}"

echo "[1/4] Training DriveDreamer stage-1"
python3 external/DriveDreamer/dreamer-train/projects/launch.py \
  --project_name DriveDreamer \
  --config_name drivedreamer-img_sd15_corners_hdmap_res448 \
  --runners drivedreamer.DriveDreamerTrainer

echo "[2/4] Resolving latest DriveDreamer checkpoint path"
python3 scripts/resolve_dd_checkpoint.py \
  --models-dir "${DD_EXP_DIR:-exp}/drivedreamer-img_sd15_corners_hdmap_res448/models" \
  --config configs/physcond_wma_dd_mini.yaml

echo "[3/4] Building DriveDreamer attack manifest (val split)"
python3 scripts/build_manifest_dd.py \
  --external-root external/DriveDreamer \
  --data "${DD_VAL_DATA}" \
  --out data/dd_val \
  --max-samples 32

echo "[4/4] Running PhysCond-WMA in both mode"
PYTHONPATH=src python3 scripts/run_attack.py \
  --config configs/physcond_wma_dd_mini.yaml \
  --mode both \
  --save-dir exp/physcond_wma_dd_mini

echo "Done. Outputs in exp/physcond_wma_dd_mini"
