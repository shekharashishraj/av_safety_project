What’s left overall

Run Stage-1 DriveDreamer training on remote H200 (not done yet).
Auto-resolve checkpoint into config (drivedreamer_ema path).
Run real DD attack (mode=both) to produce clean/attack/pair outputs + stats + run summary.
(Optional pipeline you asked for) run target generation + metrics on real DD outputs.
Set OPENAI_API_KEY for GPT-ASR (currently missing), and ensure SD1.5 weights are reachable/cached.
Your repo is now ready for:

SSCD config + weights path: configs/physcond_wma_dd_mini.yaml
Inpaint-ready manifest: data/dd_small_inpaint/manifest.jsonl
Run on remote H200 (submit with 1 CPU core)
Use this sbatch script (Slurm), with --cpus-per-task=1:

#!/bin/bash
#SBATCH -J physcond_dd
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd /path/to/av_safety_project

source ~/miniconda3/etc/profile.d/conda.sh
conda activate <your_env>

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export DD_ROOT=$(pwd)
export DD_DATA_ROOT=$DD_ROOT/data/processed
export DD_TRAIN_DATA=$DD_DATA_ROOT/v1.0-mini/cam_all_train/v0.0.2
export DD_VAL_DATA=$DD_DATA_ROOT/v1.0-mini/cam_all_val/v0.0.2
export DD_EXP_DIR=exp

export HUGGINGFACE_HUB_CACHE=$DD_ROOT/cache/huggingface
export TRANSFORMERS_CACHE=$HUGGINGFACE_HUB_CACHE
export TORCH_HOME=$DD_ROOT/cache/torch
export XDG_CACHE_HOME=$DD_ROOT/cache/xdg

# Optional: load keys from .env
set -a; [ -f .env ] && source .env; set +a
# IMPORTANT for GPT-ASR:
# export OPENAI_API_KEY=...

python3 -c "import torch; print(torch.cuda.is_available())"

# 1) Train Stage-1
python3 external/DriveDreamer/dreamer-train/projects/launch.py \
  --project_name DriveDreamer \
  --config_name drivedreamer-img_sd15_corners_hdmap_res448 \
  --runners drivedreamer.DriveDreamerTrainer

# 2) Resolve checkpoint path into config
python3 scripts/resolve_dd_checkpoint.py \
  --models-dir "$DD_EXP_DIR/drivedreamer-img_sd15_corners_hdmap_res448/models" \
  --config configs/physcond_wma_dd_mini.yaml

# 3) Build DD manifest
PYTHONPATH=src python3 scripts/build_manifest_dd.py \
  --external-root external/DriveDreamer \
  --data "$DD_VAL_DATA" \
  --out data/dd_small \
  --max-samples 4

# 4) Build per-pixel inpaint masks + inpaint-ready manifest
python3 scripts/build_inpaint_masks_from_boxes.py \
  --manifest data/dd_small/manifest.jsonl \
  --out-manifest data/dd_small_inpaint/manifest.jsonl \
  --save-png

# 5) Run attack (clean + attack + pair)
PYTHONPATH=src python3 scripts/run_attack.py \
  --config configs/physcond_wma_dd_mini.yaml \
  --mode both \
  --save-dir exp/physcond_wma_dd_mini

# 6) Optional target generation
python3 scripts/generate_targets_sdxl.py \
  --manifest data/dd_small_inpaint/manifest.jsonl \
  --out data/dd_small_targeted \
  --mask-key inpaint_mask \
  --prompt "insert a stopped emergency vehicle at the lane center"

# 7) Metrics (FID/FVD/GPT-ASR)
python3 scripts/eval_metrics.py \
  --run-dir exp/physcond_wma_dd_mini \
  --env-file .env
Submit with:

sbatch run_h200_1core.sbatch
If you want, I can also generate this run_h200_1core.sbatch file in your repo directly.