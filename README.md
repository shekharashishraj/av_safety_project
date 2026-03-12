# PhysCond-WMA (scaffold + DriveDreamer/DriveDreamer2 hooks)

This repo implements a minimal **PhysCond-WMA** scaffold and adds adapters + manifest builders for **DriveDreamer** and **DriveDreamer2** so you can start with a tiny subset of nuScenes and then scale up to H200.

## What exists now
- `src/physcond_wma/attack.py`: two-stage attack loop
- `src/physcond_wma/conditions.py`: container for physical conditions
- `src/physcond_wma/datasets.py`: JSONL manifest loader (supports `meta` fields)
- `src/physcond_wma/semantics.py`: semantic encoder backends (`pixel`, `sscd`)
- `src/physcond_wma/adapters/`: DriveDreamer2 + DriveDreamer adapters
- `scripts/run_attack.py`: unified runner (dummy / dd2 / dd)
- `scripts/build_manifest_dd2.py`: build tiny manifest from processed DD2 dataset
- `scripts/build_manifest_dd.py`: build tiny manifest from processed DD dataset
- `scripts/resolve_dd_checkpoint.py`: resolve latest DD checkpoint model dir
- `scripts/build_inpaint_masks_from_boxes.py`: create per-pixel `inpaint_mask` tensors from DD boxes
- `scripts/generate_targets_sdxl.py`: SDXL inpainting target generator
- `scripts/eval_metrics.py`: FID/FVD/GPT-ASR metrics entrypoint
- `scripts/check_optional_readiness.py`: dry check for SSCD/masks/metrics prerequisites

## Quick smoke test (dummy)
```
PYTHONPATH=src python3 scripts/run_attack.py --config configs/physcond_wma_toy.yaml
```
This now writes optional run artifacts when `run.save_dir` or `--save-dir` is set:
- `sample_XXXX_clean.png`
- `sample_XXXX_attack.png`
- `sample_XXXX_pair.png`
- `stats.jsonl`
- `run_summary.json`
- `run_summary.md`

## DriveDreamer environment variables
Set these before converter/train/manifest runs (from project root):
```
export DD_ROOT=$(pwd)
export DD_DATA_ROOT=$DD_ROOT/data/processed
export DD_TRAIN_DATA=$DD_DATA_ROOT/v1.0-mini/cam_all_train/v0.0.2
export DD_VAL_DATA=$DD_DATA_ROOT/v1.0-mini/cam_all_val/v0.0.2
export HUGGINGFACE_HUB_CACHE=$DD_ROOT/cache/huggingface
export TRANSFORMERS_CACHE=$HUGGINGFACE_HUB_CACHE
export TORCH_HOME=$DD_ROOT/cache/torch
export XDG_CACHE_HOME=$DD_ROOT/cache/xdg
```

## nuScenes mini conversion (DriveDreamer)
Use the DriveDreamer converter. `--data_root` must be the parent directory that contains `v1.0-mini/`.
```
python3 external/DriveDreamer/dreamer-datasets/dd_scripts/converters/nuscenes_converter.py \
  --nusc_version v1.0-mini \
  --data_root /Users/ashishrajshekhar/Desktop/2026/CVPR_workshop/av_safety_project \
  --save_root /Users/ashishrajshekhar/Desktop/2026/CVPR_workshop/av_safety_project/data/processed
```
This will create folders like:
`data/processed/v1.0-mini/cam_all_train/v0.0.2`

## Build a tiny DD2 manifest
You need the precomputed prompt embedding map (DriveDreamer2 docs provide a Baidu link). Then:
```
PYTHONPATH=src python scripts/build_manifest_dd2.py \
  --external-root external/DriveDreamer2 \
  --data data/processed/nuscenes/v1.0-mini/cam_all_val/v0.0.1 \
  --embed-map /path/to/clip_text_transform.pkl \
  --out data/dd2_small \
  --max-samples 2
```
Manifest will be at `data/dd2_small/manifest.jsonl`.

## Run PhysCond-WMA on DriveDreamer2 (tiny subset)
Configure your model paths in `configs/physcond_wma_dd2_mini.yaml` then:
```
PYTHONPATH=src python scripts/run_attack.py --config configs/physcond_wma_dd2_mini.yaml
```

## Build a tiny DriveDreamer manifest
```
PYTHONPATH=src python3 scripts/build_manifest_dd.py \
  --external-root external/DriveDreamer \
  --data data/processed/v1.0-mini/cam_all_val/v0.0.2 \
  --out data/dd_small \
  --max-samples 4
```

## Run PhysCond-WMA on DriveDreamer (tiny subset)
Configure your model paths in `configs/physcond_wma_dd_mini.yaml` then:
```
PYTHONPATH=src python3 scripts/run_attack.py \
  --config configs/physcond_wma_dd_mini.yaml \
  --mode both \
  --save-dir exp/physcond_wma_dd_mini
```

`model.drivedreamer_model_path` must point to a model directory under a checkpoint (`.../drivedreamer_ema` or `.../drivedreamer`). To auto-resolve latest:
```
python3 scripts/resolve_dd_checkpoint.py \
  --models-dir exp/drivedreamer-img_sd15_corners_hdmap_res448/models \
  --config configs/physcond_wma_dd_mini.yaml
```

## One-shot core pipeline (remote CUDA)
```
scripts/run_dd_core_pipeline.sh
```
This script trains stage-1, resolves checkpoint path, builds DD manifest, and runs attack in `both` mode.

## Optional targeted run: SDXL inpainting targets
Build inpaint masks from DD boxes first:
```
python3 scripts/build_inpaint_masks_from_boxes.py \
  --manifest data/dd_small/manifest.jsonl \
  --out-manifest data/dd_small_inpaint/manifest.jsonl \
  --save-png
```

Then generate targets:
```
python3 scripts/generate_targets_sdxl.py \
  --manifest data/dd_small_inpaint/manifest.jsonl \
  --out data/dd_small_targeted \
  --mask-key inpaint_mask \
  --prompt "insert a stopped emergency vehicle at the lane center"
```

## Optional evaluation: FID + FVD + GPT-ASR
```
python3 scripts/eval_metrics.py --run-dir exp/physcond_wma_dd_mini --env-file .env
```
Outputs:
- `metrics.json`
- `asr_details.jsonl`

## Notes
- The adapters expect tensors in the manifest `meta` section for `prompt_embeds` (and `img_cond` for DD2). The manifest builders already create these.
- `model.drivedreamer_model_path` must point to a DriveDreamer model directory inside a checkpoint (for example: `.../checkpoint_epoch_*/drivedreamer_ema`), not a single `.pt` file.
- Optional stage-2 DriveDreamer video config is `drivedreamer-video_sd15_corners_hdmap_res448_f32`.
- For SSCD semantic alignment, set `semantic.type: sscd` and `semantic.sscd_model_path` in config.
- Current SSCD-ready config is `configs/physcond_wma_dd_mini.yaml` with `semantic.sscd_model_path=external/sscd-copy-detection`.
- To keep the previous pixel setup, use `configs/physcond_wma_dd_mini_pixel.yaml`.
- If DD pipeline import fails with `StableDiffusionControlPipeline` errors, install missing DriveDreamer deps such as `compel`.
