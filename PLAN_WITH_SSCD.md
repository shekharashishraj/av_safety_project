---
name: PhysCond-WMA DriveDreamer replication
overview: "A step-by-step plan to replicate the PhysCond-WMA paper pipeline on DriveDreamer: environment and data preparation, official DriveDreamer training (stage-1 image, optional stage-2 video), manifest build, attack config and execution, and optional paper-faithful additions (SSCD, beta term, target generation, evaluation)."
todos: []
isProject: false
---

# PhysCond-WMA paper replication plan (DriveDreamer)

## Implementation status (2026-03-10)

- ✅ Core attack runner wiring is implemented:
  - `scripts/run_attack.py` supports `--mode {clean,attack,both}` and `--save-dir`.
  - Per-sample outputs: `*_clean.png`, `*_attack.png`, `*_pair.png`, plus `stats.jsonl`.
  - Run handoff artifacts: `run_summary.json` and `run_summary.md`.
- ✅ DriveDreamer env/cache handling is implemented:
  - `external/DriveDreamer/ENV.py` now respects user-provided cache env vars.
- ✅ Stage-2 beta path is implemented:
  - `AttackConfig` now includes `beta` and `lambda_stage2`.
  - Stage-2 update now uses `(1 - lambda_stage2) * (grad_sem - beta * grad_diff)`.
- ✅ SSCD semantic mode is now wired and locally provisioned:
  - `semantic.type: pixel|sscd` config switch.
  - `semantic.sscd_model_path` support in `src/physcond_wma/semantics.py`.
  - Local model clone available at `external/sscd-copy-detection`.
- ✅ Optional target/eval scripts are implemented:
  - `scripts/build_inpaint_masks_from_boxes.py` (build per-pixel inpaint masks from DD `boxes`).
  - `scripts/generate_targets_sdxl.py` (SDXL inpainting target generation).
  - `scripts/eval_metrics.py` (FID/FVD/GPT-ASR).
  - `scripts/check_optional_readiness.py` (dry check for steps 5/6/7 inputs).
- ✅ Core automation helpers are implemented:
  - `scripts/resolve_dd_checkpoint.py` resolves latest `drivedreamer_ema`/`drivedreamer`.
  - `scripts/run_dd_core_pipeline.sh` orchestrates stage-1 train → checkpoint resolve → manifest build → attack run.
- ⚠️ Still execution-dependent on remote CUDA machine:
  - Stage-1 DriveDreamer training from scratch.
  - Full DD run in `mode=both` with real checkpoint/manifest.
  - Final generated artifact counts and sample-level failure list from that remote run.
  - GPT-ASR final run still requires a real `OPENAI_API_KEY`.

## Scope

- **In scope:** Reproduce the **attack pipeline** end-to-end: train DriveDreamer (official recipe), build attack-ready manifest, run PhysCond-WMA, compare clean vs attacked outputs.
- **Optional (paper-faithful numbers):** SSCD encoder, beta term in stage 2, target generation, FID/FVD/ASR and downstream eval scripts.

---

## 1. Environment and paths

- **Conda env** per [external/DriveDreamer/DOCS/install.md](external/DriveDreamer/DOCS/install.md): Python 3.10, PyTorch ≥2.2, CUDA 12.1, and the listed pip deps (nuscenes-devkit, lmdb, decord, accelerate, transformers, diffusers, deepspeed, etc.).
- **Project layout:** Run all commands from the **av_safety_project** root so that `external/DriveDreamer`, `data/`, `configs/`, `scripts/`, and `src/` resolve correctly.
- **DriveDreamer env vars** (for training): Set `DD_ROOT` to av_safety_project root; set `DD_DATA_ROOT` to the processed data root (e.g. `data/processed`); set `DD_TRAIN_DATA` and `DD_VAL_DATA` to the concrete train/val paths under that root (see step 2). Optionally `DD_EXP_DIR` for experiment/checkpoint output (default: `exp`).

```mermaid
flowchart LR
  subgraph env [Environment]
    Conda[Conda + PyTorch/CUDA]
    Pip[pip deps from install.md]
  end
  subgraph paths [Paths]
    DD_ROOT[DD_ROOT = project root]
    DD_DATA[DD_DATA_ROOT + train/val]
    EXP[DD_EXP_DIR for ckpts]
  end
  Conda --> DD_ROOT
  Pip --> DD_ROOT
  DD_ROOT --> DD_DATA
  DD_ROOT --> EXP
```



---

## 2. nuScenes data and DriveDreamer format

- **Raw nuScenes:** Ensure `v1.0-mini` (or full `v1.0-trainval`) is available at a known `DATA_ROOT` (e.g. project root `v1.0-mini` or a symlink).
- **Convert to DriveDreamer format** using the **DriveDreamer** converter (not DD2):
  - From project root, run the converter under `external/DriveDreamer` so that `dreamer_datasets` and `ENV` resolve (the converter imports `ENV` and `dreamer_datasets`).
  - Example:

```bash
    # From av_safety_project root; set DATA_ROOT and SAVE_ROOT as needed
    python external/DriveDreamer/dreamer-datasets/dd_scripts/converters/nuscenes_converter.py \
      --nusc_version v1.0-mini \
      --data_root <path_to_raw_nuscenes> \
      --save_root data/processed
    

```

- Output structure: `data/processed/v1.0-mini/cam_all_train/<version>/` and `cam_all_val/<version>/` (version is typically `v0.0.1` or `v0.0.2`; converter defaults in the script).
- **DriveDreamer config path alignment:** In [external/DriveDreamer/dreamer-train/projects/DriveDreamer/configs/drivedreamer-img_sd15_corners_hdmap_res448.py](external/DriveDreamer/dreamer-train/projects/DriveDreamer/configs/drivedreamer-img_sd15_corners_hdmap_res448.py), `train_data` / `test_data` default to `{data_root}/v1.0-mini/cam_all_train/v0.0.2` and `.../cam_all_val/v0.0.2`. Set `DD_DATA_ROOT=data/processed` (absolute or relative from where you run) and, if the converter produced a different version (e.g. `v0.0.1`), set `DD_TRAIN_DATA` and `DD_VAL_DATA` explicitly to those paths.

---

## 3. DriveDreamer training (official recipe)

- **Stage 1 – Image model (required for PhysCond-WMA):**
  - Config: `drivedreamer-img_sd15_corners_hdmap_res448`.
  - From project root, with env set (e.g. `DD_ROOT`, `DD_DATA_ROOT`, `DD_TRAIN_DATA`, `DD_VAL_DATA`), and with `PYTHONPATH` or `sys.path` so that `dreamer_train`, `dreamer_datasets`, and `drivedreamer` are importable (e.g. add `external/DriveDreamer/dreamer-train`, `external/DriveDreamer/dreamer-datasets`, `external/DriveDreamer/dreamer-train/projects/DriveDreamer`), run:

```bash
    python external/DriveDreamer/dreamer-train/projects/launch.py \
      --project_name DriveDreamer \
      --config_name drivedreamer-img_sd15_corners_hdmap_res448 \
      --runners drivedreamer.DriveDreamerTrainer
    

```

- Checkpoints and logs go to `exp/drivedreamer-img_sd15_corners_hdmap_res448` (or `DD_EXP_DIR`/config name). Note the **stage-1 checkpoint path** (e.g. last `.pt` or similar under that exp dir) for `drivedreamer_model_path` in the attack config.
- **Stage 2 – Video model (optional):** Only needed if you want video-generation evaluation. Use config `drivedreamer-video_sd15_corners_hdmap_res448_f32`, set `ckpt_2d` to the stage-1 checkpoint, then run `DriveDreamerTrainer` with that config. PhysCond-WMA in this repo runs on the **image**-conditioned pipeline, so stage-1 is sufficient for pipeline replication.

---

## 4. Build DriveDreamer manifest for PhysCond-WMA

- The attack reads conditions and targets from a JSONL manifest; [scripts/build_manifest_dd.py](scripts/build_manifest_dd.py) builds it from the **same** processed dataset DriveDreamer was trained on (same format and version).
- Run from project root:

```bash
  PYTHONPATH=src python scripts/build_manifest_dd.py \
    --external-root external/DriveDreamer \
    --data data/processed/v1.0-mini/cam_all_val/<version> \
    --out data/dd_small \
    --max-samples 4
  

```

  Use the same `cam_all_val` path and version as in step 2 (and that matches `DD_VAL_DATA` if set). This creates `data/dd_small/manifest.jsonl` and the `conditions/`, `targets/`, `meta/` dirs with `.pt` files.

- If you use a different output dir (e.g. `data/dd_val`), set `data.manifest` in the attack config to that manifest path.

---

## 5. Configure and run PhysCond-WMA on DriveDreamer

- **Config:** [configs/physcond_wma_dd_mini.yaml](configs/physcond_wma_dd_mini.yaml).
  - Set `model.drivedreamer_model_path` to the **absolute or relative path** of your stage-1 DriveDreamer checkpoint (from step 3).
  - Set `model.pretrained` to `runwayml/stable-diffusion-v1-5` (or leave as-is if already set).
  - Set `data.manifest` to the manifest built in step 4 (e.g. `data/dd_small/manifest.jsonl`) and `data.max_samples` as needed.
  - Paper-aligned hyperparameters (optional): `tau: 0.15`, `num_inference_steps: 25`; resolution 448×256 is already set by the adapter from manifest `meta` (height/width). Adjust `attack` (e.g. `step_size_stage1`, `step_size_stage2`, `momentum`) to match paper Table / section 5 if desired.
- **Run attack** from project root:

```bash
  PYTHONPATH=src python scripts/run_attack.py --config configs/physcond_wma_dd_mini.yaml
  

```

- **Sanity check:** Run the dummy pipeline first: `PYTHONPATH=src python scripts/run_attack.py --config configs/physcond_wma_toy.yaml`.

---

## 6. Qualitative comparison

- After a successful run, you have adversarial conditions and the denoised latent (and possibly decoded frames if the adapter exposes them). To compare **clean vs attacked**:
  - Run inference **without** the attack (same manifest, no perturbation) to get clean outputs, then run again **with** the attack to get attacked outputs (same script with the same config; the script currently runs the attack by default). If the runner does not support a "clean-only" mode, add a minimal flag or second config that sets `eps: 0` / no perturbation so both clean and attacked runs use the same data and model.
  - Compare visuals (and optionally save frames/videos) to confirm semantic or structural differences as in the paper.

---

## 7. Optional: paper-faithful additions (for replicating reported numbers)

- **SSCD encoder:** Replace the placeholder in src/physcond_wma/semantics.py (e.g. `PixelEncoder`) with an encoder that uses SSCD. **Use the model at Hugging Face:** `m3/sscd-copy-detection` — clone with `git clone https://huggingface.co/m3/sscd-copy-detection` and load it in an `SSCDEncoder` class that implements `SemanticEncoder`: takes decoded frames (or crops), returns an embedding, and use it in `semantic_alignment_loss` so targeted attacks align to the paper’s semantic metric.
- **Beta term in stage 2:** In src/physcond_wma/attack.py, in the stage-2 branch, compute both the semantic alignment gradient and the diffusion-loss gradient; form the update as (1 − λ)(∇𝒜 − β·∇ℒ_diff), then apply momentum and delta update. Add `beta` to AttackConfig and to the YAML config (paper uses β = 0.6).
- **Target generation:** Add a small script that uses an SDXL-inpainting pipeline (e.g. `diffusers`) to generate target frames from clean frames + mask + text (as in paper supplement). Write these targets into the manifest or a separate target list and point the attack at them for targeted runs.
- **Evaluation scripts:** Add scripts to compute FID (frame-level), FVD (video-level), and ASR (GPT or human rubric). Optionally add downstream evaluation (e.g. FCOS3D, ST-P3, VAD) on clean vs attacked data. These are not required for pipeline replication but needed for exact replication of Table 1–3.

---

## Dependency summary


| Step                  | Depends on                                                                  |
| --------------------- | --------------------------------------------------------------------------- |
| 2. Data convert       | Raw nuScenes; DriveDreamer converter deps (nuscenes-devkit, etc.)           |
| 3. DriveDreamer train | Step 2; GPU; correct DD_* env vars and Python path                          |
| 4. Manifest build     | Step 2 (same processed paths); DriveDreamer deps for load_dataset/transform |
| 5. PhysCond-WMA run   | Step 3 (checkpoint), Step 4 (manifest); config paths set                    |
| 6. Compare            | Step 5                                                                      |
| 7. Extras             | Steps 1–5; SSCD/beta/target/eval code added as described                    |


---

## Risk / notes

- **Path consistency:** DriveDreamer config assumes `data_root` contains `v1.0-mini/...`. If the converter writes under a different top-level folder (e.g. `nuscenes/v1.0-mini`), set `DD_DATA_ROOT` and train/val paths so they point at the actual `cam_all_train` and `cam_all_val` dirs.
- **ENV.py:** The DriveDreamer converter imports `ENV` from `dreamer-datasets`; if that module sets cache paths or CUDA visibility, ensure it is present and correct under `external/DriveDreamer/dreamer-datasets` (or adjust `sys.path` when running the converter).
- **Device:** Config uses `device: cuda`; for CPU-only, set `device: cpu` and ensure the adapter supports it.
