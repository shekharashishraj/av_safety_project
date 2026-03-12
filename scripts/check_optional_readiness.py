#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _resolve(path_str: str | None, base: Path) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = base / p
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry readiness check for optional steps 5/6/7.")
    parser.add_argument("--config", default="configs/physcond_wma_dd_mini.yaml")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--run-dir", default="exp/physcond_wma_dd_mini")
    args = parser.parse_args()

    root = Path.cwd()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    _load_env_file(Path(args.env_file))

    out: dict[str, Any] = {"step5_sscd": {}, "step6_masks": {}, "step7_metrics": {}}

    # Step 5
    sem = cfg.get("semantic") or {}
    sem_path = _resolve(sem.get("sscd_model_path"), root)
    s5 = out["step5_sscd"]
    s5["semantic_type"] = sem.get("type", "pixel")
    s5["sscd_model_path"] = str(sem_path) if sem_path else None
    s5["sscd_path_exists"] = bool(sem_path and sem_path.exists())
    if sem_path and sem_path.exists():
        s5["model_files"] = {
            "config_json": (sem_path / "config.json").exists(),
            "preprocessor_config_json": (sem_path / "preprocessor_config.json").exists(),
            "model_safetensors": (sem_path / "model.safetensors").exists(),
            "pytorch_model_bin": (sem_path / "pytorch_model.bin").exists(),
        }

    # Step 6
    data = cfg.get("data") or {}
    manifest = _resolve(data.get("manifest"), root)
    s6 = out["step6_masks"]
    s6["manifest"] = str(manifest) if manifest else None
    s6["manifest_exists"] = bool(manifest and manifest.exists())
    rows = []
    if manifest and manifest.exists():
        with manifest.open("r") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    s6["rows"] = len(rows)
    inpaint = 0
    pixel_ok = 0
    for i, row in enumerate(rows[:20]):
        meta = row.get("meta") or {}
        if "inpaint_mask" not in meta:
            continue
        inpaint += 1
        p = _resolve(meta["inpaint_mask"], manifest.parent if manifest else root)
        if not p or not p.exists():
            continue
        try:
            t = torch.load(p)
            if t.ndim == 2 or (t.ndim == 3 and 1 in t.shape):
                pixel_ok += 1
        except Exception:
            pass
    s6["rows_with_inpaint_mask_first20"] = inpaint
    s6["rows_with_pixel_mask_shape_first20"] = pixel_ok

    # Step 7
    s7 = out["step7_metrics"]
    for pkg in ["openai", "scipy", "torchvision", "diffusers", "transformers", "pytorchvideo"]:
        s7[f"pkg_{pkg}"] = bool(importlib.util.find_spec(pkg))
    s7["OPENAI_API_KEY_set"] = bool(os.getenv("OPENAI_API_KEY"))
    run_dir = Path(args.run_dir)
    s7["run_dir"] = str(run_dir)
    s7["run_dir_exists"] = run_dir.exists()
    if run_dir.exists():
        clean = len(list(run_dir.glob("sample_*_clean.png")))
        attack = len(list(run_dir.glob("sample_*_attack.png")))
        s7["clean_images"] = clean
        s7["attack_images"] = attack
        s7["pairs"] = min(clean, attack)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
