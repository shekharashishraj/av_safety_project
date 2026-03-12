#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import yaml


def _checkpoint_key(path: Path) -> tuple[int, int]:
    match = re.search(r"checkpoint_epoch_(\d+)_step_(\d+)", path.name)
    if not match:
        return (-1, -1)
    return int(match.group(1)), int(match.group(2))


def _find_latest_checkpoint(models_dir: Path) -> Path:
    candidates = [p for p in models_dir.glob("checkpoint_epoch_*_step_*") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint directories found under {models_dir}")
    candidates.sort(key=_checkpoint_key)
    return candidates[-1]


def _resolve_model_dir(checkpoint_dir: Path) -> Path:
    ema = checkpoint_dir / "drivedreamer_ema"
    base = checkpoint_dir / "drivedreamer"
    if ema.exists():
        return ema
    if base.exists():
        return base
    raise FileNotFoundError(
        f"Neither drivedreamer_ema nor drivedreamer found in {checkpoint_dir}"
    )


def _write_config(config_path: Path, model_dir: Path, out_path: Path | None) -> Path:
    with config_path.open("r") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    cfg.setdefault("model", {})
    cfg["model"]["drivedreamer_model_path"] = str(model_dir.resolve())
    target = out_path or config_path
    with target.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve latest DriveDreamer stage-1 checkpoint model path.")
    parser.add_argument(
        "--models-dir",
        default="exp/drivedreamer-img_sd15_corners_hdmap_res448/models",
        help="Directory containing checkpoint_epoch_*_step_* folders",
    )
    parser.add_argument("--config", default=None, help="Optional config yaml to update")
    parser.add_argument(
        "--out-config",
        default=None,
        help="Optional output path for updated config (defaults to in-place update)",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    checkpoint_dir = _find_latest_checkpoint(models_dir)
    model_dir = _resolve_model_dir(checkpoint_dir)

    result = {
        "models_dir": str(models_dir.resolve()),
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "drivedreamer_model_path": str(model_dir.resolve()),
    }

    if args.config:
        out_path = _write_config(
            config_path=Path(args.config),
            model_dir=model_dir,
            out_path=Path(args.out_config) if args.out_config else None,
        )
        result["updated_config"] = str(out_path.resolve())

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
