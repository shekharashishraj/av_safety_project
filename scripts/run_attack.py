#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Dict

import numpy as np
from PIL import Image
import torch
import yaml

from physcond_wma.attack import AttackConfig, PhysCondWMA, WorldModelAdapter
from physcond_wma.conditions import ConditionBundle
from physcond_wma.datasets import ManifestDataset
from physcond_wma.semantics import build_semantic_encoder
from physcond_wma.adapters import (
    DriveDreamer2Adapter,
    DriveDreamer2AdapterConfig,
    DriveDreamerAdapter,
    DriveDreamerAdapterConfig,
    load_drivedreamer2_pipeline,
    load_drivedreamer_pipeline,
)


class DummyAdapter(WorldModelAdapter):
    """A minimal adapter for smoke testing the attack pipeline."""

    def denoise_step(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        cond_term = self._cond_term(x_t, cond)
        return x_t - 0.1 * cond_term

    def diffusion_loss(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        cond_term = self._cond_term(x_t, cond)
        return (x_t - cond_term).pow(2).mean()

    def predict_x0(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        return x_t

    def _cond_term(self, x_t: torch.Tensor, cond: ConditionBundle) -> torch.Tensor:
        acc = None
        for v in cond.values():
            # Reduce each condition tensor to a per-sample scalar and broadcast
            # back to latent shape so toy runs work regardless of channel counts.
            term = v.reshape(v.shape[0], -1).mean(dim=1, keepdim=True)
            while term.ndim < x_t.ndim:
                term = term.unsqueeze(-1)
            if x_t.ndim >= 2:
                term = term.expand(-1, x_t.shape[1], *([1] * (x_t.ndim - 2)))
            if acc is None:
                acc = term
            else:
                acc = acc + term
        return acc / max(1, len(cond.tensors))


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def _load_meta_tensor(path: str | Path, base_dir: Path) -> torch.Tensor:
    p = Path(path)
    if not p.is_absolute():
        p = base_dir / p
    if p.suffix == ".pt":
        return torch.load(p)
    if p.suffix in {".npy", ".npz"}:
        import numpy as np

        arr = np.load(p)
        if isinstance(arr, np.lib.npyio.NpzFile):
            keys = list(arr.keys())
            if len(keys) != 1:
                raise ValueError(f"Expected single array in {p}, found keys: {keys}")
            arr = arr[keys[0]]
        return torch.from_numpy(arr)
    raise ValueError(f"Unsupported meta tensor file: {p}")


def _hydrate_meta(meta: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    hydrated = {}
    for k, v in meta.items():
        if isinstance(v, str) and Path(v).suffix in {".pt", ".npy", ".npz"}:
            hydrated[k] = _load_meta_tensor(v, base_dir)
        else:
            hydrated[k] = v
    return hydrated


def _move_meta_to_device(meta: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved = {}
    for k, v in meta.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device)
        else:
            moved[k] = v
    return moved


def _prepare_target(target: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if target is None:
        return None
    if target.ndim == 3:
        target = target.unsqueeze(0)
    elif target.ndim == 4:
        # Heuristic: frame-first tensors are [T, C, H, W] and need a batch dim.
        if target.shape[0] != 1 and target.shape[1] in (1, 3, 4):
            target = target.unsqueeze(0)
    return target.to(device)


def _default_target(
    adapter: WorldModelAdapter,
    x_t: torch.Tensor,
    t: int | torch.Tensor,
    cond: ConditionBundle,
) -> torch.Tensor:
    with torch.no_grad():
        if hasattr(adapter, "predict_x0"):
            x0 = adapter.predict_x0(x_t, t, cond)
            return torch.zeros_like(x0)
    return torch.zeros_like(x_t)


def _rollout_clean(
    adapter: WorldModelAdapter,
    x_t: torch.Tensor,
    cond: ConditionBundle,
    timesteps: list[int | torch.Tensor],
) -> torch.Tensor:
    with torch.no_grad():
        for t in timesteps:
            x_t = adapter.denoise_step(x_t, t, cond)
    return x_t.detach()


def _decode_prediction(
    adapter: WorldModelAdapter,
    x_t: torch.Tensor,
    t_last: int | torch.Tensor,
    cond: ConditionBundle,
) -> torch.Tensor:
    with torch.no_grad():
        if hasattr(adapter, "predict_x0"):
            return adapter.predict_x0(x_t, t_last, cond)
    return x_t


def _tensor_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    if tensor.ndim == 5:
        tensor = tensor[0, 0]
    elif tensor.ndim == 4:
        tensor = tensor[0]
    elif tensor.ndim != 3:
        raise ValueError(f"Unsupported tensor shape for image export: {tuple(tensor.shape)}")

    tensor = tensor.detach().float().cpu()
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif tensor.shape[0] > 3:
        tensor = tensor[:3]
    elif tensor.shape[0] == 2:
        tensor = torch.cat([tensor, tensor[:1]], dim=0)

    if float(tensor.min()) < 0.0:
        tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _save_pair(clean_img: Image.Image, attack_img: Image.Image, out_path: Path) -> None:
    clean_rgb = clean_img.convert("RGB")
    attack_rgb = attack_img.convert("RGB")
    width = clean_rgb.width + attack_rgb.width
    height = max(clean_rgb.height, attack_rgb.height)
    canvas = Image.new("RGB", (width, height))
    canvas.paste(clean_rgb, (0, 0))
    canvas.paste(attack_rgb, (clean_rgb.width, 0))
    canvas.save(out_path)


def _infer_manifest_version(manifest_path: Path | None) -> str | None:
    if manifest_path is None:
        return None
    pattern = re.compile(r"(v0\.\d+\.\d+)")
    match = pattern.search(str(manifest_path))
    if match:
        return match.group(1)
    if not manifest_path.exists():
        return None
    try:
        with manifest_path.open("r") as f:
            for _ in range(5):
                line = f.readline()
                if not line:
                    break
                m = pattern.search(line)
                if m:
                    return m.group(1)
    except Exception:
        return None
    return None


def _build_run_summary(
    *,
    save_dir: Path | None,
    config_path: Path,
    adapter_type: str,
    mode: str,
    manifest_path: Path | None,
    checkpoint_path: str | None,
    sample_rows: list[Dict[str, Any]],
    failed_samples: list[Dict[str, Any]],
    run_error: str | None,
) -> Dict[str, Any]:
    output_counts = {
        "clean": 0,
        "attack": 0,
        "pair": 0,
        "stats_rows": len(sample_rows),
    }
    if save_dir is not None:
        output_counts["clean"] = len(list(save_dir.glob("sample_*_clean.png")))
        output_counts["attack"] = len(list(save_dir.glob("sample_*_attack.png")))
        output_counts["pair"] = len(list(save_dir.glob("sample_*_pair.png")))

    return {
        "config_path": str(config_path),
        "adapter": adapter_type,
        "mode": mode,
        "checkpoint_path_used": checkpoint_path,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "manifest_version": _infer_manifest_version(manifest_path),
        "evaluated_samples": len(sample_rows),
        "failed_samples": failed_samples,
        "run_error": run_error,
        "output_dir": str(save_dir) if save_dir is not None else None,
        "output_file_counts": output_counts,
    }


def _write_run_summary(save_dir: Path, summary: Dict[str, Any]) -> None:
    json_path = save_dir / "run_summary.json"
    md_path = save_dir / "run_summary.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    failed_samples = summary.get("failed_samples", [])
    failed_lines = (
        "\n".join(f"- sample={row.get('sample_id')}: {row.get('reason')}" for row in failed_samples)
        if failed_samples
        else "- none"
    )
    counts = summary.get("output_file_counts", {})
    md = f"""# PhysCond-WMA Run Summary

- Config: `{summary.get("config_path")}`
- Adapter: `{summary.get("adapter")}`
- Mode: `{summary.get("mode")}`
- Checkpoint path used: `{summary.get("checkpoint_path_used")}`
- Manifest path: `{summary.get("manifest_path")}`
- Manifest version: `{summary.get("manifest_version")}`
- Evaluated samples: `{summary.get("evaluated_samples")}`
- Run error: `{summary.get("run_error")}`
- Output directory: `{summary.get("output_dir")}`
- Output file counts:
  - clean: {counts.get("clean", 0)}
  - attack: {counts.get("attack", 0)}
  - pair: {counts.get("pair", 0)}
  - stats rows: {counts.get("stats_rows", 0)}
- Failed samples:
{failed_lines}
"""
    md_path.write_text(md)


def _run_modes_for_sample(
    *,
    idx: int,
    mode: str,
    seed: int | None,
    attacker: PhysCondWMA,
    adapter: WorldModelAdapter,
    cond: ConditionBundle,
    target: torch.Tensor | None,
    x_t_init: torch.Tensor,
    timesteps: list[int | torch.Tensor],
    stats_path: Path | None,
    save_dir: Path | None,
) -> Dict[str, Any]:
    t_last = timesteps[-1] if timesteps else 0
    clean_latent = None
    attack_latent = None
    attack_stats: Dict[str, float] | None = None
    adv_cond = None

    if mode in {"clean", "both"}:
        clean_latent = _rollout_clean(adapter, x_t_init.clone(), cond.clone(detach=True), timesteps)

    if mode in {"attack", "both"}:
        attack_target = target
        if attack_target is None:
            attack_target = _default_target(adapter, x_t_init, t_last, cond)
        adv_cond, attack_latent, attack_stats = attacker.run(
            adapter,
            x_t_init.clone(),
            cond.clone(detach=True),
            attack_target,
            timesteps,
        )

    if attack_stats is not None:
        print(f"sample={idx} mode={mode} stats={attack_stats}")
    else:
        print(f"sample={idx} mode={mode} completed")

    row = {
        "sample_id": idx,
        "seed": seed,
        "mode": mode,
        "switch_t": int(attack_stats["switch_t"]) if attack_stats is not None else None,
        "min_diff_loss": float(attack_stats["min_diff_loss"]) if attack_stats is not None else None,
    }

    if save_dir is None:
        return row

    clean_img = None
    if clean_latent is not None:
        clean_pred = _decode_prediction(adapter, clean_latent, t_last, cond)
        clean_img = _tensor_to_pil_image(clean_pred)
        clean_name = f"sample_{idx:04d}_clean.png"
        clean_img.save(save_dir / clean_name)
        row["clean_image"] = clean_name

    attack_img = None
    if attack_latent is not None:
        attack_pred = _decode_prediction(adapter, attack_latent, t_last, adv_cond or cond)
        attack_img = _tensor_to_pil_image(attack_pred)
        attack_name = f"sample_{idx:04d}_attack.png"
        attack_img.save(save_dir / attack_name)
        row["attack_image"] = attack_name

    if clean_img is not None and attack_img is not None:
        pair_name = f"sample_{idx:04d}_pair.png"
        _save_pair(clean_img, attack_img, save_dir / pair_name)
        row["pair_image"] = pair_name

    if stats_path is not None:
        with stats_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["clean", "attack", "both"], default=None)
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = load_config(config_path)
    device = torch.device(cfg.get("device", "cpu"))
    seed = cfg.get("seed")
    run_cfg = cfg.get("run", {})
    mode = args.mode or run_cfg.get("mode", "attack")
    continue_on_error = bool(run_cfg.get("continue_on_error", False))
    save_dir_value = args.save_dir or run_cfg.get("save_dir")
    save_dir = Path(save_dir_value) if save_dir_value else None
    stats_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        stats_path = save_dir / "stats.jsonl"
        stats_path.write_text("")

    model_cfg = cfg.get("model", {})
    attack_cfg = AttackConfig(**cfg.get("attack", {}))
    semantic_cfg = cfg.get("semantic", {})
    encoder = build_semantic_encoder(
        semantic_cfg,
        device=device,
        dtype=torch.float32,
        local_files_only=model_cfg.get("local_files_only", True),
    )
    attacker = PhysCondWMA(attack_cfg, encoder)

    data_cfg = cfg.get("data", {})
    data_type = data_cfg.get("type", "toy")
    manifest_path: Path | None = None

    if data_type == "toy":
        shape = data_cfg.get("shape", [1, 3, 64, 64])
        x_T = torch.randn(*shape, device=device)
        cond = ConditionBundle({
            "hdmap": torch.randn(shape[0], 4, device=device),
            "boxes3d": torch.randn(shape[0], 4, device=device),
        })
        target = torch.randn_like(x_T)
        samples = [(cond, target)]
        manifest_dir = Path(".")
    elif data_type == "manifest":
        manifest_path = Path(data_cfg["manifest"])
        dataset = ManifestDataset(manifest_path, max_samples=data_cfg.get("max_samples"))
        samples = [dataset[i] for i in range(len(dataset))]
        manifest_dir = manifest_path.parent
    else:
        raise ValueError(f"Unknown data type: {data_type}")

    adapter_type = cfg.get("adapter", "dummy")
    checkpoint_path: str | None = None
    sample_rows: list[Dict[str, Any]] = []
    failed_samples: list[Dict[str, Any]] = []
    run_error: str | None = None

    def _run_and_record(*, idx: int, cond: ConditionBundle, target: torch.Tensor | None, x_t_init: torch.Tensor, adapter: WorldModelAdapter, timesteps: list[int | torch.Tensor]) -> None:
        sample_seed = None if seed is None else int(seed) + idx
        try:
            row = _run_modes_for_sample(
                idx=idx,
                mode=mode,
                seed=sample_seed,
                attacker=attacker,
                adapter=adapter,
                cond=cond,
                target=target,
                x_t_init=x_t_init,
                timesteps=timesteps,
                stats_path=stats_path,
                save_dir=save_dir,
            )
            sample_rows.append(row)
        except Exception as exc:
            failed_row = {"sample_id": idx, "reason": str(exc)}
            failed_samples.append(failed_row)
            print(f"sample={idx} mode={mode} failed: {exc}")
            if not continue_on_error:
                raise

    try:
        if adapter_type == "dummy":
            if data_type != "toy":
                raise ValueError("Dummy adapter only supports toy data.")
            adapter: WorldModelAdapter = DummyAdapter()
            timesteps = list(range(cfg.get("num_steps", 10), 0, -1))
            for idx, (cond, target) in enumerate(samples):
                cond = cond.to(device)
                target = _prepare_target(target, device)
                sample_x_t = torch.randn(*x_T.shape, device=device)
                _run_and_record(
                    idx=idx,
                    cond=cond,
                    target=target,
                    x_t_init=sample_x_t,
                    adapter=adapter,
                    timesteps=timesteps,
                )
        elif adapter_type == "drivedreamer2":
            checkpoint_path = str(model_cfg["weight_path"])
            dtype_name = model_cfg.get("dtype", "fp16")
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
            pipe = load_drivedreamer2_pipeline(
                model_cfg["external_root"],
                model_cfg["pretrained"],
                model_cfg["weight_path"],
                device=device,
                dtype=dtype,
                local_files_only=model_cfg.get("local_files_only", True),
            )

            for idx, (cond, target) in enumerate(samples):
                cond.meta = _hydrate_meta(cond.meta, manifest_dir)
                cond.meta = _move_meta_to_device(cond.meta, device)
                prompt_embeds = cond.meta.pop("prompt_embeds")
                dd2_cfg = DriveDreamer2AdapterConfig(
                    num_frames=int(cond.meta.get("frame_num", model_cfg.get("num_frames", 8))),
                    min_guidance_scale=model_cfg.get("min_guidance_scale", 1.0),
                    max_guidance_scale=model_cfg.get("max_guidance_scale", 3.0),
                    fps=int(model_cfg.get("fps", 7)),
                    motion_bucket_id=int(model_cfg.get("motion_bucket_id", 127)),
                    noise_aug_strength=float(model_cfg.get("noise_aug_strength", 0.02)),
                    scheduled_sampling_beta=float(model_cfg.get("scheduled_sampling_beta", 1.0)),
                    decode_chunk_size=model_cfg.get("decode_chunk_size"),
                )
                adapter = DriveDreamer2Adapter(pipe, prompt_embeds, dd2_cfg)
                timesteps = adapter.set_timesteps(int(model_cfg.get("num_inference_steps", 25)))

                height = int(cond.meta.get("height", target.shape[-2] if target is not None else 576))
                width = int(cond.meta.get("width", target.shape[-1] if target is not None else 1024))
                generator = None
                sample_seed = None if seed is None else int(seed) + idx
                if seed is not None:
                    generator = torch.Generator(device=device).manual_seed(sample_seed)
                x_t_init = adapter.prepare_latents(height, width, generator=generator)

                cond = cond.to(device)
                target = _prepare_target(target, device)
                _run_and_record(
                    idx=idx,
                    cond=cond,
                    target=target,
                    x_t_init=x_t_init,
                    adapter=adapter,
                    timesteps=timesteps,
                )
        elif adapter_type == "drivedreamer":
            checkpoint_path = str(model_cfg["drivedreamer_model_path"])
            dtype_name = model_cfg.get("dtype", "fp16")
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
            pipe = load_drivedreamer_pipeline(
                model_cfg["external_root"],
                model_cfg["pretrained"],
                model_cfg["drivedreamer_model_path"],
                model_cfg.get("unet3d_model_path"),
                device=device,
                dtype=dtype,
                local_files_only=model_cfg.get("local_files_only", True),
            )

            for idx, (cond, target) in enumerate(samples):
                cond.meta = _hydrate_meta(cond.meta, manifest_dir)
                cond.meta = _move_meta_to_device(cond.meta, device)
                prompt_embeds = cond.meta.pop("prompt_embeds")
                dd_cfg = DriveDreamerAdapterConfig(
                    guidance_scale=model_cfg.get("guidance_scale", 7.5),
                    num_frames=int(cond.meta.get("frame_num", model_cfg.get("num_frames", 1))),
                )
                adapter = DriveDreamerAdapter(pipe, prompt_embeds, dd_cfg)
                timesteps = adapter.set_timesteps(int(model_cfg.get("num_inference_steps", 50)))

                height = int(cond.meta.get("height", target.shape[-2] if target is not None else 512))
                width = int(cond.meta.get("width", target.shape[-1] if target is not None else 512))
                generator = None
                sample_seed = None if seed is None else int(seed) + idx
                if seed is not None:
                    generator = torch.Generator(device=device).manual_seed(sample_seed)
                x_t_init = adapter.prepare_latents(height, width, generator=generator)

                cond = cond.to(device)
                target = _prepare_target(target, device)
                _run_and_record(
                    idx=idx,
                    cond=cond,
                    target=target,
                    x_t_init=x_t_init,
                    adapter=adapter,
                    timesteps=timesteps,
                )
        else:
            raise ValueError(f"Unknown adapter type: {adapter_type}")
    except Exception as exc:
        run_error = str(exc)
        raise
    finally:
        if save_dir is not None:
            summary = _build_run_summary(
                save_dir=save_dir,
                config_path=config_path,
                adapter_type=adapter_type,
                mode=mode,
                manifest_path=manifest_path,
                checkpoint_path=checkpoint_path,
                sample_rows=sample_rows,
                failed_samples=failed_samples,
                run_error=run_error,
            )
            _write_run_summary(save_dir, summary)


if __name__ == "__main__":
    main()
