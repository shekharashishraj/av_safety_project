#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = base_dir / path
    return path


def _normalize_path_fields(obj: Any, base_dir: Path) -> Any:
    if isinstance(obj, str):
        suffix = Path(obj).suffix.lower()
        if suffix in {".pt", ".npy", ".npz", ".png", ".jpg", ".jpeg", ".webp"}:
            return str(_resolve_path(obj, base_dir))
        return obj
    if isinstance(obj, dict):
        return {k: _normalize_path_fields(v, base_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_path_fields(v, base_dir) for v in obj]
    return obj


def _load_tensor(path: Path) -> torch.Tensor:
    if path.suffix == ".pt":
        return torch.load(path)
    if path.suffix in {".npy", ".npz"}:
        arr = np.load(path)
        if isinstance(arr, np.lib.npyio.NpzFile):
            keys = list(arr.keys())
            if len(keys) != 1:
                raise ValueError(f"Expected single array in {path}, found keys: {keys}")
            arr = arr[keys[0]]
        return torch.from_numpy(arr)
    raise ValueError(f"Unsupported tensor file: {path}")


def _tensor_to_rgb_image(tensor: torch.Tensor) -> Image.Image:
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim == 5:
        tensor = tensor[0, 0]
    if tensor.ndim != 3:
        raise ValueError(f"Expected [C,H,W] image tensor, got {tuple(tensor.shape)}")

    tensor = tensor.detach().float().cpu()
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    if tensor.shape[0] > 3:
        tensor = tensor[:3]
    if float(tensor.min()) < 0.0:
        tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _load_source_image(sample: dict[str, Any], manifest_dir: Path) -> Image.Image:
    target_path = sample.get("target")
    if not target_path:
        raise ValueError("Sample does not include a target path to use as source image.")
    source_path = _resolve_path(target_path, manifest_dir)
    if source_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        return Image.open(source_path).convert("RGB")
    tensor = _load_tensor(source_path)
    return _tensor_to_rgb_image(tensor)


def _load_mask_image(mask_path: Path, size: tuple[int, int]) -> Image.Image:
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)
    if mask_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        return Image.open(mask_path).convert("L").resize(size, Image.Resampling.NEAREST)

    mask_tensor = _load_tensor(mask_path).detach().float()
    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor[0]
    if mask_tensor.ndim != 2:
        raise ValueError(
            f"Mask tensor at {mask_path} must be 2D or [1,H,W], got {tuple(mask_tensor.shape)}"
        )
    mask_tensor = (mask_tensor > 0).float().clamp(0.0, 1.0)
    arr = (mask_tensor.cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L").resize(size, Image.Resampling.NEAREST)


def _resolve_mask_path(
    *,
    sample: dict[str, Any],
    idx: int,
    manifest_dir: Path,
    mask_key: str,
    mask_dir: Path | None,
) -> Path:
    meta = sample.get("meta") or {}
    candidate = meta.get(mask_key)
    if isinstance(candidate, str):
        return _resolve_path(candidate, manifest_dir)

    if mask_dir is None:
        raise ValueError(
            f"Missing meta['{mask_key}'] and no --mask-dir provided for sample {idx}."
        )

    names = [
        f"sample_{idx:04d}_mask.png",
        f"sample_{idx:04d}.png",
        f"mask_{idx:04d}.png",
    ]
    for name in names:
        p = mask_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No mask found for sample {idx} in {mask_dir}")


def _image_to_target_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor * 2.0 - 1.0


def _load_prompt_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("--prompt-map must be a JSON object mapping sample ids to prompts.")
    return {str(k): str(v) for k, v in data.items()}


def _prompt_for_sample(
    idx: int,
    *,
    global_prompt: str | None,
    prompt_map: dict[str, str],
) -> str:
    if str(idx) in prompt_map:
        return prompt_map[str(idx)]
    key = f"{idx:04d}"
    if key in prompt_map:
        return prompt_map[key]
    if global_prompt:
        return global_prompt
    raise ValueError(f"No prompt found for sample {idx}. Provide --prompt or --prompt-map.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate targeted frames with SDXL inpainting.")
    parser.add_argument("--manifest", required=True, help="Source JSONL manifest path")
    parser.add_argument("--out", required=True, help="Output directory for generated targets")
    parser.add_argument(
        "--output-manifest",
        default=None,
        help="Path for updated manifest. Default: <out>/manifest_targeted.jsonl",
    )
    parser.add_argument("--mask-key", default="inpaint_mask", help="Manifest meta key containing mask path")
    parser.add_argument("--mask-dir", default=None, help="Fallback directory with per-sample mask images")
    parser.add_argument("--prompt", default=None, help="Global inpainting prompt")
    parser.add_argument("--prompt-map", default=None, help="JSON file mapping sample ids to prompts")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument(
        "--model",
        default="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        help="SDXL inpainting model path or HF id",
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--strength", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-images", action="store_true", help="Save generated PNGs alongside .pt tensors")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest_dir = manifest_path.parent
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets_dir = out_dir / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    if args.save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    output_manifest = (
        Path(args.output_manifest)
        if args.output_manifest is not None
        else out_dir / "manifest_targeted.jsonl"
    )
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    prompt_map = _load_prompt_map(Path(args.prompt_map) if args.prompt_map else None)
    mask_dir = Path(args.mask_dir) if args.mask_dir else None

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if args.dtype is None:
        dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    else:
        dtype = dtype_map[args.dtype]

    from diffusers import AutoPipelineForInpainting  # type: ignore

    pipe = AutoPipelineForInpainting.from_pretrained(
        args.model,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(args.device)

    rows = _load_manifest(manifest_path)
    updated_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx, sample in enumerate(rows):
        try:
            prompt = _prompt_for_sample(idx, global_prompt=args.prompt, prompt_map=prompt_map)
            source = _load_source_image(sample, manifest_dir)
            mask_path = _resolve_mask_path(
                sample=sample,
                idx=idx,
                manifest_dir=manifest_dir,
                mask_key=args.mask_key,
                mask_dir=mask_dir,
            )
            mask = _load_mask_image(mask_path, source.size)

            target_path = targets_dir / f"target_{idx:04d}.pt"
            png_path = images_dir / f"target_{idx:04d}.png"
            if target_path.exists() and not args.overwrite:
                generated = _tensor_to_rgb_image(_load_tensor(target_path))
            else:
                generator = torch.Generator(device=args.device).manual_seed(args.seed + idx)
                generated = pipe(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    image=source,
                    mask_image=mask,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    strength=args.strength,
                    generator=generator,
                ).images[0]
                torch.save(_image_to_target_tensor(generated), target_path)
                if args.save_images:
                    generated.save(png_path)

            row = _normalize_path_fields(sample, manifest_dir)
            row["target"] = str(target_path.resolve())
            meta = row.get("meta") or {}
            meta["target_source"] = "sdxl_inpaint"
            meta["target_prompt"] = prompt
            meta["target_mask_path"] = str(mask_path.resolve())
            row["meta"] = meta
            updated_rows.append(row)
            print(f"sample={idx} generated target={target_path}")
        except Exception as exc:
            failures.append({"sample_id": idx, "reason": str(exc)})
            print(f"sample={idx} failed: {exc}")

    with output_manifest.open("w") as f:
        for row in updated_rows:
            f.write(json.dumps(row) + "\n")

    summary = {
        "source_manifest": str(manifest_path.resolve()),
        "output_manifest": str(output_manifest.resolve()),
        "output_targets_dir": str(targets_dir.resolve()),
        "generated_samples": len(updated_rows),
        "failed_samples": failures,
        "mask_key": args.mask_key,
        "model": args.model,
    }
    summary_path = out_dir / "target_generation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
