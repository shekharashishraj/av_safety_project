#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


def add_paths(external_root: Path) -> None:
    paths = [
        external_root / "dreamer-datasets",
        external_root / "dreamer-models",
        external_root / "dreamer-train",
        external_root / "dreamer-train" / "projects" / "DriveDreamer",
    ]
    for p in paths:
        if p.exists():
            sys.path.insert(0, str(p))


def ensure_cache_env(external_root: Path) -> None:
    project_root = external_root.resolve().parent.parent
    cache_root = project_root / "cache"
    defaults = {
        "HUGGINGFACE_HUB_CACHE": cache_root / "huggingface",
        "TRANSFORMERS_CACHE": cache_root / "huggingface",
        "TORCH_HOME": cache_root / "torch",
        "XDG_CACHE_HOME": cache_root / "xdg",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-root", required=True)
    parser.add_argument("--data", required=True, help="Processed DriveDreamer dataset path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--img-width", type=int, default=448)
    parser.add_argument("--pos-name", default="corner")
    parser.add_argument("--max-objs", type=int, default=100)
    parser.add_argument("--prompt", default="a realistic driving scene.")
    args = parser.parse_args()

    external_root = Path(args.external_root)
    ensure_cache_env(external_root)
    add_paths(external_root)

    from dreamer_datasets import load_dataset, DefaultSampler, DefaultCollator  # type: ignore
    from drivedreamer import transforms as dd_transforms  # type: ignore

    dataset = load_dataset(args.data)
    transform = dd_transforms.DriveDreamerTransform(
        dst_size=args.img_width,
        mode="long",
        pos_name=args.pos_name,
        max_objs=args.max_objs,
        random_choice=False,
        default_prompt=args.prompt,
        prompt_name="sd",
        dd_name="image_hdmap",
        is_train=True,
    )
    dataset.set_transform(transform)

    sampler = DefaultSampler(dataset, batch_size=1, shuffle=False, infinite=False)
    dataloader = DataLoader(dataset, sampler=sampler, collate_fn=DefaultCollator(), batch_size=1, num_workers=0)

    out_dir = Path(args.out)
    cond_dir = out_dir / "conditions"
    tgt_dir = out_dir / "targets"
    meta_dir = out_dir / "meta"
    cond_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    count = 0
    with manifest_path.open("w") as f:
        for batch in dataloader:
            if count >= args.max_samples:
                break
            gd = batch.get("grounding_downsampler_input")
            pos_input = batch.get("position_net_input")
            prompt_embeds = batch.get("prompt_embeds")
            target = batch.get("image")

            if gd is None or pos_input is None or prompt_embeds is None or target is None:
                continue

            gd_path = cond_dir / f"gd_{count:04d}.pt"
            boxes_path = cond_dir / f"boxes_{count:04d}.pt"
            tgt_path = tgt_dir / f"target_{count:04d}.pt"
            prompt_path = meta_dir / f"prompt_{count:04d}.pt"

            torch.save(gd[0], gd_path)
            torch.save(pos_input["boxes"][0], boxes_path)
            torch.save(target[0], tgt_path)
            torch.save(prompt_embeds[0:1], prompt_path)

            meta = {
                "prompt_embeds": str(prompt_path.relative_to(out_dir)),
                "height": int(target.shape[-2]),
                "width": int(target.shape[-1]),
            }
            # store remaining position net inputs
            for key, value in pos_input.items():
                if key == "boxes":
                    continue
                meta_path = meta_dir / f"{key}_{count:04d}.pt"
                torch.save(value[0], meta_path)
                meta[key] = str(meta_path.relative_to(out_dir))

            row = {
                "conditions": {
                    "grounding_downsampler_input": str(gd_path.relative_to(out_dir)),
                    "boxes": str(boxes_path.relative_to(out_dir)),
                },
                "target": str(tgt_path.relative_to(out_dir)),
                "meta": meta,
            }
            f.write(json.dumps(row) + "\n")
            count += 1

    print(f"Wrote {count} samples to {manifest_path}")


if __name__ == "__main__":
    main()
