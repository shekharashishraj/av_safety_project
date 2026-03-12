#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


def add_paths(external_root: Path) -> None:
    paths = [
        external_root / "dreamer-datasets",
        external_root / "dreamer-models",
        external_root / "dreamer-train",
        external_root / "dreamer-train" / "projects" / "DriveDreamer2",
    ]
    for p in paths:
        if p.exists():
            sys.path.insert(0, str(p))


def stack_multiview(x: torch.Tensor, cam_num: int, frame_num: int) -> torch.Tensor:
    # x: (cam_num*frame_num, C, H, W)
    x = x.reshape(cam_num, frame_num, *x.shape[1:])
    x = x.permute(1, 2, 3, 0, 4)  # (T, C, H, cam, W)
    x = x.flatten(3, 4)  # (T, C, H, cam*W)
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-root", required=True)
    parser.add_argument("--data", required=True, help="Processed DriveDreamer2 dataset path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--frame-num", type=int, default=8)
    parser.add_argument("--cam-num", type=int, default=6)
    parser.add_argument("--hz-factor", type=int, default=3)
    parser.add_argument("--view", default="CAM_FRONT")
    parser.add_argument("--resolution", default="256x448")
    parser.add_argument("--embed-map", required=True)
    args = parser.parse_args()

    external_root = Path(args.external_root)
    add_paths(external_root)

    from dreamer_datasets import load_dataset  # type: ignore
    from drivedreamer2 import drivedreamer2_transforms  # type: ignore
    from drivedreamer2 import drivedreamer2_utils  # type: ignore

    logger = logging.getLogger("build_manifest_dd2")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())

    if "x" in args.resolution:
        h, w = args.resolution.split("x")
        resolution = (int(h), int(w))
    else:
        raise ValueError("--resolution must be like 256x448")

    dataset = load_dataset(args.data)
    transform = drivedreamer2_transforms.DriveDreamer2_Transform(
        resolution=resolution,
        gd_input_name="image_hdmap",
        bd_input_name="image_box",
        embed_map_path=args.embed_map,
        text_embed_dim=1024,
        is_train=False,
        box_normal=True,
    )
    dataset.set_transform(transform)

    sampler = drivedreamer2_utils.VideoSampler(
        dataset,
        batch_size=args.frame_num * args.cam_num,
        cam_num=args.cam_num,
        frame_num=args.frame_num,
        hz_factor=args.hz_factor,
        mv_video=args.cam_num > 1,
        view=args.view,
        shuffle=False,
        infinite=False,
        logger=logger,
    )
    collate = drivedreamer2_utils.VideoCollator(
        frame_num=args.frame_num,
        img_mask_type=None,
        img_mask_num=0,
    )
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=args.frame_num * args.cam_num,
        num_workers=0,
    )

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
            gd = batch["grounding_downsampler_input"].contiguous()
            bd = batch["box_downsampler_input"].contiguous()
            img = batch["input_image"].contiguous()
            prompt_embeds = batch["prompt_embeds"]

            gd = stack_multiview(gd, args.cam_num, args.frame_num)
            bd = stack_multiview(bd, args.cam_num, args.frame_num)
            img = stack_multiview(img, args.cam_num, args.frame_num)

            gd_path = cond_dir / f"gd_{count:04d}.pt"
            bd_path = cond_dir / f"box_{count:04d}.pt"
            tgt_path = tgt_dir / f"target_{count:04d}.pt"
            prompt_path = meta_dir / f"prompt_{count:04d}.pt"
            imgcond_path = meta_dir / f"imgcond_{count:04d}.pt"

            torch.save(gd, gd_path)
            torch.save(bd, bd_path)
            torch.save(img, tgt_path)
            torch.save(prompt_embeds[0:1], prompt_path)
            torch.save(img[:1], imgcond_path)

            meta = {
                "prompt_embeds": str(prompt_path.relative_to(out_dir)),
                "img_cond": str(imgcond_path.relative_to(out_dir)),
                "height": int(img.shape[-2]),
                "width": int(img.shape[-1]),
                "frame_num": args.frame_num,
                "cam_num": args.cam_num,
            }
            row = {
                "conditions": {
                    "grounding_downsampler_input": str(gd_path.relative_to(out_dir)),
                    "box_downsampler_input": str(bd_path.relative_to(out_dir)),
                },
                "target": str(tgt_path.relative_to(out_dir)),
                "meta": meta,
            }
            f.write(json.dumps(row) + "\n")
            count += 1

    print(f"Wrote {count} samples to {manifest_path}")


if __name__ == "__main__":
    main()
