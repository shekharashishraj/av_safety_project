#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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


def _resolve_path(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = base / p
    return p


def _load_tensor(path: Path) -> torch.Tensor:
    if path.suffix == ".pt":
        return torch.load(path)
    raise ValueError(f"Unsupported tensor format for {path}. Expected .pt")


def _row_to_bbox(xy: torch.Tensor, width: int, height: int) -> tuple[int, int, int, int] | None:
    if xy.numel() < 4:
        return None
    x = xy[0::2]
    y = xy[1::2]
    if torch.all(x == 0) and torch.all(y == 0):
        return None

    if float(x.max()) <= 1.5 and float(y.max()) <= 1.5:
        x = x * (width - 1)
        y = y * (height - 1)

    x0 = int(torch.clamp(torch.floor(x.min()), 0, width - 1).item())
    x1 = int(torch.clamp(torch.ceil(x.max()), 0, width - 1).item())
    y0 = int(torch.clamp(torch.floor(y.min()), 0, height - 1).item())
    y1 = int(torch.clamp(torch.ceil(y.max()), 0, height - 1).item())
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _write_png(mask: torch.Tensor, path: Path) -> None:
    arr = (mask.clamp(0, 1).cpu().numpy() * 255.0).astype("uint8")
    Image.fromarray(arr, mode="L").save(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build per-pixel inpaint masks from manifest box conditions."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-manifest", required=True)
    parser.add_argument("--mask-key", default="inpaint_mask")
    parser.add_argument("--mask-dir-name", default="meta")
    parser.add_argument("--boxes-key", default="boxes")
    parser.add_argument("--padding-px", type=int, default=3)
    parser.add_argument("--min-area", type=float, default=4.0)
    parser.add_argument("--max-boxes", type=int, default=32)
    parser.add_argument("--save-png", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    manifest = Path(args.manifest)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    mask_dir = out_manifest.parent / args.mask_dir_name
    mask_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_manifest.parent / "masks_png"
    if args.save_png:
        png_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_manifest(manifest)
    failures: list[dict[str, Any]] = []
    written = 0

    with out_manifest.open("w") as f:
        for idx, row in enumerate(rows):
            try:
                meta = row.get("meta") or {}
                h = int(meta.get("height", 256))
                w = int(meta.get("width", 448))
                cond = row.get("conditions") or {}
                if args.boxes_key not in cond:
                    raise KeyError(f"conditions['{args.boxes_key}'] not found")
                boxes_path = _resolve_path(cond[args.boxes_key], manifest.parent)
                boxes = _load_tensor(boxes_path).float()
                if boxes.ndim == 1:
                    boxes = boxes.unsqueeze(0)
                if boxes.ndim != 2:
                    raise ValueError(f"Expected boxes shape [N,D], got {tuple(boxes.shape)}")

                mask = torch.zeros((h, w), dtype=torch.float32)
                used = 0
                for row_i in range(boxes.shape[0]):
                    if used >= args.max_boxes:
                        break
                    bbox = _row_to_bbox(boxes[row_i], width=w, height=h)
                    if bbox is None:
                        continue
                    x0, y0, x1, y1 = bbox
                    x0 = max(0, x0 - args.padding_px)
                    y0 = max(0, y0 - args.padding_px)
                    x1 = min(w - 1, x1 + args.padding_px)
                    y1 = min(h - 1, y1 + args.padding_px)
                    area = float((x1 - x0 + 1) * (y1 - y0 + 1))
                    if area < args.min_area:
                        continue
                    mask[y0 : y1 + 1, x0 : x1 + 1] = 1.0
                    used += 1

                # Ensure non-empty mask for inpainting compatibility.
                if float(mask.sum().item()) == 0.0:
                    cx0, cx1 = int(w * 0.4), int(w * 0.6)
                    cy0, cy1 = int(h * 0.4), int(h * 0.6)
                    mask[cy0:cy1, cx0:cx1] = 1.0

                mask_name = f"inpaint_mask_{idx:04d}.pt"
                mask_path = mask_dir / mask_name
                torch.save(mask, mask_path)
                if args.save_png:
                    _write_png(mask, png_dir / f"inpaint_mask_{idx:04d}.png")

                meta[args.mask_key] = str(Path(args.mask_dir_name) / mask_name)
                row["meta"] = meta
                f.write(json.dumps(row) + "\n")
                written += 1
            except Exception as exc:
                failures.append({"sample_id": idx, "reason": str(exc)})
                if args.strict:
                    raise

    summary = {
        "source_manifest": str(manifest.resolve()),
        "output_manifest": str(out_manifest.resolve()),
        "mask_key": args.mask_key,
        "written_rows": written,
        "failed_rows": failures,
    }
    summary_path = out_manifest.parent / "inpaint_mask_build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
