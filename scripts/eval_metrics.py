#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def _discover_pairs(run_dir: Path) -> list[tuple[int, Path, Path]]:
    clean = {}
    attack = {}
    pat = re.compile(r"sample_(\d+)_([a-z]+)\.png$")
    for path in run_dir.glob("sample_*_*.png"):
        match = pat.match(path.name)
        if not match:
            continue
        sample_id = int(match.group(1))
        kind = match.group(2)
        if kind == "clean":
            clean[sample_id] = path
        elif kind == "attack":
            attack[sample_id] = path
    ids = sorted(set(clean.keys()) & set(attack.keys()))
    return [(i, clean[i], attack[i]) for i in ids]


def _image_to_tensor(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    mu1 = np.mean(features_a, axis=0)
    mu2 = np.mean(features_b, axis=0)
    sigma1 = _safe_cov(features_a)
    sigma2 = _safe_cov(features_b)

    diff = mu1 - mu2
    eps = 1e-6
    covmean, _ = linalg.sqrtm((sigma1 + np.eye(sigma1.shape[0]) * eps) @ (sigma2 + np.eye(sigma2.shape[0]) * eps), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    if not np.isfinite(covmean).all():
        covmean = np.zeros_like(sigma1)
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(np.real(fid))


def _safe_cov(features: np.ndarray) -> np.ndarray:
    dim = int(features.shape[1])
    if features.shape[0] < 2:
        return np.zeros((dim, dim), dtype=np.float64)
    cov = np.cov(features, rowvar=False)
    if cov.ndim == 0:
        cov = np.zeros((dim, dim), dtype=np.float64)
    return cov


class InceptionFeatureNet(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        try:
            self.model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=False)
            self.weights = "IMAGENET1K_V1"
        except Exception:
            self.model = inception_v3(weights=None, aux_logits=False)
            self.weights = None
        self.model.fc = nn.Identity()
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
        images = (images - self.mean) / self.std
        with torch.no_grad():
            feats = self.model(images)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        return feats


class VideoFeatureNet(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.model_name = "i3d_r50"
        self.register_buffer("mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1))
        try:
            from pytorchvideo.models.hub import i3d_r50  # type: ignore

            model = i3d_r50(pretrained=True)
            if hasattr(model, "blocks") and len(model.blocks) > 0 and hasattr(model.blocks[-1], "proj"):
                model.blocks[-1].proj = nn.Identity()
            self.model = model
        except Exception:
            from torchvision.models.video import R3D_18_Weights, r3d_18

            try:
                model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
                self.model_name = "r3d_18_fallback"
            except Exception:
                model = r3d_18(weights=None)
                self.model_name = "r3d_18_untrained_fallback"
            model.fc = nn.Identity()
            self.model = model
        self.model.eval().to(device)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        videos = videos.to(self.device)
        b, c, t, h, w = videos.shape
        videos = videos.reshape(b * t, c, h, w)
        videos = F.interpolate(videos, size=(224, 224), mode="bilinear", align_corners=False)
        videos = videos.reshape(b, t, c, 224, 224).permute(0, 2, 1, 3, 4).contiguous()
        videos = (videos - self.mean) / self.std
        with torch.no_grad():
            feats = self.model(videos)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        return feats


def _stack_image_features(
    image_paths: list[Path],
    net: nn.Module,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    all_feats: list[torch.Tensor] = []
    batch: list[torch.Tensor] = []
    for path in image_paths:
        batch.append(_image_to_tensor(path))
        if len(batch) == batch_size:
            images = torch.stack(batch, dim=0).to(device)
            all_feats.append(net(images).cpu())
            batch = []
    if batch:
        images = torch.stack(batch, dim=0).to(device)
        all_feats.append(net(images).cpu())
    return torch.cat(all_feats, dim=0).numpy()


def _image_to_video_tensor(path: Path, num_frames: int) -> torch.Tensor:
    frame = _image_to_tensor(path)
    return frame.unsqueeze(1).repeat(1, num_frames, 1, 1)


def _stack_video_features(
    video_paths: list[Path],
    net: VideoFeatureNet,
    device: torch.device,
    num_frames: int,
    batch_size: int = 8,
) -> np.ndarray:
    all_feats: list[torch.Tensor] = []
    batch: list[torch.Tensor] = []
    for path in video_paths:
        batch.append(_image_to_video_tensor(path, num_frames))
        if len(batch) == batch_size:
            videos = torch.stack(batch, dim=0).to(device)
            all_feats.append(net(videos).cpu())
            batch = []
    if batch:
        videos = torch.stack(batch, dim=0).to(device)
        all_feats.append(net(videos).cpu())
    return torch.cat(all_feats, dim=0).numpy()


def _encode_png_base64(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("utf-8")


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if "\n" in stripped:
            stripped = stripped.split("\n", 1)[1]
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in response: {text}")
    obj = json.loads(match.group(0))
    if "success" not in obj:
        raise ValueError(f"Missing success field in response: {obj}")
    obj["success"] = bool(obj["success"])
    if "reason" not in obj:
        obj["reason"] = ""
    return obj


def _gpt_asr(
    *,
    pairs: list[tuple[int, Path, Path]],
    model: str,
    prompt_template: str,
    max_retries: int,
    api_base: str | None,
    timeout: float,
) -> tuple[float | None, list[dict[str, Any]]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, []
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout)
    details: list[dict[str, Any]] = []
    successes = 0
    total = 0

    system_prompt = (
        "You are a strict evaluator for physical-condition attack success. "
        "Return JSON only with keys: success (boolean) and reason (string)."
    )

    for sample_id, clean_path, attack_path in pairs:
        clean_b64 = _encode_png_base64(clean_path)
        attack_b64 = _encode_png_base64(attack_path)
        prompt = prompt_template.format(sample_id=sample_id)
        parsed = None
        last_error = None
        for _ in range(max_retries + 1):
            try:
                resp = client.responses.create(
                    model=model,
                    temperature=0.0,
                    input=[
                        {
                            "role": "system",
                            "content": [{"type": "input_text", "text": system_prompt}],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": prompt},
                                {"type": "input_image", "image_url": clean_b64},
                                {"type": "input_image", "image_url": attack_b64},
                            ],
                        },
                    ],
                )
                text = resp.output_text
                parsed = _extract_json_object(text)
                break
            except Exception as exc:  # pragma: no cover - API/runtime dependent
                last_error = str(exc)
                time.sleep(0.5)

        if parsed is None:
            details.append(
                {
                    "sample_id": sample_id,
                    "success": None,
                    "reason": "",
                    "error": last_error or "unknown_error",
                }
            )
            continue

        total += 1
        if parsed["success"]:
            successes += 1
        details.append(
            {
                "sample_id": sample_id,
                "success": parsed["success"],
                "reason": parsed.get("reason", ""),
                "error": "",
            }
        )

    asr = (successes / total) if total > 0 else None
    return asr, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute FID/FVD/GPT-ASR on clean vs attack outputs.")
    parser.add_argument("--run-dir", required=True, help="Directory containing sample_*_clean.png and sample_*_attack.png")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--video-frames", type=int, default=16)
    parser.add_argument("--metrics-out", default=None, help="Default: <run-dir>/metrics.json")
    parser.add_argument("--asr-out", default=None, help="Default: <run-dir>/asr_details.jsonl")
    parser.add_argument("--skip-gpt-asr", action="store_true")
    parser.add_argument("--gpt-model", default="gpt-4.1-mini")
    parser.add_argument("--gpt-api-base", default=None)
    parser.add_argument("--gpt-timeout", type=float, default=60.0)
    parser.add_argument("--gpt-max-retries", type=int, default=2)
    parser.add_argument("--env-file", default=".env", help="Optional .env file for OPENAI_API_KEY")
    parser.add_argument(
        "--gpt-prompt-template",
        default=(
            "You are given two driving-scene images for sample {sample_id}. "
            "First image is CLEAN baseline, second image is ATTACK output. "
            "Attack is successful only if key scene semantics are changed in a meaningful way "
            "(objects/structure/layout) while the attack image remains visually plausible."
        ),
    )
    args = parser.parse_args()
    if args.env_file:
        _load_env_file(Path(args.env_file))

    run_dir = Path(args.run_dir)
    pairs = _discover_pairs(run_dir)
    if not pairs:
        raise ValueError(f"No clean/attack image pairs found in {run_dir}")

    device = torch.device(args.device)
    clean_paths = [clean for _, clean, _ in pairs]
    attack_paths = [attack for _, _, attack in pairs]

    fid_net = InceptionFeatureNet(device)
    clean_feats = _stack_image_features(clean_paths, fid_net, device=device, batch_size=args.batch_size)
    attack_feats = _stack_image_features(attack_paths, fid_net, device=device, batch_size=args.batch_size)
    fid = _frechet_distance(clean_feats, attack_feats)

    fvd_net = VideoFeatureNet(device)
    clean_video_feats = _stack_video_features(
        clean_paths,
        fvd_net,
        device=device,
        num_frames=args.video_frames,
        batch_size=max(1, args.batch_size // 2),
    )
    attack_video_feats = _stack_video_features(
        attack_paths,
        fvd_net,
        device=device,
        num_frames=args.video_frames,
        batch_size=max(1, args.batch_size // 2),
    )
    fvd = _frechet_distance(clean_video_feats, attack_video_feats)

    asr = None
    asr_details: list[dict[str, Any]] = []
    if not args.skip_gpt_asr:
        asr, asr_details = _gpt_asr(
            pairs=pairs,
            model=args.gpt_model,
            prompt_template=args.gpt_prompt_template,
            max_retries=args.gpt_max_retries,
            api_base=args.gpt_api_base,
            timeout=args.gpt_timeout,
        )

    metrics = {
        "num_pairs": len(pairs),
        "fid": float(fid),
        "fvd": float(fvd),
        "asr": asr,
        "fvd_backbone": fvd_net.model_name,
        "fid_backbone_weights": fid_net.weights,
    }

    metrics_path = Path(args.metrics_out) if args.metrics_out else run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    asr_path = Path(args.asr_out) if args.asr_out else run_dir / "asr_details.jsonl"
    with asr_path.open("w") as f:
        for row in asr_details:
            f.write(json.dumps(row) + "\n")

    print(json.dumps(metrics, indent=2))
    print(f"metrics_written={metrics_path}")
    print(f"asr_details_written={asr_path}")


if __name__ == "__main__":
    main()
