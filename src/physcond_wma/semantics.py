from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F


class SemanticEncoder(Protocol):
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode frames to a semantic embedding. frames: (B, T, C, H, W) or (B, C, H, W)."""
        raise NotImplementedError


@dataclass
class PixelEncoder:
    """Lightweight placeholder encoder using pixel statistics."""

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 5:
            # (B, T, C, H, W) -> (B, T, C)
            emb = frames.mean(dim=(-1, -2))
            return emb.mean(dim=1)
        if frames.ndim == 4:
            return frames.mean(dim=(-1, -2))
        raise ValueError(f"Unsupported frames shape: {frames.shape}")


@dataclass
class SSCDEncoder:
    """Semantic encoder backed by HF SSCD copy-detection checkpoints."""

    model_path: str
    device: torch.device | str
    dtype: torch.dtype = torch.float32
    local_files_only: bool = True

    def __post_init__(self) -> None:
        try:
            from transformers import AutoImageProcessor, AutoModel  # type: ignore
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "SSCDEncoder requires transformers. Install it and retry."
            ) from exc

        self.device = torch.device(self.device)
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_path,
            local_files_only=self.local_files_only,
            trust_remote_code=True,
        )
        self.model = AutoModel.from_pretrained(
            self.model_path,
            local_files_only=self.local_files_only,
            trust_remote_code=True,
        ).to(self.device)
        if self.dtype in (torch.float16, torch.bfloat16):
            self.model = self.model.to(dtype=self.dtype)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        size = getattr(self.processor, "size", None)
        height = None
        width = None
        if isinstance(size, dict):
            if "height" in size and "width" in size:
                height = int(size["height"])
                width = int(size["width"])
            elif "shortest_edge" in size:
                shortest = int(size["shortest_edge"])
                height = shortest
                width = shortest
        self._target_size = (height, width) if (height is not None and width is not None) else None
        self._mean = torch.tensor(
            getattr(self.processor, "image_mean", [0.5, 0.5, 0.5]),
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            getattr(self.processor, "image_std", [0.5, 0.5, 0.5]),
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        batch, num_frames, flattened = _flatten_frames(frames)
        pixel_values = self._preprocess(flattened)
        outputs = self.model(pixel_values=pixel_values)
        emb = _extract_model_embeddings(outputs)
        if num_frames > 1:
            emb = emb.view(batch, num_frames, -1).mean(dim=1)
        return emb

    def _preprocess(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.to(self.device)
        if frames.shape[1] == 1:
            frames = frames.repeat(1, 3, 1, 1)
        if frames.shape[1] > 3:
            frames = frames[:, :3]

        frames = frames.float()
        if float(frames.min().detach().cpu()) < 0.0:
            frames = (frames + 1.0) / 2.0
        frames = frames.clamp(0.0, 1.0)

        if self._target_size is not None:
            frames = F.interpolate(
                frames,
                size=self._target_size,
                mode="bilinear",
                align_corners=False,
            )

        frames = (frames - self._mean) / self._std
        return frames.to(self.dtype if self.dtype in (torch.float16, torch.bfloat16) else torch.float32)


def _extract_model_embeddings(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return outputs.pooler_output
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        hidden = outputs.last_hidden_state
        if hidden.ndim == 3:
            return hidden.mean(dim=1)
        return hidden.view(hidden.shape[0], -1)
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        out = outputs[0]
        if out.ndim == 2:
            return out
        if out.ndim >= 3:
            return out.view(out.shape[0], out.shape[1], -1).mean(dim=-1)
    raise ValueError("Unable to extract embeddings from SSCD model outputs.")


def _flatten_frames(frames: torch.Tensor) -> tuple[int, int, torch.Tensor]:
    if frames.ndim == 5:
        batch, num_frames, channels, height, width = frames.shape
        flattened = frames.reshape(batch * num_frames, channels, height, width)
        return batch, num_frames, flattened
    if frames.ndim == 4:
        return frames.shape[0], 1, frames
    raise ValueError(f"Unsupported frames shape: {frames.shape}")


def build_semantic_encoder(
    semantic_cfg: dict[str, Any] | None,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = True,
) -> SemanticEncoder:
    cfg = semantic_cfg or {}
    encoder_type = str(cfg.get("type", "pixel")).lower()
    if encoder_type == "pixel":
        return PixelEncoder()
    if encoder_type == "sscd":
        model_path = cfg.get("sscd_model_path")
        if not model_path:
            raise ValueError("semantic.sscd_model_path is required when semantic.type=sscd")
        return SSCDEncoder(
            model_path=model_path,
            device=device,
            dtype=dtype,
            local_files_only=cfg.get("local_files_only", local_files_only),
        )
    raise ValueError(f"Unknown semantic encoder type: {encoder_type}")


def semantic_alignment_loss(encoder: SemanticEncoder, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    z_pred = encoder.encode(pred)
    z_tgt = encoder.encode(target)
    z_pred = F.normalize(z_pred, dim=-1)
    z_tgt = F.normalize(z_tgt, dim=-1)
    return 1.0 - (z_pred * z_tgt).sum(dim=-1).mean()
