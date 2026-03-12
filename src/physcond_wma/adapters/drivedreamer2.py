from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import torch

from ..attack import WorldModelAdapter
from ..conditions import ConditionBundle


@dataclass
class DriveDreamer2AdapterConfig:
    num_frames: int
    min_guidance_scale: float = 1.0
    max_guidance_scale: float = 3.0
    fps: int = 7
    motion_bucket_id: int = 127
    noise_aug_strength: float = 0.02
    scheduled_sampling_beta: float = 1.0
    decode_chunk_size: Optional[int] = None


def add_drivedreamer2_paths(external_root: str | Path) -> None:
    root = Path(external_root)
    paths = [
        root / "dreamer-datasets",
        root / "dreamer-models",
        root / "dreamer-train",
        root / "dreamer-train" / "projects" / "DriveDreamer2",
    ]
    for p in paths:
        if p.exists():
            sys.path.insert(0, str(p))


def load_drivedreamer2_pipeline(
    external_root: str | Path,
    pretrained: str,
    weight_path: str,
    device: torch.device,
    dtype: torch.dtype,
    local_files_only: bool = True,
):
    add_drivedreamer2_paths(external_root)
    from dreamer_models import DriveDreamer2Pipeline  # type: ignore
    if DriveDreamer2Pipeline is None:
        try:
            from dreamer_models.pipelines.pipeline_drivedreamer2 import DriveDreamer2Pipeline as _DriveDreamer2Pipeline  # type: ignore
            DriveDreamer2Pipeline = _DriveDreamer2Pipeline
        except Exception as exc:
            raise ImportError(
                "Failed to import DriveDreamer2Pipeline. Install missing DriveDreamer2 "
                "dependencies and verify external/DriveDreamer2 PYTHONPATH setup."
            ) from exc

    variant = "fp16" if dtype == torch.float16 else None
    pipe = DriveDreamer2Pipeline.from_pretrained(
        pretrained,
        torch_dtype=dtype,
        variant=variant,
        local_files_only=local_files_only,
        safety_checker=None,
    )
    pipe.load_weights(weight_path)
    pipe.to(device)
    pipe.eval()
    return pipe


class DriveDreamer2Adapter(WorldModelAdapter):
    def __init__(
        self,
        pipeline,
        prompt_embeddings: torch.Tensor,
        config: DriveDreamer2AdapterConfig,
    ) -> None:
        self.pipe = pipeline
        self.cfg = config
        self.device = pipeline.unet.device
        self.dtype = pipeline.unet.dtype

        self.base_batch_size = int(prompt_embeddings.shape[0])
        self.num_frames = config.num_frames
        self.decode_chunk_size = config.decode_chunk_size or config.num_frames

        self.do_cfg = config.max_guidance_scale > 1.0
        if self.do_cfg:
            neg = torch.zeros_like(prompt_embeddings)
            prompt_embeddings = torch.cat([neg, prompt_embeddings], dim=0)
        self.prompt_embeddings = prompt_embeddings.to(self.device, self.dtype)

        guidance_scale = torch.linspace(
            config.min_guidance_scale,
            config.max_guidance_scale,
            config.num_frames,
        ).unsqueeze(0)
        guidance_scale = guidance_scale.to(self.device, self.dtype)
        guidance_scale = guidance_scale.repeat(self.base_batch_size, 1)
        self.guidance_scale = _append_dims(guidance_scale, 5)

        fps = config.fps - 1
        self.added_time_ids = self.pipe._get_add_time_ids(
            fps,
            config.motion_bucket_id,
            config.noise_aug_strength,
            self.prompt_embeddings.dtype,
            self.base_batch_size,
            1,
            self.do_cfg,
        ).to(self.device)

        self._last_diffusion_loss: Optional[torch.Tensor] = None
        self._timestep_to_index: Dict[int, int] = {}

    def set_timesteps(self, num_inference_steps: int) -> list[torch.Tensor]:
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = list(self.pipe.scheduler.timesteps)
        self._timestep_to_index = {int(t.item() if isinstance(t, torch.Tensor) else t): i for i, t in enumerate(timesteps)}
        return timesteps

    def prepare_latents(self, height: int, width: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        num_channels_latents = self.pipe.vae.config.latent_channels
        return self.pipe.prepare_latents(
            self.base_batch_size,
            self.num_frames,
            num_channels_latents,
            height,
            width,
            self.dtype,
            self.device,
            generator,
            latents=None,
        )

    def denoise_step(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        latent_model_input = torch.cat([x_t] * 2) if self.do_cfg else x_t
        latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, t)

        mask_condition, condition_latents = self._prepare_img_condition(cond, x_t)
        if mask_condition is not None:
            latent_model_input = torch.cat([latent_model_input, mask_condition], dim=2)
        if condition_latents is not None:
            latent_model_input = torch.cat([latent_model_input, condition_latents], dim=2)

        gd_feat = self._encode_downsampler(
            cond.tensors.get("grounding_downsampler_input"),
            self.pipe.grounding_downsampler,
        )
        bd_feat = self._encode_downsampler(
            cond.tensors.get("box_downsampler_input"),
            self.pipe.box_downsampler,
        )
        if gd_feat is not None and bd_feat is not None:
            latent_model_input = torch.cat([latent_model_input, gd_feat, bd_feat], dim=2)
        elif gd_feat is not None:
            latent_model_input = torch.cat([latent_model_input, gd_feat], dim=2)
        elif bd_feat is not None:
            latent_model_input = torch.cat([latent_model_input, bd_feat], dim=2)

        noise_pred = self.pipe.unet(
            latent_model_input,
            t,
            encoder_hidden_states=self.prompt_embeddings,
            added_time_ids=self.added_time_ids,
            num_cams=self.base_batch_size,
            return_dict=False,
        )[0]

        if self.do_cfg:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_cond - noise_pred_uncond)

        self._last_diffusion_loss = noise_pred.pow(2).mean()
        return self.pipe.scheduler.step(noise_pred, t, x_t).prev_sample

    def diffusion_loss(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        if self._last_diffusion_loss is None:
            # Fallback: compute a quick proxy loss.
            return x_t.pow(2).mean()
        return self._last_diffusion_loss

    def predict_x0(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        frames = self.pipe.decode_latents(x_t, self.num_frames, decode_chunk_size=self.decode_chunk_size)
        # [B, C, T, H, W] -> [B, T, C, H, W]
        return frames.permute(0, 2, 1, 3, 4)

    def _prepare_img_condition(self, cond: ConditionBundle, x_t: torch.Tensor):
        img_cond = cond.meta.get("img_cond")
        if img_cond is None:
            return None, None
        if img_cond.ndim == 3:
            img_cond = img_cond.unsqueeze(0)
        img_cond = img_cond.to(device=self.device, dtype=self.dtype)
        condition_latent = self.pipe.vae.encode(img_cond).latent_dist.sample()
        condition_latent = condition_latent * self.pipe.vae.config.scaling_factor
        condition_latent = condition_latent.to(self.dtype)
        condition_latent = condition_latent[None]
        condition_latents = torch.zeros_like(x_t)
        # place only first frame
        if condition_latents.ndim == 5:
            condition_latents[0, 0] = condition_latent[0, 0]
        if self.do_cfg:
            condition_latents = torch.cat([condition_latents] * 2)
        return None, condition_latents

    def _encode_downsampler(self, tensor: Optional[torch.Tensor], module) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        if tensor.device != self.device:
            tensor = tensor.to(self.device)
        tensor = tensor.to(self.dtype)
        if tensor.ndim == 5:
            # (B, T, C, H, W) -> (B*T, C, H, W)
            b, t, c, h, w = tensor.shape
            tensor = tensor.reshape(b * t, c, h, w)
        out = module(tensor)
        out = out.reshape(self.base_batch_size, self.num_frames, *out.shape[1:])
        if self.do_cfg:
            out = torch.cat([torch.zeros_like(out), out])
        return out


def _append_dims(x: torch.Tensor, target_dims: int) -> torch.Tensor:
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}")
    return x[(...,) + (None,) * dims_to_append]
