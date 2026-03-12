from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Optional

import torch

from ..attack import WorldModelAdapter
from ..conditions import ConditionBundle


@dataclass
class DriveDreamerAdapterConfig:
    guidance_scale: float = 7.5
    num_frames: int = 1


def add_drivedreamer_paths(external_root: str | Path) -> None:
    root = Path(external_root)
    paths = [
        root / "dreamer-datasets",
        root / "dreamer-models",
        root / "dreamer-train",
        root / "dreamer-train" / "projects" / "DriveDreamer",
    ]
    for p in paths:
        if p.exists():
            sys.path.insert(0, str(p))


def load_drivedreamer_pipeline(
    external_root: str | Path,
    pretrained: str,
    drivedreamer_model_path: str,
    unet3d_model_path: Optional[str],
    device: torch.device,
    dtype: torch.dtype,
    local_files_only: bool = True,
):
    add_drivedreamer_paths(external_root)
    from dreamer_models import StableDiffusionControlPipeline  # type: ignore
    if StableDiffusionControlPipeline is None:
        try:
            from dreamer_models.pipelines.control.pipeline_stable_diffusion_control import (  # type: ignore
                StableDiffusionControlPipeline as _StableDiffusionControlPipeline,
            )
            StableDiffusionControlPipeline = _StableDiffusionControlPipeline
        except Exception as exc:
            raise ImportError(
                "Failed to import DriveDreamer StableDiffusionControlPipeline. "
                "Install missing DriveDreamer dependencies (for example `compel`) "
                "and verify external/DriveDreamer PYTHONPATH setup."
            ) from exc

    variant = "fp16" if dtype == torch.float16 else None
    pipe = StableDiffusionControlPipeline.from_pretrained(
        pretrained,
        drivedreamer_model_path=drivedreamer_model_path,
        unet3d_model_path=unet3d_model_path,
        torch_dtype=dtype,
        variant=variant,
        local_files_only=local_files_only,
        safety_checker=None,
    )
    pipe.to(device)
    pipe.eval()
    return pipe


class DriveDreamerAdapter(WorldModelAdapter):
    def __init__(
        self,
        pipeline,
        prompt_embeddings: torch.Tensor,
        config: DriveDreamerAdapterConfig,
    ) -> None:
        self.pipe = pipeline
        self.cfg = config
        self.device = pipeline.unet.device
        self.dtype = pipeline.unet.dtype

        self.num_frames = config.num_frames
        self.do_cfg = config.guidance_scale > 1.0

        self.base_batch_size = int(prompt_embeddings.shape[0])
        if self.do_cfg:
            neg = torch.zeros_like(prompt_embeddings)
            prompt_embeddings = torch.cat([neg, prompt_embeddings], dim=0)
        self.prompt_embeddings = prompt_embeddings.to(self.device, self.dtype)

        self._last_diffusion_loss: Optional[torch.Tensor] = None
        self._timestep_to_index: Dict[int, int] = {}

    def set_timesteps(self, num_inference_steps: int) -> list[torch.Tensor]:
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = list(self.pipe.scheduler.timesteps)
        self._timestep_to_index = {int(t.item() if isinstance(t, torch.Tensor) else t): i for i, t in enumerate(timesteps)}
        return timesteps

    def prepare_latents(self, height: int, width: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        num_channels_latents = self.pipe.unet.config.in_channels
        return self.pipe.prepare_latents(
            self.base_batch_size,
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

        dd_latents, objs = self._compute_dd_outputs(cond)
        if dd_latents is not None:
            latent_model_input = torch.cat((latent_model_input, dd_latents), dim=1)

        cross_attention_kwargs = None
        if objs is not None:
            cross_attention_kwargs = dict(gligen=dict(objs=objs))

        cur_step = self._timestep_to_index.get(int(t), 0)
        noise_pred = self.pipe.forward_unet(
            cur_step=cur_step,
            latent_model_input=latent_model_input,
            timestep=t,
            encoder_hidden_states=self.prompt_embeddings,
            cross_attention_kwargs=cross_attention_kwargs,
            return_dict=False,
            num_frames=self.num_frames if self.num_frames > 1 else None,
            chunk_size=self.num_frames if self.num_frames > 1 else None,
        )

        if self.do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.cfg.guidance_scale * (noise_pred_text - noise_pred_uncond)

        self._last_diffusion_loss = noise_pred.pow(2).mean()
        return self.pipe.scheduler.step(noise_pred, t, x_t, return_dict=False)[0]

    def diffusion_loss(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        if self._last_diffusion_loss is None:
            return x_t.pow(2).mean()
        return self._last_diffusion_loss

    def predict_x0(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        # Decode latents to image space for semantic alignment
        image = self.pipe.vae.decode(x_t / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        return image

    def _compute_dd_outputs(self, cond: ConditionBundle):
        from dreamer_models.pipelines.mixin.utils import repeat_data  # type: ignore

        dd_latents = None
        if "grounding_downsampler_input" in cond.tensors:
            gd = cond.tensors["grounding_downsampler_input"]
            if gd.ndim == 3:
                gd = gd.unsqueeze(0)
            gd = gd.to(self.device, self.dtype)
            dd_latents = self.pipe.DriveDreamer("grounding_downsampler", gd)
            dd_latents = repeat_data(
                dd_latents,
                batch_size=self.base_batch_size,
                num_images_per_prompt=1,
                num_frames=self.num_frames if self.num_frames > 1 else None,
                do_classifier_free_guidance=self.do_cfg,
            )

        objs = None
        # Build position net inputs from meta + current boxes
        pos_inputs = {}
        if "boxes" in cond.tensors:
            pos_inputs["boxes"] = cond.tensors["boxes"]
        for key in ["masks", "positive_embeddings", "text_embeddings", "text_masks", "image_embeddings", "image_masks"]:
            if key in cond.meta:
                pos_inputs[key] = cond.meta[key]
        if pos_inputs:
            for key, val in pos_inputs.items():
                if val.ndim == 2:
                    val = val.unsqueeze(0)
                pos_inputs[key] = val.to(self.device, self.dtype)
                pos_inputs[key] = repeat_data(
                    pos_inputs[key],
                    batch_size=self.base_batch_size,
                    num_images_per_prompt=1,
                    num_frames=self.num_frames if self.num_frames > 1 else None,
                )
                if self.do_cfg:
                    pos_inputs[key] = torch.cat([pos_inputs[key]] * 2)
                    pos_inputs[key][: pos_inputs[key].shape[0] // 2] = 0
            objs = self.pipe.DriveDreamer("position_net", **pos_inputs)
        return dd_latents, objs
