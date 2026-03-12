from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol, runtime_checkable

import torch

from .conditions import ConditionBundle
from .semantics import SemanticEncoder, semantic_alignment_loss


@runtime_checkable
class WorldModelAdapter(Protocol):
    """Minimal adapter API for a world model diffusion sampler."""

    def denoise_step(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        """Return x_{t-1} given x_t and physical conditions."""
        raise NotImplementedError

    def diffusion_loss(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        """Return scalar diffusion loss proxy used for quality-preserving guidance."""
        raise NotImplementedError

    def predict_x0(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:  # optional
        raise NotImplementedError


@dataclass
class AttackConfig:
    eps: float = 0.05
    eps_norm: str = "linf"  # linf or l2
    step_size_stage1: float = 1e-3
    step_size_stage2: float = 1e-3
    tau: float = 0.1  # diffusion loss threshold
    momentum: float = 0.9
    stage2_fallback_steps: int = 10
    grad_clip: float | None = None
    beta: float = 0.6
    lambda_stage2: float = 0.0


class PhysCondWMA:
    """Two-stage PhysCond-WMA attack implementation skeleton."""

    def __init__(self, config: AttackConfig, semantic_encoder: SemanticEncoder) -> None:
        self.cfg = config
        self.encoder = semantic_encoder

    def run(
        self,
        adapter: WorldModelAdapter,
        x_T: torch.Tensor,
        cond: ConditionBundle,
        target: torch.Tensor,
        timesteps: list[int],
    ) -> tuple[ConditionBundle, torch.Tensor, Dict[str, float]]:
        device = x_T.device
        base = cond.to(device)
        delta = base.zero_like()
        momentum_buf = base.zero_like()

        x_t = x_T
        switch_t = None
        stats = {
            "min_diff_loss": float("inf"),
            "switch_t": -1,
        }

        for i, t in enumerate(timesteps):
            # Build current adversarial condition
            cond_adv = base.apply_delta(delta).requires_grad_(True)

            # Update denoising state
            x_t = adapter.denoise_step(x_t, t, cond_adv)

            # Stage 1: quality-preserving guidance
            diff_loss = adapter.diffusion_loss(x_t, t, cond_adv)
            stats["min_diff_loss"] = min(stats["min_diff_loss"], float(diff_loss.detach().cpu()))

            if switch_t is None and float(diff_loss.detach().cpu()) <= self.cfg.tau:
                if isinstance(t, torch.Tensor):
                    switch_t = int(t.item())
                else:
                    switch_t = int(t)

            if switch_t is None:
                grads = torch.autograd.grad(diff_loss, list(cond_adv.values()), retain_graph=False)
                delta = self._update_delta(delta, grads, step=self.cfg.step_size_stage1)
                continue

            # Stage 2: momentum-guided denoising optimization
            if switch_t is not None:
                grads = self._stage2_combined_grads(
                    adapter=adapter,
                    x_t=x_t,
                    t=t,
                    cond_adv=cond_adv,
                    target=target,
                    diff_loss=diff_loss,
                )
                momentum_buf = self._update_momentum(momentum_buf, grads)
                delta = self._update_delta(delta, [g for g in momentum_buf.values()], step=self.cfg.step_size_stage2)

        if switch_t is None:
            # Fallback: last few steps as stage 2
            for t in timesteps[-self.cfg.stage2_fallback_steps :]:
                cond_adv = base.apply_delta(delta).requires_grad_(True)
                x_t = adapter.denoise_step(x_t, t, cond_adv)
                diff_loss = adapter.diffusion_loss(x_t, t, cond_adv)
                grads = self._stage2_combined_grads(
                    adapter=adapter,
                    x_t=x_t,
                    t=t,
                    cond_adv=cond_adv,
                    target=target,
                    diff_loss=diff_loss,
                )
                momentum_buf = self._update_momentum(momentum_buf, grads)
                delta = self._update_delta(delta, [g for g in momentum_buf.values()], step=self.cfg.step_size_stage2)

        stats["switch_t"] = -1 if switch_t is None else int(switch_t)
        adv_cond = base.apply_delta(delta)
        adv_cond.detach_()
        return adv_cond, x_t.detach(), stats

    def _stage2_combined_grads(
        self,
        *,
        adapter: WorldModelAdapter,
        x_t: torch.Tensor,
        t: int | torch.Tensor,
        cond_adv: ConditionBundle,
        target: torch.Tensor,
        diff_loss: torch.Tensor,
    ) -> list[torch.Tensor]:
        if hasattr(adapter, "predict_x0"):
            x0 = adapter.predict_x0(x_t, t, cond_adv)
        else:
            x0 = x_t
        sem_loss = semantic_alignment_loss(self.encoder, x0, target)
        inputs = list(cond_adv.values())
        sem_grads = self._safe_grads(sem_loss, inputs, retain_graph=True)
        diff_grads = self._safe_grads(diff_loss, inputs, retain_graph=False)

        stage2_scale = 1.0 - float(self.cfg.lambda_stage2)
        combined = []
        for g_sem, g_diff in zip(sem_grads, diff_grads):
            combined.append(stage2_scale * (g_sem - float(self.cfg.beta) * g_diff))
        return combined

    def _safe_grads(
        self,
        loss: torch.Tensor,
        inputs: list[torch.Tensor],
        *,
        retain_graph: bool,
    ) -> list[torch.Tensor]:
        grads = torch.autograd.grad(
            loss,
            inputs,
            retain_graph=retain_graph,
            allow_unused=True,
        )
        safe: list[torch.Tensor] = []
        for inp, grad in zip(inputs, grads):
            safe.append(torch.zeros_like(inp) if grad is None else grad)
        return safe

    def _update_momentum(self, momentum_buf: ConditionBundle, grads: list[torch.Tensor]) -> ConditionBundle:
        out = {}
        for (k, v), g in zip(momentum_buf.items(), grads):
            out[k] = self.cfg.momentum * v + (1.0 - self.cfg.momentum) * g
        return ConditionBundle(out, dict(momentum_buf.meta))

    def _update_delta(
        self, delta: ConditionBundle, grads: list[torch.Tensor], step: float
    ) -> ConditionBundle:
        out = {}
        for (k, v), g in zip(delta.items(), grads):
            if self.cfg.grad_clip is not None:
                g = torch.clamp(g, -self.cfg.grad_clip, self.cfg.grad_clip)
            out[k] = v - step * g
            out[k] = self._project(out[k])
        return ConditionBundle(out, dict(delta.meta))

    def _project(self, delta: torch.Tensor) -> torch.Tensor:
        if self.cfg.eps_norm == "linf":
            return torch.clamp(delta, -self.cfg.eps, self.cfg.eps)
        if self.cfg.eps_norm == "l2":
            flat = delta.view(delta.shape[0], -1)
            norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)
            factor = torch.minimum(torch.ones_like(norm), self.cfg.eps / norm)
            return (flat * factor).view_as(delta)
        raise ValueError(f"Unknown eps_norm: {self.cfg.eps_norm}")
