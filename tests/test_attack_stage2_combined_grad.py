from __future__ import annotations

import unittest

import torch

from physcond_wma.attack import AttackConfig, PhysCondWMA
from physcond_wma.conditions import ConditionBundle
from physcond_wma.semantics import PixelEncoder, semantic_alignment_loss


class _Adapter:
    def denoise_step(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        return x_t

    def diffusion_loss(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        return x_t.pow(2).mean()

    def predict_x0(self, x_t: torch.Tensor, t: int, cond: ConditionBundle) -> torch.Tensor:
        return x_t


class Stage2GradientTests(unittest.TestCase):
    def test_combined_gradient_uses_beta_and_lambda(self) -> None:
        attack = PhysCondWMA(
            AttackConfig(beta=0.6, lambda_stage2=0.2),
            PixelEncoder(),
        )
        adapter = _Adapter()
        cond_value = torch.randn(1, 3, 8, 8, requires_grad=True)
        cond = ConditionBundle({"boxes": cond_value})
        target = torch.ones_like(cond_value)

        diff_loss = cond_value.pow(2).mean()
        grads = attack._stage2_combined_grads(
            adapter=adapter,
            x_t=cond_value,
            t=10,
            cond_adv=cond,
            target=target,
            diff_loss=diff_loss,
        )
        combined = grads[0]

        cond_value_ref = cond_value.detach().clone().requires_grad_(True)
        sem_loss = semantic_alignment_loss(PixelEncoder(), cond_value_ref, target)
        diff_loss_ref = cond_value_ref.pow(2).mean()
        sem_grad = torch.autograd.grad(sem_loss, cond_value_ref, retain_graph=True)[0]
        diff_grad = torch.autograd.grad(diff_loss_ref, cond_value_ref)[0]
        expected = (1.0 - attack.cfg.lambda_stage2) * (sem_grad - attack.cfg.beta * diff_grad)
        self.assertTrue(torch.allclose(combined, expected, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
