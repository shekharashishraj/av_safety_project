from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator

import torch


@dataclass
class ConditionBundle:
    """Container for physical conditions (e.g., HDMap embeddings, 3D boxes)."""

    tensors: Dict[str, torch.Tensor]
    meta: Dict[str, Any] = field(default_factory=dict)

    def keys(self) -> Iterable[str]:
        return self.tensors.keys()

    def items(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self.tensors.items()

    def values(self) -> Iterable[torch.Tensor]:
        return self.tensors.values()

    def to(self, device: torch.device | str) -> "ConditionBundle":
        return ConditionBundle({k: v.to(device) for k, v in self.tensors.items()}, dict(self.meta))

    def clone(self, detach: bool = True) -> "ConditionBundle":
        tensors = {}
        for k, v in self.tensors.items():
            nv = v.clone()
            if detach:
                nv = nv.detach()
            tensors[k] = nv
        return ConditionBundle(tensors, dict(self.meta))

    def requires_grad_(self, requires_grad: bool = True) -> "ConditionBundle":
        for v in self.tensors.values():
            v.requires_grad_(requires_grad)
        return self

    def zero_like(self) -> "ConditionBundle":
        return ConditionBundle({k: torch.zeros_like(v) for k, v in self.tensors.items()}, dict(self.meta))

    def apply_delta(self, delta: "ConditionBundle") -> "ConditionBundle":
        out = {}
        for k, v in self.tensors.items():
            dv = delta.tensors.get(k)
            out[k] = v + (dv if dv is not None else 0)
        return ConditionBundle(out, dict(self.meta))

    def detach_(self) -> None:
        for k, v in self.tensors.items():
            self.tensors[k] = v.detach()

    def iter_tensors(self) -> Iterator[torch.Tensor]:
        for v in self.tensors.values():
            yield v
