from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .conditions import ConditionBundle


@dataclass
class ManifestSample:
    conditions: Dict[str, str]
    target: str
    meta: Dict[str, Any]


class ManifestDataset(Dataset):
    """Dataset that loads samples from a JSONL manifest.

    Each line is a JSON object with:
      - conditions: dict of name -> path
      - target: path to target tensor (optional for untargeted runs)
    """

    def __init__(self, manifest_path: str | Path, max_samples: Optional[int] = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.samples: List[ManifestSample] = []
        with self.manifest_path.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                self.samples.append(
                    ManifestSample(
                        conditions=obj["conditions"],
                        target=obj.get("target", ""),
                        meta=obj.get("meta", {}),
                    )
                )
        if max_samples is not None:
            self.samples = self.samples[:max_samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        meta = sample.meta if sample.meta is not None else {}
        cond_tensors = {k: _load_tensor(self.manifest_path.parent / v) for k, v in sample.conditions.items()}
        cond = ConditionBundle(cond_tensors, meta=meta)
        target = _load_tensor(self.manifest_path.parent / sample.target) if sample.target else None
        return cond, target


def _load_tensor(path: Path) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".pt":
        return torch.load(path)
    if path.suffix in {".npy", ".npz"}:
        arr = np.load(path)
        if isinstance(arr, np.lib.npyio.NpzFile):
            # assume single array
            keys = list(arr.keys())
            if len(keys) != 1:
                raise ValueError(f"Expected single array in {path}, found keys: {keys}")
            arr = arr[keys[0]]
        return torch.from_numpy(arr)
    raise ValueError(f"Unsupported tensor file: {path}")
