from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from physcond_wma.semantics import PixelEncoder, build_semantic_encoder


class _DummyProcessor:
    size = {"height": 32, "width": 32}
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]


class _DummyModel(nn.Module):
    def forward(self, pixel_values: torch.Tensor):
        class _Out:
            pass

        out = _Out()
        out.pooler_output = pixel_values.mean(dim=(2, 3))
        return out


class SemanticEncoderTests(unittest.TestCase):
    def test_pixel_encoder_shape(self) -> None:
        encoder = PixelEncoder()
        frames = torch.randn(2, 3, 16, 16)
        emb = encoder.encode(frames)
        self.assertEqual(tuple(emb.shape), (2, 3))
        self.assertTrue(torch.isfinite(emb).all())

    @patch("transformers.AutoModel.from_pretrained", return_value=_DummyModel())
    @patch("transformers.AutoImageProcessor.from_pretrained", return_value=_DummyProcessor())
    def test_sscd_encoder_path_finite_embeddings(self, *_mocks) -> None:
        encoder = build_semantic_encoder(
            {"type": "sscd", "sscd_model_path": "dummy/local/path"},
            device="cpu",
            dtype=torch.float32,
            local_files_only=True,
        )
        frames = torch.randn(2, 3, 64, 64)
        emb = encoder.encode(frames)
        self.assertEqual(tuple(emb.shape), (2, 3))
        self.assertTrue(torch.isfinite(emb).all())
        normalized = torch.nn.functional.normalize(emb, dim=-1)
        self.assertTrue(torch.isfinite(normalized).all())


if __name__ == "__main__":
    unittest.main()
