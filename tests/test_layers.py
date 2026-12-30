import unittest

import torch
from torch import nn

from src.layers.embedding import Embedding
from src.layers.lm_head import LMHead
from src.layers.rmsnorm import RMSNorm


class TestLayers(unittest.TestCase):
    def check_weight(self, layer: nn.Module, shape: tuple[int, ...]) -> None:
        name = type(layer).__name__
        self.assertIn(
            "weight",
            dict(layer.named_parameters()),
            f"先在 {name}.__init__ 中把 self.weight 注册为 nn.Parameter",
        )
        self.assertEqual(tuple(layer.weight.shape), shape)

    def test_embedding(self):
        ids = torch.tensor([[0, 1, 2, 3], [4, 1, 2, 5]])
        layer = Embedding(vocab_size=16, hidden_size=8)
        self.check_weight(layer, (16, 8))

        reference = nn.Embedding(16, 8)
        with torch.no_grad():
            layer.weight.copy_(reference.weight)
            actual = layer(ids)
            self.assertEqual(actual.shape, (2, 4, 8))
            torch.testing.assert_close(actual[0, 1], actual[1, 1])
            torch.testing.assert_close(actual, reference(ids))

    def test_rmsnorm(self):
        x = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8) - 32
        x[0, 0] = 0
        x[1, 0] *= 1e-4
        layer = RMSNorm(hidden_size=8, eps=1e-6)
        self.check_weight(layer, (8,))
        torch.testing.assert_close(layer.weight, torch.ones(8))

        reference = nn.RMSNorm(8, eps=1e-6)
        with torch.no_grad():
            reference.weight.copy_(torch.linspace(0.5, 1.5, 8))
            layer.weight.copy_(reference.weight)
            torch.testing.assert_close(layer(x), reference(x))

    def test_lm_head(self):
        x = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8) / 64
        layer = LMHead(hidden_size=8, vocab_size=16)
        self.check_weight(layer, (16, 8))

        reference = nn.Linear(8, 16, bias=False)
        with torch.no_grad():
            layer.weight.copy_(reference.weight)
            actual = layer(x)
            self.assertEqual(actual.shape, (2, 4, 16))
            torch.testing.assert_close(actual, reference(x))
