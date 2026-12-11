import copy
import tempfile
import unittest

import torch
from peft import PeftModel
from torch import nn

from src.models import build_model


class TinyAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        mixed = torch.tanh(
            self.q_proj(hidden) + self.k_proj(hidden) + self.v_proj(hidden)
        )
        return self.proj(mixed)


class TinyMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden_dim)
        self.fc1_x = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.fc1_g(hidden))
        return self.fc2(gate * self.fc1_x(hidden))


class TinyBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.attn = TinyAttention(dim)
        self.mlp = TinyMLP(dim, hidden_dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attn(hidden)
        return hidden + self.mlp(hidden)


class TinyEVA(nn.Module):
    """Small stand-in with the same module names as the real EVA-02 model."""

    def __init__(self, dim: int = 8, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TinyBlock(dim, hidden_dim), TinyBlock(dim, hidden_dim)]
        )
        self.head = nn.Linear(dim, num_classes)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


class AdapterRoundtripTests(unittest.TestCase):
    def _assert_roundtrip(self, method: str) -> None:
        torch.manual_seed(0)
        base = TinyEVA()
        base_state = copy.deepcopy(base.state_dict())
        model = build_model(
            method=method,
            num_classes=3,
            total_step=20 if method == "adalora" else None,
            base_model=base,
            verbose=False,
        )
        inputs = torch.randn(4, 8)
        if method == "adalora":
            optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=1e-3,
            )
            for step in range(5):
                optimizer.zero_grad(set_to_none=True)
                model(inputs).sum().backward()
                optimizer.step()
                model.base_model.update_and_allocate(step)

        model.eval()
        with torch.no_grad():
            expected = model(inputs)

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            fresh_base = TinyEVA()
            fresh_base.load_state_dict(base_state)
            loaded = PeftModel.from_pretrained(fresh_base, directory)
            loaded.eval()
            with torch.no_grad():
                actual = loaded(inputs)

        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_ia3_adapter_roundtrip(self):
        self._assert_roundtrip("ia3")

    def test_adalora_adapter_roundtrip(self):
        self._assert_roundtrip("adalora")


if __name__ == "__main__":
    unittest.main()
