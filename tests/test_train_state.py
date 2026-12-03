import unittest
from types import SimpleNamespace

import torch
from torch import nn

from scripts.train import (
    capture_adapter_state,
    capture_adalora_allocator_state,
    optimizer_step,
    restore_adapter_state,
    restore_adalora_allocator_state,
    should_stop_early,
    set_seed,
)


class TrainingStateTests(unittest.TestCase):
    def test_adalora_importance_state_is_captured_and_restored(self):
        allocator = SimpleNamespace(
            ipt={"layer": torch.tensor([1.0, 2.0])},
            exp_avg_ipt={"layer": torch.tensor([3.0, 4.0])},
            exp_avg_unc={"layer": torch.tensor([5.0, 6.0])},
        )
        config = SimpleNamespace(rank_pattern={"layer.lora_E": [True, False]})
        model = SimpleNamespace(
            base_model=SimpleNamespace(rankallocator=allocator),
            peft_config={"default": config},
        )

        state = capture_adalora_allocator_state(model)
        allocator.ipt["layer"].zero_()
        allocator.exp_avg_ipt.clear()
        allocator.exp_avg_unc.clear()
        config.rank_pattern = None
        restore_adalora_allocator_state(model, state)

        self.assertTrue(torch.equal(allocator.ipt["layer"], torch.tensor([1.0, 2.0])))
        self.assertTrue(
            torch.equal(allocator.exp_avg_ipt["layer"], torch.tensor([3.0, 4.0]))
        )
        self.assertTrue(
            torch.equal(allocator.exp_avg_unc["layer"], torch.tensor([5.0, 6.0]))
        )
        self.assertEqual(config.rank_pattern, {"layer.lora_E": [True, False]})

    def test_adapter_parameters_are_saved_and_restored_without_base_weights(self):
        model = nn.Module()
        model.lora_A = nn.Linear(2, 2, bias=False)
        original = model.lora_A.weight.detach().clone()
        state = capture_adapter_state(model)
        model.lora_A.weight.data.zero_()

        restore_adapter_state(model, state)

        self.assertTrue(torch.equal(model.lora_A.weight, original))
        self.assertEqual(set(state), {"lora_A.weight"})

    def test_ia3_has_no_adalora_allocator_state(self):
        model = SimpleNamespace(base_model=SimpleNamespace())

        self.assertIsNone(capture_adalora_allocator_state(model))
        restore_adalora_allocator_state(model, None)

    def test_amp_overflow_skips_optimizer_update(self):
        model = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        initial_weight = model.weight.detach().clone()
        model.weight.grad = torch.ones_like(model.weight)

        class OverflowScaler:
            def __init__(self):
                self.scale = 8.0
                self.step_attempts = 0

            def get_scale(self):
                return self.scale

            def step(self, optimizer):
                self.step_attempts += 1

            def update(self):
                self.scale = 4.0

        scaler = OverflowScaler()
        succeeded = optimizer_step(model, optimizer, scaler, grad_clip=1.0)

        self.assertFalse(succeeded)
        self.assertEqual(scaler.step_attempts, 1)
        self.assertTrue(torch.equal(model.weight, initial_weight))

    def test_adalora_early_stop_waits_for_final_rank_budget(self):
        common = {
            "method": "adalora",
            "patience_reached": True,
            "total_step": 20,
            "adalora_tfinal": 4,
        }

        self.assertFalse(should_stop_early(global_step=15, **common))
        self.assertTrue(should_stop_early(global_step=16, **common))
        self.assertTrue(
            should_stop_early(
                method="ia3",
                patience_reached=True,
                global_step=1,
                total_step=20,
                adalora_tfinal=None,
            )
        )

    def test_seed_setup_enables_deterministic_cudnn(self):
        set_seed(17)

        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)


if __name__ == "__main__":
    unittest.main()
