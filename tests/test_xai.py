import unittest

import numpy as np
import torch

from src.xai import render_cam_overlay, reshape_transform


class XAITests(unittest.TestCase):
    def test_reshape_transform_valid_vit_tokens(self) -> None:
        tokens = torch.randn(2, 197, 768)
        out = reshape_transform(tokens)
        self.assertEqual(tuple(out.shape), (2, 768, 14, 14))

    def test_reshape_transform_non_square_raises(self) -> None:
        tokens = torch.randn(1, 11, 8)
        with self.assertRaises(ValueError):
            reshape_transform(tokens)

    def test_render_cam_overlay_shape_and_range(self) -> None:
        image_tensor = torch.zeros(3, 16, 16, dtype=torch.float32)
        grayscale_cam = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16)
        overlay = render_cam_overlay(image_tensor, grayscale_cam)
        self.assertIsInstance(overlay, np.ndarray)
        self.assertEqual(overlay.shape, (16, 16, 3))
        self.assertGreaterEqual(float(overlay.min()), 0.0)
        self.assertLessEqual(float(overlay.max()), 1.0)


if __name__ == "__main__":
    unittest.main()