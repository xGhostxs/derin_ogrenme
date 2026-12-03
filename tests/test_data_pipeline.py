import unittest

import torch
from PIL import Image
from torch.utils.data import RandomSampler

from src.data import WHOIDataset, build_dataloader


class DataPipelineTests(unittest.TestCase):
    def test_prepared_rows_transform_to_normalized_model_input(self):
        edge_marked_image = Image.new("L", (40, 20), color=0)
        for y in range(20):
            for x in range(8):
                edge_marked_image.putpixel((x, y), 255)
                edge_marked_image.putpixel((39 - x, y), 255)
        rows = [{"image": edge_marked_image, "_class_name": "class_a"}]
        dataset = WHOIDataset(
            repo=None,
            split=None,
            class_names=["class_a"],
            train=False,
            rows=rows,
        )

        image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 224, 224))
        self.assertTrue(torch.isfinite(image).all())
        self.assertEqual(label, 0)
        self.assertGreater(float(image[0, 112, 0]), float(image[0, 112, 112]))
        self.assertGreater(float(image[0, 112, -1]), float(image[0, 112, 112]))

    def test_dataloader_returns_batched_images_and_labels(self):
        rows = [
            {"image": Image.new("RGB", (24, 24), color="white"), "_class_name": "a"},
            {"image": Image.new("RGB", (24, 24), color="black"), "_class_name": "b"},
        ]
        dataset = WHOIDataset(None, None, ["a", "b"], train=False, rows=rows)
        loader = build_dataloader(dataset, batch_size=2, shuffle=True, seed=3)

        images, labels = next(iter(loader))

        self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
        self.assertEqual(sorted(labels.tolist()), [0, 1])
        self.assertIsInstance(loader.sampler, RandomSampler)


if __name__ == "__main__":
    unittest.main()
