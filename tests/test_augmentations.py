from __future__ import annotations

import torch
import unittest

from mirage.optimization.augmentations import augment_tensor


class AugmentationTest(unittest.TestCase):
    def test_none_augmentation_returns_same_tensor(self):
        x = torch.rand(1, 3, 16, 20)

        y = augment_tensor(x, "none")

        self.assertIs(y, x)


    def test_supported_augmentations_preserve_shape_and_range(self):
        x = torch.rand(1, 3, 32, 40)
        for mode in ["resize_crop", "paper_area_crop", "square_pad", "scale_jitter", "color_jitter", "hflip"]:
            y = augment_tensor(x, mode)
            self.assertEqual(y.shape, x.shape)
            self.assertGreaterEqual(float(y.min()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
