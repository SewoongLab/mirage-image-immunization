from __future__ import annotations

import torch
import unittest

from mirage.optimization.projections import apply_perturbation_mask, project_l2, project_linf


class ProjectionTest(unittest.TestCase):
    def test_project_linf_respects_budget(self):
        x0 = torch.full((1, 3, 4, 4), 0.5)
        x = torch.ones_like(x0)

        projected = project_linf(x, x0, eps=0.1)

        self.assertTrue(torch.all(projected <= 0.6))
        self.assertTrue(torch.all(projected >= 0.4))


    def test_project_l2_respects_budget(self):
        x0 = torch.zeros((1, 3, 4, 4))
        x = torch.ones_like(x0)

        projected = project_l2(x, x0, eps=1.0)

        self.assertLessEqual(torch.linalg.vector_norm((projected - x0).flatten(1), dim=1).item(), 1.00001)


    def test_apply_perturbation_mask_keeps_masked_pixels_at_source(self):
        x0 = torch.zeros((1, 3, 2, 2))
        x = torch.ones_like(x0)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

        masked = apply_perturbation_mask(x, x0, mask)

        self.assertEqual(masked[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(masked[0, 0, 0, 1].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
