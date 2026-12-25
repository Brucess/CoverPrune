import math
import unittest

import torch

from backends.common import pack_video
from coverprune import Selection, select_indices
from evaluation.tasks import experiment


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reference_indices(self):
        # CPU reference from the original GS transport and VLM-3R transport /
        # group implementations, using each table's neighborhood and normalization.
        torch.manual_seed(17)
        f = torch.randn(80, 12)
        x = torch.randn(80, 3)
        t = torch.arange(80) // 10
        cases = [
            (
                "gs_reasoner",
                "scanqa",
                0.2,
                [3, 6, 7, 9, 11, 14, 15, 18, 19, 20, 26, 27, 28, 41, 55, 56],
                [5, 6, 7, 8, 11, 13, 14, 17, 19, 20, 23, 29, 49, 59, 63, 75],
            ),
            (
                "gs_reasoner",
                "vsibench",
                0.1,
                [1, 3, 6, 15, 17, 18, 28, 50],
                [7, 8, 15, 17, 20, 22, 27, 29],
            ),
            (
                "vlm3r",
                "vsibench",
                0.1,
                [3, 7, 8, 16, 17, 18, 19, 28],
                [5, 7, 8, 13, 17, 20, 27, 29],
            ),
            ("vlm3r", "vsibench", 0.05, [7, 8, 22, 26], [17, 20, 22, 27]),
        ]
        for backend, task, ratio, ot, lite in cases:
            for method, expected in [("coverprune", ot), ("coverprune_lite", lite)]:
                with self.subTest(backend=backend, task=task, ratio=ratio, method=method):
                    cfg = experiment(backend, task, method, ratio)[2]
                    self.assertEqual(select_indices(f, x, t, cfg).tolist(), expected)

    def test_degenerate_and_rounding(self):
        for n in (1, 2, 41):
            for method in ("coverprune", "coverprune_lite"):
                for ratio in (0.01, 0.1, 1.0):
                    x = torch.zeros(n, 3)
                    idx = select_indices(x, x, torch.zeros(n), Selection(method, ratio))
                    self.assertEqual(len(idx), math.ceil(n * ratio))
                    self.assertEqual(idx.tolist(), sorted(set(idx.tolist())))
                    self.assertTrue(((idx >= 0) & (idx < n)).all())

    def test_invalid_inputs(self):
        x = torch.zeros(8, 3)
        cfg = Selection("coverprune", 0.1)
        with self.assertRaises(ValueError):
            Selection("vanilla", 0.1)
        with self.assertRaises(ValueError):
            select_indices(x, x[:7], torch.zeros(8), cfg)
        with self.assertRaises(ValueError):
            select_indices(x, x + torch.nan, torch.zeros(8), cfg)
        with self.assertRaises(ValueError):
            experiment("vlm3r", "scanqa", "vanilla", None)
        with self.assertRaises(ValueError):
            experiment("gs_reasoner", "scanqa", "coverprune", 0.15)

    def test_separators_and_fused_values(self):
        features = torch.arange(392.0).view(2, 196, 1)
        centers = torch.zeros(2, 14, 14, 3)
        sep = torch.tensor([-1.0])
        for method, ratio in [("vanilla", 1.0), ("coverprune_lite", 0.1)]:
            packed, stats = pack_video(
                features + 1000, features, centers, sep, Selection(method, ratio)
            )
            self.assertEqual(stats["kept"], math.ceil(392 * ratio))
            self.assertEqual((packed == -1).sum().item(), 28)
            self.assertEqual(len(packed), stats["kept"] + 28)
            row = 0
            previous = -1
            for value in packed.flatten().tolist():
                if value == -1:
                    row += 1
                else:
                    self.assertEqual((value - 1000) // 14, row)
                    self.assertGreater(value, previous)
                    previous = value
