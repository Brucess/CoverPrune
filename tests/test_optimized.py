"""Exact selection checks, including first-hit stopping and warm-start state."""

import unittest
from unittest.mock import patch

import torch

from backends.common import pack_video
from coverprune import Selection, Selector, select_indices
from coverprune import optimal_transport as ot
from coverprune.cuda_ot import CudaOT


def inputs(device="cpu"):
    torch.manual_seed(136)
    return (
        torch.randn(48, 12, device=device),
        torch.randn(48, 3, device=device),
        torch.arange(48, device=device) // 8,
    )


class CacheTests(unittest.TestCase):
    def test_strided_inputs_and_signed_zero(self):
        run = Selector(Selection("coverprune", 0.125))
        f, xyz, t = inputs()
        f = f[:, ::2]
        f[0, 0] = 0.0
        expected = run(f, xyz, t)
        self.assertTrue(torch.equal(expected, run(f, xyz, t)))
        self.assertEqual(run.hits, 1)
        f[0, 0] = -0.0
        self.assertTrue(torch.equal(select_indices(f, xyz, t, run.config), run(f, xyz, t)))
        self.assertEqual(run.hits, 1)

    def test_only_reuse_identical_inputs(self):
        for method in ("coverprune", "coverprune_lite"):
            cfg = Selection(method, 0.125)
            run = Selector(cfg)
            f, xyz, t = inputs()
            expected = select_indices(f, xyz, t, cfg)
            run(f, xyz, t).zero_()
            self.assertTrue(torch.equal(expected, run(f.clone(), xyz.clone(), t.clone())))
            self.assertEqual(run.hits, 1)
            for tensor in (f, xyz, t):
                tensor[0] += 1
                self.assertTrue(torch.equal(run(f, xyz, t), select_indices(f, xyz, t, cfg)))
                self.assertEqual(run.hits, 1)
            run.config = Selection(method, 0.25)
            self.assertEqual(len(run(f, xyz, t)), 12)
            self.assertEqual(run.hits, 1)
            xyz[0, 0] = torch.nan
            with self.assertRaises(ValueError):
                run(f, xyz, t)

    def test_always_gather_current_fused_values(self):
        visual = torch.arange(196.0).view(1, 196, 1)
        centers = torch.zeros(1, 14, 14, 3)
        sep = torch.tensor([-1.0])
        cfg = Selection("coverprune", 0.05, weighted=False)
        run = Selector(cfg)
        pack_video(visual, visual, centers, sep, run)
        fused = visual + 1000
        actual, stats = pack_video(fused, visual, centers, sep, run)
        expected, ref_stats = pack_video(fused, visual, centers, sep, cfg)
        self.assertEqual(run.hits, 1)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(stats, ref_stats)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GraphTests(unittest.TestCase):
    @torch.inference_mode()
    def test_stopping_iterations_and_bits(self):
        test = self

        class CheckedOT(CudaOT):
            def solve(self, step, warm):
                ref, update = (
                    (ot.log_sinkhorn, "log_step")
                    if self.cfg.log_domain
                    else (ot.sinkhorn, "kernel_step")
                )
                with patch.object(ot, update, wraps=getattr(ot, update)) as calls:
                    expected = ref(self.rows[:step], self.capacity, warm, self.cfg)
                actual = super().solve(step, warm)
                test.assertEqual(actual[2], calls.call_count)
                for x, y in zip(expected, actual[:2]):
                    test.assertTrue(torch.equal(x.view(torch.int32), y.view(torch.int32)))
                return actual

        for log in (False, True):
            for limit, tol in ((1, 1e-4), (11, 0), (13, 1e-4), (17, 2.0)):
                with self.subTest(log_domain=log, limit=limit, tol=tol):
                    cfg = Selection(
                        "coverprune",
                        0.125,
                        log_domain=log,
                        sinkhorn_iters=limit,
                        sinkhorn_tol=tol,
                    )
                    f, xyz, t = inputs("cuda")
                    workspace = CheckedOT(f.device, 48, 6, cfg)
                    # Reuse graph storage with changed values and tied costs.
                    for a in (
                        (f, xyz, t.float()),
                        (-f, xyz.roll(3, 0), t.float()),
                        (f * 0, xyz * 0, t.float() * 0),
                    ):
                        expected = ot.greedy_select(*a, 6, cfg)
                        actual = ot.greedy_select(*a, 6, cfg, workspace=workspace)
                        self.assertTrue(torch.equal(actual, expected))

    @torch.inference_mode()
    def test_reuse_shapes_and_fallback(self):
        f, xyz, t = inputs("cuda")
        cfg = Selection("coverprune", 0.125)
        run = Selector(cfg)
        for n in (48, 32, 48):
            args = f[:n], xyz[:n], t[:n]
            self.assertTrue(torch.equal(run(*args), select_indices(*args, cfg)))
        self.assertIsNotNone(run._workspace)
        self.assertTrue(run._graphs_enabled)

        run = Selector(cfg)
        with patch(
            "coverprune.selection.CudaOT", side_effect=RuntimeError("CUDA graph capture failed")
        ):
            with self.assertWarnsRegex(UserWarning, "reference OT"):
                self.assertTrue(torch.equal(run(f, xyz, t), select_indices(f, xyz, t, cfg)))
            self.assertFalse(run._graphs_enabled)
            self.assertTrue(torch.equal(run(f, -xyz, t), select_indices(f, -xyz, t, cfg)))
