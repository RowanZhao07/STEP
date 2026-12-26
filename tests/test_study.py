"""CPU checks for the supplementary measurements and controlled model changes."""

import unittest

import numpy as np
import torch

from step.models.model import criterion
from step.models.query_head import QueryPSP, geometry
from step.models.segmentor import edge_band
from tools.study.data import KITTI_PRED, KITTI_TARGET, semantic
from tools.study.measures import bands, contour_counts, corrections, stats
from tools.study.probes import PERMUTATION, SWITCHES, offset_permutation, perturb_rgb, switch


class ProtocolTests(unittest.TestCase):
    def test_bands_match_original_and_ignore_void(self):
        y = torch.randint(0, 21, (3, 13, 19), dtype=torch.uint8)
        y[:, :, 3:6] = 255
        values = bands(y, (1, 4, 8, 12, 16))
        for width, array in values.items():
            np.testing.assert_array_equal(array, edge_band(y, width).numpy())
            self.assertFalse(array[y.numpy() == 255].any())
        # A void gap of three pixels separates the first pair of valid labels.
        y = torch.tensor([[[1, 255, 255, 255, 3]]])
        self.assertEqual(int(edge_band(y, 3).sum()), 0)
        self.assertEqual(int(edge_band(y, 4).sum()), 2)

    def test_sufficient_statistics(self):
        y = np.array([0, 1, 2, 255], np.uint8)
        a = np.array([0, 2, 0, 1], np.uint8)
        b = np.array([2, 1, 2, 1], np.uint8)
        np.testing.assert_array_equal(stats(y, a)[:, :3], [[1, 0, 0], [2, 0, 1], [1, 1, 1]])
        np.testing.assert_array_equal(corrections(y, a, b), [2, 1])

    def test_contour_requires_same_label_and_ignores_invalid(self):
        y = np.zeros((5, 12), np.uint8)
        y[:, :4] = 1
        pred = np.zeros_like(y)
        pred[:, :6] = 1
        np.testing.assert_array_equal(contour_counts(y, pred, 1), [0, 5, 0, 5])
        np.testing.assert_array_equal(contour_counts(y, pred, 2), [5, 5, 5, 5])
        np.testing.assert_array_equal(contour_counts(y, pred * 2, 2), [0, 5, 0, 5])
        y[:, 3:7] = 255
        np.testing.assert_array_equal(contour_counts(y, pred), [0, 0, 0, 0])

    def test_transfer_label_sets(self):
        np.testing.assert_array_equal(
            KITTI_TARGET[[0, 7, 24, 25, 26, 27, 28, 32, 33, 255]], [255, 0, 15, 15, 7, 0, 6, 14, 2, 255]
        )
        np.testing.assert_array_equal(KITTI_PRED[[0, 1, 2, 6, 7, 14, 15, 19]], [0, 0, 2, 6, 7, 14, 15, 0])

    def test_coco_overlaps_and_crowds(self):
        try:
            from pycocotools import mask
        except ImportError:
            self.skipTest("Optional transfer dependency pycocotools")
        a = dict(category_id=1, iscrowd=0, segmentation=[[0, 0, 4, 0, 4, 5, 0, 5]])
        b = np.zeros((5, 8), order="F", dtype=np.uint8)
        b[:, 2:6] = 1
        other = dict(category_id=3, iscrowd=0, segmentation=mask.encode(b))
        native = semantic([a, other], (8, 5))
        np.testing.assert_array_equal(native[0], [15, 15, 255, 255, 7, 7, 0, 0])
        np.testing.assert_array_equal(semantic([other, a], (8, 5)), native)
        crowd = dict(category_id=3, iscrowd=1, segmentation=dict(size=[5, 8], counts=[10, 20, 10]))
        np.testing.assert_array_equal(semantic([crowd, a], (8, 5))[0], [15, 15, 255, 255, 255, 255, 0, 0])

    def test_probe_transforms(self):
        xy, _ = geometry(2, 3, 4, "cpu")
        out = offset_permutation(xy)
        self.assertEqual(sorted(PERMUTATION), list(range(16)))
        self.assertTrue((xy != out).any(0).all())
        torch.testing.assert_close(out[:, 4:, 4:8], out[:, :4, :4])
        x = torch.randn(3, 3, 32, 48)
        before = x.clone()
        result = perturb_rgb(x, "shuffle", 0)
        torch.testing.assert_close(result[1:], perturb_rgb(x[1:], "shuffle", 1))
        torch.testing.assert_close(result.flatten(2).sort().values, x.flatten(2).sort().values)
        torch.testing.assert_close(perturb_rgb(torch.ones_like(x), "blur", 0), torch.ones_like(x))
        self.assertFalse(torch.equal(result, before))
        torch.testing.assert_close(before, x)

    def test_unpad_preserves_scores_and_excludes_padding(self):
        from tools.study.run import unpad

        logits = torch.full((2, 2, 640, 640), -5.0)
        logits[0, 0, 220:420] = 3
        logits[1, 1, 223:416] = 2
        cropped = unpad(logits, [(220, 200), (223, 193)])
        self.assertEqual(tuple(cropped.shape), (2, 2, 640, 640))
        torch.testing.assert_close(cropped[0, 0], torch.full_like(cropped[0, 0], 3))
        torch.testing.assert_close(cropped[1, 1], torch.full_like(cropped[1, 1], 2))

    def test_error_decomposition(self):
        from tools.study.report import boundary_errors

        y = np.array([0, 0, 1, 1, 1, 2, 255], dtype=np.uint8)
        p = np.array([0, 2, 1, 2, 0, 0, 0], dtype=np.uint8)
        result = boundary_errors(stats(y, p))
        self.assertEqual(
            result, dict(background_as_fg=1, fg_as_background=2, wrong_fg_label=1, binary_fg_iou=40.0)
        )

    def test_dual_edge_loss_weight(self):
        y = torch.randint(0, 4, (2, 16, 16))
        y[:, :3] = 255
        logits = torch.randn((2, 21, 4, 4))
        edge = torch.randn((2, 4, 4))
        shared = criterion(logits, edge, y, 0.2, 0.1, 2)
        twin = criterion(logits, torch.stack((edge, edge), 1), y, 0.2, 0.1, 2)
        torch.testing.assert_close(shared, twin)

    def test_foreground_class_sensitivity(self):
        from tools.study.report import foreground_gain

        y = np.array([0, 1, 2, 3], np.uint8)
        base = stats(y, np.array([1, 0, 2, 3], np.uint8))
        result = foreground_gain(base, stats(y, y))
        self.assertEqual(result["classes"], 3)
        self.assertEqual(result["improved"], 1)
        self.assertAlmostEqual(result["mean_pp"], 100 / 3)
        self.assertEqual(result["min_leave_one_out_pp"], 0.0)
        self.assertEqual(foreground_gain(stats(y, y), base)["min_leave_one_out_pp"], -50.0)

    def test_film_statistics(self):
        from tools.study.report import film_statistics

        record = dict(gamma=dict(mean_rms=3, varying_rms=4), beta=dict(mean_rms=0, varying_rms=0))
        got = film_statistics(dict(arch="query", film=record))
        self.assertEqual(got["gamma"]["constant_pct"], 36)
        self.assertIsNone(got["beta"]["constant_pct"])
        with self.assertRaises(ValueError):
            film_statistics(dict(arch="no_coord", film=record))

    def test_separate_gate_gradients(self):
        # For a zero displacement and a nonzero residual, a segmentation-only objective
        # has no derivative through the first gate, but does through the second gate.
        torch.set_num_threads(2)
        head = QueryPSP("query", "separate").eval()
        with torch.no_grad():
            head.residual.bias.fill_(1)
        logits, _ = head(torch.randn(1, 4, 384, 5, 5), torch.randn(1, 3, 80, 80))
        logits.mean().backward()
        torch.testing.assert_close(head.edge.bias.grad, torch.zeros_like(head.edge.bias))
        self.assertGreater(float(head.edge_residual.bias.grad), 0.0)

    def test_gate_design(self):
        torch.set_num_threads(2)
        head = QueryPSP("query", "separate").eval()
        self.assertEqual(sum(p.numel() for p in head.edge_residual.parameters()), 33)
        self.assertIsNot(head.edge.weight, head.edge_residual.weight)
        torch.testing.assert_close(head.edge.weight, head.edge_residual.weight)
        # Nonzero synthetic corrections and a constant gate make all four cells distinguishable.
        with torch.no_grad():
            head.shift.bias.fill_(0.5)
            head.residual.bias.fill_(1.0)
            head.edge.weight.zero_()
            head.edge.bias.zero_()
            head.edge_residual.load_state_dict(head.edge.state_dict())
            levels, image = torch.randn(1, 4, 384, 5, 5), torch.randn(1, 3, 80, 80)
            out = {}
            for gate in ("none", "shift", "residual", "shared", "separate"):
                head.gate = gate
                out[gate], edge = head(levels, image)
                self.assertEqual(edge.ndim, 4 if gate == "separate" else 3)
            torch.testing.assert_close(out["shared"], out["separate"])
            torch.testing.assert_close(out["none"] - out["residual"], torch.full_like(out["none"], 0.5))
            torch.testing.assert_close(out["shift"] - out["shared"], torch.full_like(out["none"], 0.5))
            self.assertGreater((out["none"] - out["shift"]).abs().max().item(), 1e-5)

    def test_gate_interventions_and_reset(self):
        torch.set_num_threads(2)
        head = QueryPSP("query", "shared").eval()
        with torch.no_grad():
            head.shift.bias.fill_(0.4)
            head.residual.bias.fill_(1.0)
            head.edge.weight.zero_()
            head.edge.bias.zero_()
            levels = torch.randn(1, 4, 384, 5, 5)
            image = torch.randn(1, 3, 80, 80)
            clean = head(levels, image)[0]
            outputs = {}
            for mode in SWITCHES:
                outputs[mode] = switch(head, levels, image, mode)
                self.assertEqual(head.gate, "shared")
                torch.testing.assert_close(head(levels, image)[0], clean)
            torch.testing.assert_close(outputs["shift"], clean + 0.5)
            torch.testing.assert_close(outputs["drop_residual"], clean - 0.5)
            torch.testing.assert_close(outputs["drop_both"], outputs["drop_shift"] - 0.5)
            torch.testing.assert_close(outputs["none"], outputs["residual"] + 0.5)
            coarse = head.psp(levels[:, -1])
            ordinary = torch.nn.functional.interpolate(
                coarse, scale_factor=4, mode="bilinear", align_corners=False
            )
            torch.testing.assert_close(outputs["drop_both"], ordinary, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
