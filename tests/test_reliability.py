from unittest import TestCase
from collections import Counter
from types import SimpleNamespace
import torch
from experiments.probability.infer import Predictor, heading_scale
from experiments.probability.reliability import bands, reversal


class ReliabilityTests(TestCase):
    def test_effect_of_lateral_error(self):
        speed = torch.tensor([[10.0, 0.0]])
        L = torch.diag(torch.tensor([1.0, 1.0, 5.0, 1.0])).unsqueeze(0)
        self.assertAlmostEqual(heading_scale(speed, L).item(), 5.72958, 4)

    def test_tied_ranks(self):
        w = torch.tensor([0.1, 0.3, 0.6], dtype=torch.double)
        for part in bands(torch.ones_like(w), w):
            torch.testing.assert_close(w, part)

    def test_signed_swing(self):
        swing = reversal(
            torch.tensor([5.0, -5.0, 2.0, 179.0]),
            torch.tensor([2.0, -2.0, 3.0, -179.0]),
        )
        torch.testing.assert_close(swing, torch.tensor([3.0, -3.0, 0.0, 0.0]))

    def test_sidecar(self):
        p = SimpleNamespace(
            ck={"patterns": [(1, 3, 1)]},
            predict=lambda x, b: (b, None, torch.ones(len(b))),
        )
        points = [(i, 0, i * 0.0001, 100, 90, 11) for i in (0, 1, 4, 5)]
        rows = list(Predictor.gaps(p, points, Counter()))
        self.assertEqual([r["time"] for r in rows], [2, 3])
        self.assertTrue(
            all(
                not r["observed"] and r["after_index"] == 1 and r["bearing_deg"] == 90
                for r in rows
            )
        )
        self.assertFalse(list(Predictor.gaps(p, points[:-1], Counter())))
