import unittest
from experiments.experiment.train import metrics, tensors, torch, objective, training_scales


class ExperimentTests(unittest.TestCase):
    def test_frozen_inputs(self):
        row = dict(features=[7.0, 2.0], baseline=[0.0] * 4, residual=[1.0] * 4)
        schema = dict(mean=[3.0, 5.0], std=[2.0, 3.0])
        x, _, _ = tensors([row], schema)
        self.assertEqual(x.tolist(), [[2.0, -1.0]])

    def test_metrics(self):
        pred = torch.tensor([[3.0, 4.0, 0.0, -4.0]])
        truth = torch.tensor([[0.0, 0.0, 3.0, 0.0]])
        report = metrics(pred, truth, torch.ones(4))
        for name, expected in zip(
            ("position", "velocity", "speed", "heading"), (5, 5, 1, 90)
        ):
            self.assertAlmostEqual(report[name]["median"], expected)
        self.assertAlmostEqual(report["loss"], 25)

    def test_heading_wrap(self):
        p = torch.tensor([[0.0, 0.0, -1.0, 0.01]])
        t = torch.tensor([[0.0, 0.0, -1.0, -0.01]])
        self.assertAlmostEqual(
            metrics(p, t, torch.ones(4))["heading"]["median"], 1.145877, 5
        )

    def test_same_physical_loss(self):
        b = torch.tensor([[12.0, 1.0, 10.0, 2.0], [18.0, -2.0, 15.0, -3.0]])
        r = torch.tensor([[0.3, -0.1, 1.0, -0.8], [-0.4, 0.2, -0.9, 0.3]])
        scales = training_scales(r)
        self.assertAlmostEqual(objective(torch.zeros_like(r), r, scales).item(), 1, 6)
        delta = r * 0.4
        self.assertAlmostEqual(
            objective(b + delta, b + r, scales).item(),
            objective(delta, r, scales).item(),
            5,
        )
