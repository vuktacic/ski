import unittest

from experiments.probability.expand import ALL, EXTRA, INITIAL, jobs
from experiments.probability.train import factor, nll, torch


class GaussianTests(unittest.TestCase):
    def test_disjoint_expansion(self):
        original, additional = set(jobs(INITIAL)), set(jobs(EXTRA))
        self.assertEqual((len(original), len(additional)), (30, 186))
        self.assertFalse(original & additional)
        self.assertEqual(original | additional, set(jobs(ALL)))

    def test_independence_and_gradients(self):
        raw = torch.linspace(-0.4, 0.4, 42, dtype=torch.double).reshape(3, 14)
        target = torch.ones_like(raw[:, :4])
        diagonal = raw[:, :8]
        independent = torch.cat([diagonal, torch.zeros_like(raw[:, 8:])], dim=1)
        torch.testing.assert_close(nll(independent, target), nll(diagonal, target))
        for values in (diagonal, raw):
            values = values.detach().requires_grad_()
            dist = torch.distributions.MultivariateNormal(
                values[:, :4], scale_tril=factor(values)
            )
            expected = -dist.log_prob(target)
            actual = nll(values, target)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), values)[0],
                torch.autograd.grad(expected.sum(), values)[0],
            )
