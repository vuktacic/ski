import math
import unittest

import numpy as np
import torch
from scipy.stats import multivariate_t

from experiments.student_t.train import (
    ReconNet,
    mirror_cov,
    mirror_x,
    mirror_y,
    predict_equivariant,
    student_t_nll,
)
from experiments.probability.train import factor


class StudentTTests(unittest.TestCase):
    def test_student_t_nll_matches_scipy(self):
        torch.manual_seed(7)
        raw = torch.randn(16, 14, dtype=torch.double) * 0.3
        y = torch.randn(16, 4, dtype=torch.double)
        df_param = torch.tensor(1.5, dtype=torch.double)
        nu = float(2.0 + torch.nn.functional.softplus(df_param))
        got = student_t_nll(raw, y, df_param).numpy()
        L = factor(raw).numpy()
        mu = raw[:, :4].numpy()
        expected = np.array(
            [
                -multivariate_t.logpdf(y[i].numpy(), loc=mu[i], shape=L[i] @ L[i].T, df=nu)
                for i in range(16)
            ]
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_equivariant_prediction_is_exact(self):
        torch.manual_seed(3)
        net = ReconNet(13, width=32, depth=2, arch="resmlp", dist="student_t").eval()
        x = torch.randn(8, 13)
        xm = mirror_x(x)
        mu1, L1 = predict_equivariant(net, x, xm, mirror_eval=True)
        mu2, L2 = predict_equivariant(net, xm, x, mirror_eval=True)
        torch.testing.assert_close(mu2, mirror_y(mu1), atol=1e-5, rtol=1e-5)
        cov1 = L1 @ L1.transpose(1, 2)
        cov2 = L2 @ L2.transpose(1, 2)
        torch.testing.assert_close(cov2, mirror_cov(cov1), atol=1e-5, rtol=1e-5)
