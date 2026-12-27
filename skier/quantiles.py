"""Explore resistance quantiles, allowing unphysical fits to flag model problems."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from local_paths import ARTIFACTS
from .plane import Plane

LEVELS = (0.05, 0.10, 0.15, 0.25, 0.50)
RADII = (5, 10, 20)


def fit(X, y, q):
    """Dual of quantile regression. Two equality constraints, one weight per row."""
    if not 0 < q < 1 or np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Need an interior quantile and independent predictors")
    sol = linprog(
        -y, A_eq=X.T, b_eq=np.zeros(X.shape[1]), bounds=(q - 1, q), method="highs"
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return -sol.eqlin.marginals


def study(rows, radius, p=Plane()):
    def col(key):
        return np.array([float(r[f"{key}_{radius}"]) for r in rows])

    day = np.array([r["day"] for r in rows])
    normal, v2, y = col("normal"), col("speed_squared"), col("total")
    X = np.column_stack((normal, p.rho * v2 / (2 * p.mass)))
    # Rescale both axes to a common normal load for plotting only.
    n0 = float(np.median(normal))
    data = dict(
        normal=n0,
        points=np.column_stack((v2 * n0 / normal, y * n0 / normal)).round(6).tolist(),
        fits=[],
    )
    for q in LEVELS:
        beta = fit(X, y, q)
        others = {}
        held = np.empty_like(y)
        for d in sorted(set(day)):
            train = day != d
            b = fit(X[train], y[train], q)
            others[d] = b.tolist()
            held[~train] = X[~train] @ b
        data["fits"].append(
            dict(
                q=q, beta=beta.tolist(), omitted=others, below=float(np.mean(y < held))
            )
        )
        print(
            radius,
            q,
            beta.round(4),
            np.array(list(others.values())).min(0).round(4),
            np.array(list(others.values())).max(0).round(4),
            round(np.mean(y < held), 3),
        )
    return data


if __name__ == "__main__":
    folder = ARTIFACTS / "physics"
    with (folder / "cypress.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if float(r["residual_m"]) <= 5 and float(r["mismatch_mps"]) <= 3
        ]
    p = Plane()
    data = dict(
        scale=p.rho / (2 * p.mass),
        base=[p.glide, p.cda],
        runs={r: study(rows, r, p) for r in RADII},
    )
    payload = json.dumps(data, allow_nan=False)
    (folder / "quantiles.json").write_text(payload)
    (folder / "quantiles.html").write_text(
        Path(__file__).with_suffix(".in").read_text().replace("__DATA__", payload)
    )
