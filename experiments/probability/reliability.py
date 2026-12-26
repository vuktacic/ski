"""Validation only. Rank heading errors and check Gaussian coverage."""

import json
from pathlib import Path
from .infer import Predictor, OUT, tracks, torch
from ..grid.train import save
from masking import examples


def bands(score, w, n=5):
    # Split tied scores proportionally so ties cannot exploit date or row order.
    values, ids = torch.unique(score, sorted=True, return_inverse=True)
    mass = torch.zeros_like(values).scatter_add_(0, ids, w)
    end = mass.cumsum(0)
    for i in range(n):
        part = end.clamp(i / n, (i + 1) / n) - (end - mass).clamp(i / n, (i + 1) / n)
        result = (part / mass)[ids] * w
        yield result / result.sum()


def reversal(start_to_mid, start_to_end):
    """Signed size of the smaller swing at a heading extremum, in degrees."""
    second = (start_to_end - start_to_mid + 180) % 360 - 180
    return torch.where(
        start_to_mid * second < 0,
        start_to_mid.sign() * torch.minimum(start_to_mid.abs(), second.abs()),
        0.0,
    )


def main():
    torch.set_num_threads(1)
    net = Predictor()
    runs = list(tracks("validation"))
    rows = []
    weights = []
    days = []
    for k, n in zip(net.ck["patterns"], net.ck["counts"]):
        start = len(rows)
        for day, p in runs:
            block = list(examples(p, k))
            days.extend([day] * len(block))
            rows.extend(block)
        count = len(rows) - start
        weights.extend([n * (k[1] - 1) / count] * count)
    w = torch.tensor(weights, dtype=torch.double)
    w /= w.sum()
    x, b, r = [torch.tensor(z, dtype=torch.double) for z in zip(*rows)]
    m, L, risk = net.predict(x, b)
    truth = b + r
    z = torch.linalg.solve_triangular(L, (truth - m).unsqueeze(2), upper=False).squeeze(
        2
    )
    half = z.square().sum(1) / 2
    # CDF of chi-squared with four degrees of freedom.
    percentile = 1 - (1 + half) * (-half).exp()

    def angle(v):
        return torch.atan2(v[:, 1], v[:, 0]).rad2deg()

    turn = angle(x[:, 4:6])

    def error(a):
        return ((a - angle(truth[:, 2:]) + 180) % 360 - 180).abs()

    err = error(angle(m[:, 2:]))
    baseline = error(turn * x[:, 12])

    def metrics(q):
        avg = lambda a: float(q @ a.double())
        return dict(
            mae=avg(err),
            polar_mae=avg(baseline),
            risk=avg(risk),
            over10=avg(err > 10),
            coverage=[avg(percentile <= p / 100) for p in range(1, 100)],
            z_rms=(q @ z.square()).sqrt().tolist(),
            z_tail3=(q @ (z.abs() > 3).double()).tolist(),
        )

    report = {}
    for name, g in [
        ("all", w > 0),
        ("straight", turn.abs() < 10),
        ("gentle", (turn.abs() >= 10) & (turn.abs() < 30)),
        ("left", turn >= 30),
        ("right", turn <= -30),
        ("2s", x[:, 0] < 2.5),
        ("3s", x[:, 0] >= 2.5),
    ] + [(d, torch.tensor([v == d for v in days])) for d in sorted(set(days))]:
        q = w[g] / w[g].sum()
        result = metrics(w * g / (w * g).sum())
        for key, score in [
            ("model", risk),
            ("endpoint", turn.abs()),
            ("duration", x[:, 0].round()),
        ]:
            result[key] = []
            for part in bands(score[g], q):
                full = torch.zeros_like(w)
                full[g] = part
                a = metrics(full)
                result[key].append(
                    {k: a[k] for k in ("mae", "risk", "over10", "polar_mae")}
                )
        report[name] = result
        print(
            name,
            *[
                round(v, 3)
                for v in (
                    result["coverage"][49],
                    result["coverage"][94],
                    result["mae"],
                    result["polar_mae"],
                    result["over10"],
                )
            ],
            *[
                round(result[k][-1]["over10"] * 0.2 / result["over10"], 3)
                for k in ("model", "endpoint", "duration")
            ],
        )
    ref = json.loads((OUT.parent / "joint.json").read_text())[net.name]["all"]
    assert abs(report["all"]["coverage"][94] - ref["joint95"]) < 1e-5
    true = reversal(angle(truth[:, 2:]), turn)
    inferred = reversal(angle(m[:, 2:]), turn)
    checks = []
    for threshold in (0, 2, 5):
        ref_event = true.abs() > threshold
        candidate = inferred.abs() > threshold
        correct = ref_event & candidate & (true * inferred > 0)
        mass = lambda mask: float(w[mask & (x[:, 0] < 2.5)].sum())
        checks.append(
            dict(
                min_swing=threshold,
                precision=mass(correct) / mass(candidate),
                recall=mass(correct) / mass(ref_event),
                prevalence=mass(ref_event) / mass(w > 0),
            )
        )
    print(checks)
    save(
        OUT.parent / "reliability.json",
        dict(checkpoint=net.name, reversals=checks, n=len(rows), groups=report),
    )

    template = Path(__file__).with_suffix(".in").read_text()
    (OUT.parent / "reliability.html").write_text(
        template.replace("__DATA__", json.dumps(report, allow_nan=False))
    )


if __name__ == "__main__":
    main()
