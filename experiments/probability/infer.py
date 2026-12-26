"""Offline GPS gap estimates. Output is separate from the observed track."""

from collections import Counter
from math import atan2, degrees, isfinite
from pathlib import Path
import json
import torch
from .train import OUT, FLOOR, factor, model
from masking import COLUMNS, observed, usable, inputs, tracks

# Median validation NLL of the three A+ 3x128 full-covariance seeds.
CHECKPOINT = OUT / "A3x128_full_2028.pt"


def heading_scale(velocity, L):
    """First-order angular SD in degrees. L is the joint position/velocity factor."""
    u, v = velocity.unbind(1)
    gradient = torch.stack((-v, u), 1) / velocity.square().sum(
        1, keepdim=True
    ).clamp_min(1e-12)
    return (gradient[:, None, :] @ L[:, 2:, :]).flatten(1).norm(dim=1).rad2deg()


class Predictor:
    def __init__(self, path=CHECKPOINT):
        self.name = Path(path).stem
        ck = self.ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["columns"] != COLUMNS or ck["floor"] != FLOOR or ck["kind"] != "full":
            raise ValueError("Expected a motion-only full Gaussian checkpoint")
        self.net = model(len(COLUMNS), ck["width"], ck["depth"], ck["kind"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()

    @torch.no_grad()
    def predict(self, x, base):
        c = self.ck
        raw = self.net(((x - c["mu"]) / c["sd"]).float()).double()
        mean = base + raw[:, :4] * c["spread"] + c["center"]
        L = factor(raw) * c["spread"][:, None]
        return mean, L, heading_scale(mean[:, 2:], L)

    def gaps(self, points, counts):
        """Index each estimate to the preceding observed fix. Never chain predictions."""
        queries = []
        for i, (a, b) in enumerate(zip(points, points[1:])):
            if b[0] - a[0] <= 1.2:
                continue
            if i == 0 or i + 2 >= len(points):
                counts["edge"] += 1
                continue
            four = points[i - 1 : i + 3]
            k = observed(four)
            if k not in self.ck["patterns"]:
                counts["unsupported"] += 1
                continue
            if not usable(four) or not all(
                isfinite(v) for row in four for v in row[:6]
            ):
                counts["quality"] += 1
                continue
            counts["supported"] += 1
            for j in range(1, k[1]):
                x, base, rot = inputs(four, j)
                queries.append((x, base, rot, i, a[0] + x[0] * x[12]))
        if not queries:
            return
        x, base, rots, indices, times = zip(*queries)
        mean, _, scale = self.predict(
            torch.tensor(x, dtype=torch.double), torch.tensor(base, dtype=torch.double)
        )
        for row, s, rot, i, t in zip(
            mean.tolist(), scale.tolist(), rots, indices, times
        ):
            pos = complex(*row[:2]) / rot
            vel = complex(*row[2:]) / rot
            if abs(vel) < 1e-6 or not all(map(isfinite, row + [s])):
                counts["invalid_predictions"] += 1
                continue
            yield dict(
                observed=False,
                after_index=i,
                time=t,
                gap_seconds=points[i + 1][0] - points[i][0],
                east_m=pos.real,
                north_m=pos.imag,
                east_mps=vel.real,
                north_mps=vel.imag,
                bearing_deg=degrees(atan2(vel.real, vel.imag)) % 360,
                heading_risk_deg=s,
            )


def main():
    torch.set_num_threads(1)
    predictor = Predictor()
    for part in ("train", "validation"):
        counts = Counter()
        target = OUT.parent / f"{part}_estimates.jsonl"
        tmp = target.with_suffix(".tmp")
        with tmp.open("w") as f:
            for index, (day, points) in enumerate(tracks(part)):
                rows = list(predictor.gaps(points, counts))
                counts["fixes"] += len(rows)
                f.write(
                    json.dumps(
                        dict(
                            day=day,
                            track_index=index,
                            model=predictor.name,
                            estimates=rows,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
        tmp.replace(target)
        print(part, dict(counts))


if __name__ == "__main__":
    main()
