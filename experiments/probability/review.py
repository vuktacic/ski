"""Recompute joint validation metrics from CPU checkpoints without using test days."""

from .train import OUT, CONFIGS, torch, model, factor, json, save
from ..grid.train import pool, tracks
from statistics import mean

torch.set_num_threads(1)
progress = json.loads((OUT / "progress.json").read_text())
names = [
    f"{a}{d}x{w}_{k}_{s}"
    for a, d, w in CONFIGS
    for k in ("diag", "full")
    for s in range(2026, 2029)
]
assert set(names) == set(progress) == {p.stem for p in OUT.glob("*.pt")}
import sys

expanded = "--all" in sys.argv
folders = {n: OUT for n in names}
if expanded:
    from .expand import DEST, ALL, EXTRA, jobs, original_state

    assert original_state() == json.loads((DEST / "original_hashes.json").read_text())
    extra = json.loads((DEST / "progress.json").read_text())
    assert set(extra) == set(jobs(EXTRA)) == {p.stem for p in DEST.glob("*.pt")}
    folders.update(dict.fromkeys(extra, DEST))
    progress.update(extra)
    CONFIGS = ALL
    names = list(jobs(ALL))
    assert len(names) == 216 and set(names) == set(progress)
runs = list(tracks("validation"))
scores = {}
for name in names:
    ck = torch.load(
        folders[name] / (name + ".pt"), map_location="cpu", weights_only=True
    )
    r = json.loads((folders[name] / (name + ".json")).read_text())
    if not scores:
        blocks = [pool(runs, k) for k in ck["patterns"]]
        x, b, y = [torch.cat(z) for z in zip(*blocks)]
        weights = torch.cat(
            [
                torch.full(
                    (len(block[0]),), n * (k[1] - 1) / len(block[0]), dtype=torch.double
                )
                for block, n, k in zip(blocks, ck["counts"], ck["patterns"])
            ]
        )
        weights /= weights.sum()
        angle = torch.atan2(x[:, 5], x[:, 4]).rad2deg()
    d = len(ck["columns"])
    net = model(d, ck["width"], ck["depth"], ck["kind"])
    net.load_state_dict(ck["state"])
    with torch.no_grad():
        raw = net(((x[:, :d] - ck["mu"]) / ck["sd"]).float()).double()
    dist = torch.distributions.MultivariateNormal(
        raw[:, :4] * ck["spread"] + ck["center"],
        scale_tril=factor(raw) * ck["spread"][:, None],
    )
    loss = -dist.log_prob(y)
    assert (
        abs(float(weights @ loss) - progress[name]) < 1e-4
        and r["nll"] == progress[name]
    )
    assert (
        ck["epoch"]
        == r["epoch"]
        == 1 + min(range(len(r["history"])), key=lambda i: r["history"][i][1])
    )
    z = torch.linalg.solve_triangular(
        dist.scale_tril, (y - dist.mean).unsqueeze(2), upper=False
    ).squeeze(2)
    sq = z.square().sum(1)
    groups = {}
    for k, g in [
        ("all", weights > 0),
        ("left30", angle >= 30),
        ("right30", angle <= -30),
        ("under10", angle.abs() < 10),
        ("10to30", (angle.abs() >= 10) & (angle.abs() < 30)),
    ]:
        w = weights[g] / weights[g].sum()
        groups[k] = dict(
            joint95=float(w @ (sq[g] <= 9.487729).double()),
            joint50=float(w @ (sq[g] <= 3.356694).double()),
            nll=float(w @ loss[g]),
        )
    scores[name] = groups
save(OUT.parent / ("joint_all.json" if expanded else "joint.json"), scores)
print("Verified", len(scores), "checkpoints")
for a, d, w in CONFIGS:
    for k in ["diag", "full"]:
        label = f"{a}{d}x{w}_{k}"
        ns = [n for n in names if n.startswith(label + "_")]
        rs = [json.loads((folders[n] / (n + ".json")).read_text()) for n in ns]
        print(
            label,
            *[
                round(mean(scores[n]["all"][m] for n in ns), 4)
                for m in ("nll", "joint50", "joint95")
            ],
            *[
                round(mean(r[m]["median"] for r in rs), 4)
                for m in ("position", "velocity", "speed", "heading")
            ],
        )
        if label == "A3x128_full" or label == "B3x128_full":
            print(
                [
                    round(
                        mean(r["calibration"]["all"]["coverage_95"][i] for r in rs), 4
                    )
                    for i in range(4)
                ]
            )
for k in scores[names[0]]:
    print(
        k,
        [
            (
                kind,
                *(
                    round(mean(g[k][v] for n, g in scores.items() if kind in n), 4)
                    for v in ["nll", "joint50", "joint95"]
                ),
            )
            for kind in ["diag", "full"]
        ],
    )
