from pathlib import Path

"""Run .venv/bin/python -m experiments.context.verify"""
from .train import datasets, OUT, base, K
import torch, json
from statistics import median

torch.set_num_threads(1)
sets, schema = datasets()
valid = sets["validation"]
x, b, r = base.tensors(valid, schema)
results = json.loads((OUT / "results.json").read_text())
scales = torch.tensor(results["scales"], dtype=torch.float64)
assert len(results["fits"]) == 2 * (K + 1)
assert results["counts"] == {key: len(rows) for key, rows in sets.items()}
assert {row["day"] for row in valid}.isdisjoint(row["day"] for row in sets["train"])
dates = sorted({row["day"] for row in valid})
out = {}
for key, rec in results["fits"].items():
    ck = torch.load(OUT / (key + ".pt"), map_location="cpu", weights_only=True)
    assert ck["schema"] == schema and ck["epoch"] == rec["epoch"]
    assert (
        ck["epoch"]
        == min(range(len(rec["history"])), key=lambda i: rec["history"][i][1]) + 1
    )
    k = int(key[1])
    assert ck["cols"] == list(range(6 + 6 * k))
    net = base.mlp(len(ck["cols"]))
    net.load_state_dict(ck["state"])
    net.eval()
    with torch.no_grad():
        p = net(x[:, ck["cols"]].float()) * ck["spread"] + ck["center"]
        if ck["arm"] == "residual":
            p += b.float()
    stats = {}
    for date in ["all"] + dates:
        ids = [i for i, row in enumerate(valid) if date == "all" or row["day"] == date]
        stats[date] = base.metrics(p[ids], (b + r)[ids], scales)
    assert abs(stats["all"]["loss"] - rec["loss"]) < 1e-5
    out[key] = stats
    print(
        key,
        "loss",
        *[round(v["loss"], 5) for v in stats.values()],
        "medians",
        *[
            round(stats["all"][q]["median"], 4)
            for q in ["position", "velocity", "speed", "heading"]
        ],
    )
(OUT / "verified.json").write_text(json.dumps(out, indent=2))
for k in range(1, K + 1):
    span = [
        row["features"][0] + row["features"][6 * k] + row["features"][6 * k + 3]
        for row in valid
    ]
    print(k, "median observation span", median(span))
template = Path(__file__).with_name("table.in")
if template.exists():
    (OUT / "table.html").write_text(
        template.read_text().replace("__RESULTS__", json.dumps(out))
    )
