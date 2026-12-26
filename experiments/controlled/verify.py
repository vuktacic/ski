from .polar import base, data, OUT, DEST, replace
from midpoint import mlp
import torch, json

original, schema, train, val, valid = data()
x, b, r = val
truth = b + r
polar = replace(valid, val)[1]
scales = base.training_scales(train[2])
records = json.loads((OUT / "results.json").read_text())
records["polar"] = json.loads((DEST / "results.json").read_text())["fit"]
summary = {}
for key, rec in records.items():
    folder, filename = (
        (DEST, "A_residual")
        if key == "polar"
        else (base.ROOT / "first" if key == "A_direct" else OUT, key)
    )
    ck = torch.load(folder / (filename + ".pt"), map_location="cpu", weights_only=True)
    assert (
        ck["epoch"]
        == rec["epoch"]
        == min(range(len(rec["history"])), key=lambda i: rec["history"][i][1]) + 1
    )
    assert ck["cols"] == [
        schema["columns"].index(c) for c in schema["variants"][ck["variant"]]
    ]
    net = mlp(len(ck["cols"]))
    net.load_state_dict(ck["state"])
    net.eval()
    with torch.no_grad():
        p = net(x[:, ck["cols"]].float()) * ck["spread"] + ck["center"]
        if ck["arm"] == "residual":
            p += (polar if key == "polar" else b).float()
    metrics = base.metrics(p, truth, scales)
    assert abs(metrics["loss"] - rec["loss"]) < 1e-5
    days = {}
    for day in sorted(set(q["day"] for q in valid)):
        mask = torch.tensor([q["day"] == day for q in valid])
        days[day] = base.metrics(p[mask], truth[mask], scales)
    summary[key] = dict(
        metrics=metrics, days=days, best=ck["epoch"], epochs=len(rec["history"])
    )
    print(
        key,
        ck["epoch"],
        len(rec["history"]),
        round(metrics["loss"], 5),
        *[
            round(metrics[q]["median"], 5)
            for q in ["position", "velocity", "speed", "heading"]
        ],
        [round(d["loss"], 4) for d in days.values()],
    )
(OUT / "verified.json").write_text(json.dumps(summary, indent=2))
