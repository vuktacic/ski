"""Re-evaluate the saved checkpoint without training."""

from .train import OUT, ROOT, validation, tensors, metrics
from midpoint import mlp
import json, torch

torch.set_num_threads(1)
r = json.loads((OUT / "results.json").read_text())
f = r["fits"]["A_direct"]
ck = torch.load(OUT / "A_direct.pt", map_location="cpu", weights_only=True)
assert (
    ck["epoch"]
    == f["epoch"]
    == 1 + min(range(len(f["history"])), key=lambda i: f["history"][i][1])
)
assert len(f["history"]) == 100 or len(f["history"]) - ck["epoch"] == 15
assert ck["cols"] == list(range(6)) and ck["arm"] == "direct"
model = mlp(6)
model.load_state_dict(ck["state"])
model.eval()
rows, _ = validation(json.loads((ROOT / "split.json").read_text()))
x, b, res = tensors(rows, ck["schema"])
with torch.no_grad():
    pred = model(x[:, ck["cols"]].float()) * ck["spread"] + ck["center"]
truth = b + res
scores = metrics(pred, truth, ck["scales"])
assert abs(scores["loss"] - f["loss"]) < 1e-5
print("baseline", r["baseline"])
print("model", scores)
print(
    "epoch",
    ck["epoch"],
    len(f["history"]),
    "seconds",
    f["seconds"],
    "first/best/last",
    f["history"][0],
    f["history"][ck["epoch"] - 1],
    f["history"][-1],
)
days = {}
for d in sorted({p["day"] for p in rows}):
    mask = torch.tensor([p["day"] == d for p in rows])
    days[d] = [metrics(z[mask], truth[mask], ck["scales"])["loss"] for z in [b, pred]]
print(days)
(OUT / "by_day.json").write_text(json.dumps(days, indent=2))
