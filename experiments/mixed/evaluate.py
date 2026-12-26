"""Run .venv/bin/python -m experiments.mixed.evaluate"""

from .train import OUT, base, pool
from masking import tracks, COLUMNS, inputs
from midpoint import mlp
from sensor_audit import recordings
import torch, json


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    width = len(ck.get("cols", COLUMNS))
    model = mlp(width)
    model.load_state_dict(ck["state"])
    model.eval()

    def predict(x, b):
        if "cols" in ck:
            cols = ck["cols"]
            mu, sd = [
                torch.tensor(ck["schema"][key], dtype=torch.float64)[cols]
                for key in ("mean", "std")
            ]
        else:
            assert ck["columns"] == COLUMNS
            mu, sd = ck["mu"], ck["sd"]
        with torch.no_grad():
            z = ((x[:, :width] - mu) / sd).float()
            return b + model(z).double() * ck["spread"] + ck["center"]

    return ck, predict


def main():
    torch.set_num_threads(1)
    ck, new = load(OUT / "mixed.pt")
    older = [load(base.ROOT / "context" / f"k{k}_residual.pt")[1] for k in (0, 1)]
    results = {}
    for group in ["validation", "phone"]:
        if group == "validation":
            runs = list(tracks(group))
        else:
            runs = [
                (
                    name,
                    [
                        tuple(
                            p[k]
                            for k in [
                                "seconds_elapsed",
                                "latitude",
                                "longitude",
                                "altitude",
                                "bearing",
                                "speed",
                            ]
                        )
                        for p in s["LocationGps"]
                    ],
                )
                for name, s in recordings()
            ]
        results[group] = {}
        weighted = weight = 0
        for k, n in zip(ck["patterns"], ck["counts"]):
            x, b, r = pool(runs, k)
            if k[1] == 2:
                # Prior models saw virtually constant 2-second duration; show
                # unmodified predictions, including sensitivity to time jitter.
                guesses = [b] + [f(x, b) for f in older] + [new(x, b)]
                names = ["math", "endpoint", "old", "mixed"]
            else:
                guesses = [b, new(x, b)]
                names = ["math", "mixed"]
            scores = {
                name: base.metrics(p, b + r, ck["scales"])
                for name, p in zip(names, guesses)
            }
            scores["n"] = len(x)
            results[group]["".join(map(str, k))] = scores
            weighted += scores["mixed"]["loss"] * n * (k[1] - 1)
            weight += n * (k[1] - 1)
            if k[1:] == (2, 2) and k[0] <= 2 or k in [(1, 2, 1), (2, 2, 1), (2, 3, 2)]:
                print(
                    group,
                    k,
                    len(x),
                    *[round(scores[name]["loss"], 4) for name in names],
                )
        print("weighted", weighted / weight)
        if group == "validation":
            assert abs(weighted / weight - ck["history"][ck["epoch"] - 1][1]) < 1e-5
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
