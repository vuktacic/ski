from local_paths import ARCHIVED_SOURCE
from pathlib import Path

"""Check all checkpoints against the frozen validation set and report day breakdowns."""
from .train import ROOT, OUT, validation, tensors, metrics, mlp, torch, json, sha256


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    results = json.loads((OUT / "results.json").read_text())
    for name, digest in results["hashes"].items():
        paths = (
            [Path(__file__).parent / name, ARCHIVED_SOURCE / "experiment" / name]
            if name == "train.py"
            else [ROOT / name]
        )
        assert any(
            p.is_file() and sha256(p.read_bytes()).hexdigest() == digest for p in paths
        )
    schema = json.loads((ROOT / "schema.json").read_text())
    rows, _ = validation(json.loads((ROOT / "split.json").read_text()))
    assert (
        sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        == results["validation_sha256"]
    )
    assert len(set((r["session"], r["run"], r["index"]) for r in rows)) == len(rows)
    x, b, r = tensors(rows, schema)
    truth = b + r
    scales = torch.tensor(results["scales"], dtype=torch.float64)
    assert metrics(b, truth, scales) == results["baseline"]
    predictions = {"baseline": b}
    assert len(results["fits"]) == 12
    for key, record in results["fits"].items():
        ck = torch.load(OUT / f"{key}.pt", weights_only=True)
        assert key == ck["variant"] + "_" + ck["arm"] and ck["schema"] == schema
        assert torch.equal(ck["scales"], scales)
        history = record["history"]
        assert len(history) == 100
        assert (
            ck["epoch"]
            == record["epoch"]
            == 1 + min(range(100), key=lambda i: history[i][1])
        )
        cols = [schema["columns"].index(k) for k in schema["variants"][ck["variant"]]]
        assert cols == ck["cols"]
        model = mlp(len(cols)).cuda().eval()
        model.load_state_dict(ck["state"])
        with torch.no_grad():
            pred = (
                model(x[:, cols].float().cuda()) * ck["spread"].cuda()
                + ck["center"].cuda()
            )
            if ck["arm"] == "residual":
                pred += b.float().cuda()
        predictions[key] = pred.cpu()
        for k, value in metrics(pred.cpu(), truth, scales).items():
            assert value == record[k], (key, k)
    by_day = {}
    for day in sorted({r["day"] for r in rows}):
        mask = torch.tensor([r["day"] == day for r in rows])
        by_day[day] = {
            key: metrics(p[mask], truth[mask], scales) for key, p in predictions.items()
        }
    (OUT / "days.json").write_text(json.dumps(by_day, indent=2, allow_nan=False))
    print(
        "Verified all checkpoints and metrics on",
        len(rows),
        "unique validation windows.",
    )


if __name__ == "__main__":
    main()
