"""Independently reload each fit on CPU. No test access."""

from .train import OUT, NAMES, SEEDS, pool, tracks, mlp, torch, json, save, hashlib
from masking import load_reconstructor
from itertools import product
import statistics


def predict(ck, x, b):
    d = len(ck["columns"])
    assert ck["columns"] == NAMES[:d]
    net = mlp(d, ck["width"], ck["depth"])
    net.load_state_dict(ck["state"], strict=True)
    net.eval()
    with torch.no_grad():
        y = net(((x[:, :d] - ck["mu"]) / ck["sd"]).float())
        return b + y.double() * ck["spread"] + ck["center"]


def verify():
    torch.set_num_threads(1)
    selection = json.loads((OUT / "selection.json").read_text())
    records = [json.loads(f.read_text()) for f in sorted(OUT.glob("[ABC]*x*_*.json"))]
    assert len(records) == 48
    init = [r for r in records if r["seed"] == SEEDS[0]]
    assert {tuple(r["config"]) for r in init} == set(
        product("ABC", [1, 2, 3], [16, 32, 64, 128])
    )
    top = sorted(init, key=lambda r: (r["loss"], r["parameters"], r["name"]))[:3]
    rankings = []
    for first in top:
        group = [r for r in records if r["config"] == first["config"]]
        assert sorted(r["seed"] for r in group) == list(SEEDS)
        rankings.append(
            (
                statistics.mean(r["loss"] for r in group),
                first["parameters"],
                sorted(group, key=lambda r: r["loss"])[2]["name"],
            )
        )
    assert min(rankings)[2] == selection["winner"]
    assert (
        hashlib.sha256((OUT / (selection["winner"] + ".pt")).read_bytes()).hexdigest()
        == selection["sha256"]
    )
    valid = list(tracks("validation"))
    ref = torch.load(
        OUT / (selection["winner"] + ".pt"), weights_only=True, map_location="cpu"
    )
    blocks = {k: pool(valid, k) for k in ref["patterns"]}
    x, b, r = [torch.cat(col) for col in zip(*blocks.values())]
    quotas = [n * (k[1] - 1) for k, n in zip(ref["patterns"], ref["counts"])]
    for record in records:
        ck = torch.load(
            OUT / (record["name"] + ".pt"), weights_only=True, map_location="cpu"
        )
        assert ck["seed"] == record["seed"] and ck["epoch"] == record["epoch"]
        assert (
            ck["epoch"]
            == min(range(len(record["history"])), key=lambda i: record["history"][i][1])
            + 1
        )
        assert ck["patterns"] == ref["patterns"] and ck["counts"] == ref["counts"]
        assert torch.equal(ck["scales"], ref["scales"])
        p = predict(ck, x, b)
        loss = ((p - b - r) / ref["scales"]).square().sum(1) / 2
        values = loss.split([len(a[0]) for a in blocks.values()])
        for k, v in zip(blocks, values):
            assert (
                abs(v.mean().item() - record["patterns"]["".join(map(str, k))]["loss"])
                < 1e-4
            )
        avg = sum(n * v.mean().item() for n, v in zip(quotas, values)) / sum(quotas)
        assert abs(avg - record["loss"]) < 1e-5
    print("All", len(records), "verified. Selected", selection["winner"])
    # Exercise the public reconstruction API on real retained fixes.
    from masking import examples, inputs, observed, usable

    model = load_reconstructor(OUT / (selection["winner"] + ".pt"))
    for k in [(1, 2, 1), (2, 2, 2), (2, 3, 2)]:
        a, g, n = k
        for _, points in valid:
            found = False
            for i in range(len(points) - sum(k)):
                four = [points[i + j] for j in (0, a, a + g, a + g + n)]
                if observed(four) != k or not usable(four):
                    continue
                estimates = model(four)
                assert len(estimates) == g - 1
                for j, out in enumerate(estimates, 1):
                    f, base, rot = inputs(four, j)
                    from masking import terrain_features

                    f += terrain_features(four, f)
                    expected = predict(
                        ref,
                        torch.tensor([f], dtype=torch.double),
                        torch.tensor([base], dtype=torch.double),
                    )[0]
                    pos = complex(out["east_m"], out["north_m"]) * rot
                    vel = complex(out["east_mps"], out["north_mps"]) * rot
                    torch.testing.assert_close(
                        expected,
                        torch.tensor(
                            [pos.real, pos.imag, vel.real, vel.imag], dtype=torch.double
                        ),
                    )
                found = True
                break
            if found:
                break
        assert found
    save(
        OUT / "verified.json",
        dict(
            winner=selection["winner"],
            sha256=selection["sha256"],
            checkpoints=len(records),
        ),
    )
    print("Reconstruction API passed")


if __name__ == "__main__":
    verify()
