"""One held-out evaluation only after the winner and validation scores are verified."""

from .train import OUT, base, torch, json, hashlib, evaluate, pool, save
from .verify import predict
from reconstruct import polar_velocity
from masking import tracks


def load_test():
    split = json.loads((base.ROOT / "split.json").read_text())
    assert [split[d] for d in sorted(split)] == ["train"] * 14 + ["validation"] * 3 + [
        "test"
    ] * 3
    for path in base.archives():
        with base.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".slopes"):
                    continue
                with base.ZipFile(base.BytesIO(z.read(name))) as act:
                    m = base.ElementTree.fromstring(act.read("Metadata.xml"))
                    day = m.get("start")[:10]
                    if split[day] != "test":
                        continue
                    gps = [
                        tuple(map(float, line.split(b",")))
                        for line in act.read("GPS.csv").splitlines()
                    ]
                for _, points in base.runs(m, gps):
                    yield day, points


def score(runs, ck):
    parts = {k: pool(runs, k) for k in ck["patterns"]}
    quotas = [n * (k[1] - 1) for k, n in zip(ck["patterns"], ck["counts"])]
    x, b, r = [torch.cat(col) for col in zip(*parts.values())]
    polar = b.clone()
    vel = [polar_velocity(row[3], complex(*row[4:6]), row[12]) for row in x.tolist()]
    polar[:, 2:] = torch.tensor([[v.real, v.imag] for v in vel], dtype=torch.double)
    pred = predict(ck, x, b)
    return {
        key: evaluate(data, b + r, ck["scales"], parts, quotas)
        for key, data in [("Cartesian", b), ("Polar", polar), ("Network", pred)]
    }


def main():
    torch.set_num_threads(1)
    locked = json.loads((OUT / "verified.json").read_text())
    assert locked["checkpoints"] == 48
    path = OUT / (locked["winner"] + ".pt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == locked["sha256"]
    ck = torch.load(path, weights_only=True, map_location="cpu")
    test = list(load_test())
    days = sorted({d for d, _ in test})
    assert len(days) == 3
    result = {"selection": locked, "pooled": score(test, ck), "days": {}}
    for d in days:
        result["days"][d] = score([r for r in test if r[0] == d], ck)
    save(OUT / "test.json", result)
    for name, s in result["pooled"].items():
        print(
            name,
            s["loss"],
            *[
                round(s[k]["median"], 4)
                for k in ("position", "velocity", "heading", "speed")
            ],
        )
    for d, values in result["days"].items():
        print(d, {k: round(v["loss"], 4) for k, v in values.items()})


if __name__ == "__main__":
    if (OUT / "test.json").exists():
        raise FileExistsError("Already scored")
    main()
