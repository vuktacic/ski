"""Run from repository root with python -m experiments.experiment.train."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree
from zipfile import ZipFile

import torch
from features import ROOT, make_row, flags
from reconstruct import archives, runs, windows
from midpoint import mlp, objective, training_scales

OUT = ROOT / "experiment"
SEED = 42


def validation(split):
    rows, counts = [], Counter()
    for path in archives():
        with ZipFile(path) as export:
            for name in sorted(export.namelist()):
                if not name.endswith(".slopes"):
                    continue
                with ZipFile(BytesIO(export.read(name))) as activity:
                    meta = ElementTree.fromstring(activity.read("Metadata.xml"))
                    day = meta.get("start")[:10]
                    if split[day] != "validation":
                        continue
                    gps = [
                        tuple(map(float, line.split(b",")))
                        for line in activity.read("GPS.csv").splitlines()
                    ]
                for run, (_, points) in enumerate(runs(meta, gps)):
                    for i, _ in windows(points, 2):
                        row = make_row(points, i)
                        if not row:
                            counts["missing_context"] += 1
                        elif flags(points[i - 1 : i + 4]):
                            counts["flagged"] += 1
                        else:
                            counts[day] += 1
                            rows.append(
                                dict(
                                    day=day,
                                    session=meta.get("identifier"),
                                    run=run,
                                    index=i,
                                    **row,
                                )
                            )
    return rows, counts


def tensors(rows, schema):
    def column(key):
        return torch.tensor([r[key] for r in rows], dtype=torch.float64)

    x = (
        column("features") - torch.tensor(schema["mean"], dtype=torch.float64)
    ) / torch.tensor(schema["std"], dtype=torch.float64)
    return x, column("baseline"), column("residual")


def metrics(pred, truth, scales):
    p, t = pred.double().cpu(), truth.double().cpu()
    u, v = p[:, 2:], t[:, 2:]
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    heading = torch.atan2(cross.abs(), (u * v).sum(1)).rad2deg()
    assert (u.norm(dim=1) > 1e-8).all()
    result = dict(loss=objective(p, t, scales.double().cpu()).item())
    for key, err in dict(
        position=(p - t)[:, :2].norm(dim=1),
        velocity=(u - v).norm(dim=1),
        speed=(u.norm(dim=1) - v.norm(dim=1)).abs(),
        heading=heading,
    ).items():
        result[key] = dict(
            median=err.quantile(0.5).item(),
            p90=err.quantile(0.9).item(),
            rms=err.square().mean().sqrt().item(),
            mean=err.mean().item(),
        )
    return result


def fit(train, val, schema, variant, arm, scales):
    start = perf_counter()
    torch.manual_seed(SEED)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    cols = [schema["columns"].index(k) for k in schema["variants"][variant]]
    x, b, r = train
    vx, vb, vr = val
    target = b + r if arm == "direct" else r
    center = target.mean(0)
    spread = target.std(0, correction=0).clamp_min(1e-8)
    x, vx, target, center, spread, s, vb32, vy = [
        a.float().cuda()
        for a in (x[:, cols], vx[:, cols], target, center, spread, scales, vb, vb + vr)
    ]
    model = mlp(len(cols)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)
    history = []
    best = float("inf")
    for epoch in range(1, 101):
        model.train()
        total = torch.zeros((), device="cuda")
        for ids in torch.randperm(len(x), device="cuda", generator=generator).split(
            256
        ):
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x[ids]) * spread + center, target[ids], s)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
        model.eval()
        with torch.no_grad():
            pred = model(vx) * spread + center
            if arm == "residual":
                pred += vb32
            score = objective(pred, vy, s).item()
            history.append([total.item() / len(x), score])
            if score < best:
                best = score
                checkpoint = dict(
                    epoch=epoch,
                    variant=variant,
                    arm=arm,
                    schema=schema,
                    cols=cols,
                    center=center.cpu(),
                    spread=spread.cpu(),
                    scales=scales,
                    state={k: v.cpu() for k, v in model.state_dict().items()},
                )
                selected = pred.cpu()
    torch.save(checkpoint, OUT / f"{variant}_{arm}.pt")
    return dict(
        epoch=checkpoint["epoch"],
        seconds=perf_counter() - start,
        history=history,
        **metrics(selected, vb + vr, scales),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    split = json.loads((ROOT / "split.json").read_text())
    assert [split[k] for k in sorted(split)] == ["train"] * 14 + ["validation"] * 3 + [
        "test"
    ] * 3
    schema = json.loads((ROOT / "schema.json").read_text())
    rows = [
        json.loads(line) for line in (ROOT / "midpoints.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 12491 and all(split[r["day"]] == "train" for r in rows)
    train = tensors(rows, schema)
    assert train[0].mean(0).abs().max() < 1e-9
    assert (train[0].std(0, correction=0) - 1).abs().max() < 1e-9
    valid, counts = validation(split)
    assert {r["day"] for r in valid} == {k for k in split if split[k] == "validation"}
    val = tensors(valid, schema)
    scales = training_scales(train[2])
    result = dict(
        seed=SEED,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        train=len(rows),
        validation=len(valid),
        counts=counts,
        scales=scales.tolist(),
        baseline=metrics(val[1], val[1] + val[2], scales),
        hashes={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [
                ROOT / "split.json",
                ROOT / "schema.json",
                ROOT / "midpoints.jsonl",
                Path(__file__),
            ]
        },
        validation_sha256=sha256(
            json.dumps(valid, sort_keys=True).encode()
        ).hexdigest(),
        fits={},
    )
    print(result, flush=True)
    for variant in schema["variants"]:
        for arm in ("direct", "residual"):
            key = f"{variant}_{arm}"
            record = fit(train, val, schema, variant, arm, scales)
            result["fits"][key] = record
            result["elapsed"] = perf_counter() - start
            (OUT / "results.json").write_text(
                json.dumps(result, indent=2, allow_nan=False)
            )
            print(key, record["epoch"], record["loss"], record["seconds"], flush=True)


if __name__ == "__main__":
    main()
