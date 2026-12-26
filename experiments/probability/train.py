"""Paired diagonal/full Gaussian fits. Run as a module from the project root."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import math, time, json
from pathlib import Path
from ..grid.train import Grid, NAMES, evaluate, save, torch, mlp

OUT = Path("internal-docs/reconstruction/probability") / "runs"
OUT.mkdir(parents=True, exist_ok=True)
CONFIGS = [("A", 3, 64), ("C", 3, 64), ("B", 2, 128), ("B", 3, 128), ("A", 3, 128)]
FLOOR = 0.001


def factor(raw):
    diag = torch.nn.functional.softplus(raw[:, 4:8]) + FLOOR
    if raw.size(1) == 8:
        return torch.diag_embed(diag)
    a, b, c, d = diag.unbind(1)
    e, f, g, h, i, j = raw[:, 8:].unbind(1)
    z = torch.zeros_like(a)
    return torch.stack([a, z, z, z, e, b, z, z, f, g, c, z, h, i, j, d], 1).reshape(
        -1, 4, 4
    )


def nll(raw, y):
    L = factor(raw)
    delta = y - raw[:, :4]
    if raw.size(1) == 8:
        z = delta / L.diagonal(dim1=1, dim2=2)
    else:
        z = torch.linalg.solve_triangular(L, delta.unsqueeze(-1), upper=False).squeeze(
            -1
        )
    return (
        0.5 * z.square().sum(1)
        + L.diagonal(dim1=1, dim2=2).log().sum(1)
        + 2 * math.log(2 * math.pi)
    )


def check():
    torch.manual_seed(1)
    for device in ("cpu", "cuda"):
        for d in (8, 14):
            raw = (
                torch.randn(128, d, device=device, dtype=torch.double) * 0.3
            ).requires_grad_()
            y = torch.randn_like(raw[:, :4])
            expected = -torch.distributions.MultivariateNormal(
                raw[:, :4], scale_tril=factor(raw)
            ).log_prob(y)
            got = nll(raw, y)
            torch.testing.assert_close(got, expected)
            grad = lambda x: torch.autograd.grad(x.sum(), raw)[0]
            torch.testing.assert_close(grad(got), grad(expected))
        torch.testing.assert_close(
            nll(raw[:, :8], y),
            nll(torch.cat([raw[:, :8], torch.zeros_like(raw[:, 8:])], 1), y),
        )
    print("CPU and CUDA loss, gradients and diagonal equivalence passed", flush=True)


def model(d, width, depth, kind):
    net = mlp(d, width, depth)
    head = torch.nn.Linear(width, 8 if kind == "diag" else 14)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[4:8].fill_(math.log(math.expm1(1 - FLOOR)))
        head.weight[:4].copy_(net[-1].weight)
        head.bias[:4].copy_(net[-1].bias)
    net[-1] = head
    return net


def calibration(raw, target, spread, angle, w):
    std = factor(raw).norm(dim=2) * spread
    err = (target - raw[:, :4]) * spread
    out = {}
    for key, mask in [
        ("all", w > 0),
        ("left30", angle >= 30),
        ("right30", angle <= -30),
        ("under10", angle.abs() < 10),
        ("10to30", (angle.abs() >= 10) & (angle.abs() < 30)),
    ]:
        weights = w[mask, None] / w[mask].sum()

        def mean(x):
            return (weights * x[mask]).sum(0).tolist()

        out[key] = {
            "coverage_1sd": mean(err.abs() <= std),
            "coverage_95": mean(err.abs() <= 1.959964 * std),
            "width_95": mean(3.919928 * std),
            "rmse": [math.sqrt(x) for x in mean(err.square())],
        }
    return out


def fit(grid, config, seed, kind):
    variant, depth, width = config
    d = 13 + "ABC".index(variant)
    name = f"{variant}{depth}x{width}_{kind}_{seed}"
    path = OUT / (name + ".json")
    pt = path.with_suffix(".pt")
    if path.exists() and pt.exists():
        return json.loads(path.read_text())
    orders = grid.orders(seed)
    torch.manual_seed(seed)
    net = model(d, width, depth, kind).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
    x, vx = grid.x[:, :d].contiguous(), grid.vx[:, :d].contiguous()
    y, vy = [(v - grid.c) / grid.s for v in (grid.y, grid.vy)]
    offset = grid.s.log().sum().item()
    history = []
    best = math.inf
    start = time.perf_counter()
    for epoch, order in enumerate(orders, 1):
        total = torch.zeros((), device="cuda")
        for ids in order.split(256):
            opt.zero_grad(set_to_none=True)
            loss = nll(net(x[ids]), y[ids]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            total += loss.detach() * len(ids)
        with torch.no_grad():
            score = (nll(net(vx), vy) * grid.vw).sum().item() + offset
            train = total.item() / len(order) + offset
            if not (math.isfinite(train) and math.isfinite(score)):
                raise ValueError((name, epoch, train, score))
            history.append([train, score])
            if score < best:
                best, chosen = score, epoch
                state = {k: v.clone() for k, v in net.state_dict().items()}
            if epoch - chosen >= 15:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        raw = net(vx).cpu().double()
    s = grid.info["spread"]
    pred = grid.b + raw[:, :4] * s + grid.info["center"]
    metrics = evaluate(pred, grid.truth, grid.scales, grid.val, grid.q)
    features = torch.cat([v[0] for v in grid.val.values()])
    angle = torch.atan2(features[:, 5], features[:, 4]).rad2deg()
    target = (grid.truth - grid.b - grid.info["center"]) / s
    w = grid.vw.cpu().double()
    val = (nll(raw, target) * w).sum().item() + s.log().sum().item()
    assert abs(val - best) < 1e-4
    cal = calibration(raw, target, s, angle, w)
    ck = dict(
        **grid.info,
        state={k: v.cpu() for k, v in state.items()},
        columns=NAMES[:d],
        mu=grid.mu[:d],
        sd=grid.sd[:d],
        depth=depth,
        width=width,
        kind=kind,
        seed=seed,
        epoch=chosen,
        floor=FLOOR,
    )
    torch.save(ck, pt.with_suffix(".tmppt"))
    pt.with_suffix(".tmppt").replace(pt)
    rec = dict(
        name=name,
        config=config,
        kind=kind,
        seed=seed,
        epoch=chosen,
        nll=val,
        history=history,
        seconds=time.perf_counter() - start,
        calibration=cal,
        **metrics,
    )
    save(path, rec)
    print(name, "validation NLL", round(val, 5), "epoch", chosen, flush=True)
    return rec


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(torch.cuda.get_device_name(), flush=True)
    check()
    OUT.mkdir(exist_ok=True)
    grid = Grid()
    scores = {}
    for seed in (2026, 2027, 2028):
        for config in CONFIGS:
            for kind in ("diag", "full"):
                rec = fit(grid, config, seed, kind)
                scores[rec["name"]] = rec["nll"]
                save(OUT / "progress.json", scores)
                print(len(scores), "/ 30 complete", flush=True)


if __name__ == "__main__":
    main()
