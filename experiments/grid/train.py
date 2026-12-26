"""Run .venv/bin/python -m experiments.grid.train"""

from ..first import train as base
from masking import tracks, patterns, supported, examples, COLUMNS
from midpoint import mlp, objective
import torch, json, statistics, time, hashlib
from pathlib import Path
from itertools import product

OUT = Path("internal-docs/reconstruction/grid")
SEEDS = range(2026, 2031)
NAMES = COLUMNS + ["dz", "descent_angle"]


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def pool(runs, k):
    rows = [r for _, p in runs for r in examples(p, k, terrain=True)]
    return tuple(torch.tensor(col, dtype=torch.float64) for col in zip(*rows))


def stats(z, w):
    mu = (z * w[:, None]).sum(0)
    return mu, ((z - mu).square() * w[:, None]).sum(0).sqrt().clamp_min(1e-8)


def evaluate(pred, truth, scales, parts, quotas):
    start = 0
    by = {}
    for k, block in parts.items():
        stop = start + len(block[0])
        m = base.metrics(pred[start:stop], truth[start:stop], scales)
        by["".join(map(str, k))] = dict(n=stop - start, **m)
        start = stop
    weights = torch.cat(
        [
            torch.full((len(row[0]),), q / len(row[0]), dtype=torch.double)
            for row, q in zip(parts.values(), quotas)
        ]
    ) / sum(quotas)

    def quantiles(e):
        v, ids = e.sort()
        c = weights[ids].cumsum(0)
        return dict(
            median=v[torch.searchsorted(c, 0.5)].item(),
            p90=v[torch.searchsorted(c, 0.9)].item(),
            rms=(weights * e.square()).sum().sqrt().item(),
        )

    u, v = pred[:, 2:], truth[:, 2:]
    heading = torch.atan2(
        (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).abs(), (u * v).sum(1)
    ).rad2deg()
    loss = (((pred - truth) / scales).square().sum(1) * weights).sum().item() / 2
    return dict(
        loss=loss,
        position=quantiles((pred - truth)[:, :2].norm(dim=1)),
        velocity=quantiles((u - v).norm(dim=1)),
        speed=quantiles((u.norm(dim=1) - v.norm(dim=1)).abs()),
        heading=quantiles(heading),
        patterns=by,
    )


class Grid:
    def __init__(self):
        tr = list(tracks("train"))
        va = list(tracks("validation"))
        assert not {d for d, _ in tr} & {d for d, _ in va}
        freq = patterns(tr)
        self.keys = sorted(k for k in freq if supported(k))
        self.counts = [freq[k] for k in self.keys]
        self.q = [freq[k] * (k[1] - 1) for k in self.keys]
        parts = [pool(tr, k) for k in self.keys]
        self.val = {k: pool(va, k) for k in self.keys}
        self.lengths = [len(z[0]) for z in parts]
        assert all(n >= q for n, q in zip(self.lengths, self.q))

        def weights(sizes):
            return torch.cat(
                [
                    torch.full((n,), q / n, dtype=torch.double)
                    for n, q in zip(sizes, self.q)
                ]
            ) / sum(self.q)

        w = weights(self.lengths)
        self.vw = weights([len(p[0]) for p in self.val.values()]).float().cuda()
        x, _, y = [torch.cat(z) for z in zip(*parts)]
        vx, self.b, vy = [torch.cat(z) for z in zip(*self.val.values())]
        self.truth = self.b + vy
        mu, sd = stats(x, w)
        c, s = stats(y, w)
        self.scales = torch.tensor(
            json.loads((base.ROOT / "first/results.json").read_text())["scales"]
        )
        self.info = dict(
            patterns=self.keys,
            counts=self.counts,
            center=c,
            spread=s,
            scales=self.scales,
        )
        self.mu, self.sd = mu, sd
        self.x, self.y, self.vx, self.vy, self.c, self.s, self.scale = [
            z.float().cuda()
            for z in [(x - mu) / sd, y, (vx - mu) / sd, vy, c, s, self.scales]
        ]
        self.seed = None

    def orders(self, seed):
        if self.seed == seed:
            return self.orders_gpu
        rng = torch.Generator().manual_seed(seed)
        orders = []
        for _ in range(100):
            batches = []
            offset = 0
            for k, n, count in zip(self.keys, self.lengths, self.counts):
                m = k[1] - 1
                ids = torch.randperm(n // m, generator=rng)[:count]
                batches.append(offset + (ids[:, None] * m + torch.arange(m)).flatten())
                offset += n
            orders.append(
                torch.cat(batches)[torch.randperm(sum(self.q), generator=rng)]
            )
        self.orders_gpu = torch.stack(orders).cuda()
        self.seed = seed
        return self.orders_gpu

    def fit(self, config, seed):
        variant, depth, width = config
        name = f"{variant}{depth}x{width}_{seed}"
        report = OUT / (name + ".json")
        if report.exists():
            assert (OUT / (name + ".pt")).exists()
            return json.loads(report.read_text())
        d = 13 + "ABC".index(variant)
        orders = self.orders(seed)
        torch.manual_seed(seed)
        start = time.perf_counter()
        net = mlp(d, width, depth).cuda()
        opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
        history = []
        best = float("inf")
        x = self.x[:, :d].contiguous()
        vx = self.vx[:, :d].contiguous()
        for epoch, order in enumerate(orders, 1):
            total = torch.zeros((), device="cuda")
            for ids in order.split(256):
                opt.zero_grad(set_to_none=True)
                loss = objective(net(x[ids]) * self.s + self.c, self.y[ids], self.scale)
                loss.backward()
                opt.step()
                total += loss.detach() * len(ids)
            with torch.no_grad():
                pred = net(vx) * self.s + self.c
                score = (
                    (((pred - self.vy) / self.scale).square().sum(1) * self.vw).sum()
                    / 2
                ).item()
                history.append([total.item() / len(order), score])
                if score < best:
                    best = score
                    chosen = epoch
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                    selected = pred
            if epoch - chosen >= 15:
                break
        seconds = time.perf_counter() - start
        metrics = evaluate(
            self.b + selected.double().cpu(), self.truth, self.scales, self.val, self.q
        )
        assert abs(metrics["loss"] - best) < 1e-5
        ck = dict(
            **self.info,
            columns=NAMES[:d],
            mu=self.mu[:d],
            sd=self.sd[:d],
            width=width,
            depth=depth,
            seed=seed,
            epoch=chosen,
            state={k: v.cpu() for k, v in state.items()},
        )
        torch.save(ck, OUT / (name + ".pt"))
        rec = dict(
            name=name,
            config=config,
            seed=seed,
            parameters=sum(p.numel() for p in net.parameters()),
            epoch=chosen,
            seconds=seconds,
            history=history,
            **metrics,
        )
        save(report, rec)
        print(name, round(metrics["loss"], 6), chosen, round(seconds, 2), flush=True)
        return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    grid = Grid()
    first = [
        grid.fit(c, SEEDS[0]) for c in product("ABC", (1, 2, 3), (16, 32, 64, 128))
    ]
    top = sorted(first, key=lambda r: (r["loss"], r["parameters"], r["name"]))[:3]
    repeats = [[grid.fit(r["config"], s) for r in top] for s in SEEDS[1:]]
    summary = []
    for group in zip(top, *repeats):
        losses = [r["loss"] for r in group]
        mid = sorted(group, key=lambda r: r["loss"])[2]
        summary.append(
            dict(
                mean=statistics.mean(losses),
                std=statistics.stdev(losses),
                parameters=mid["parameters"],
                chosen=mid["name"],
                losses=losses,
            )
        )
    summary.sort(key=lambda r: (r["mean"], r["parameters"], r["chosen"]))
    winner = summary[0]["chosen"]
    save(
        OUT / "selection.json",
        dict(
            finalists=summary,
            winner=winner,
            sha256=hashlib.sha256((OUT / (winner + ".pt")).read_bytes()).hexdigest(),
        ),
    )
    print("Locked", winner, flush=True)


if __name__ == "__main__":
    main()
