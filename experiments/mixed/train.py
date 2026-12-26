"""Run .venv/bin/python -m experiments.mixed.train"""

from ..first import train as base
from masking import tracks, patterns, supported, examples, COLUMNS
from midpoint import mlp, objective
import torch, json
from pathlib import Path

OUT = Path("internal-docs/reconstruction/mixed")


def pool(runs, key):
    rows = [r for _, p in runs for r in examples(p, key)]
    return tuple(torch.tensor(z, dtype=torch.float64) for z in zip(*rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(base.SEED)
    rng = torch.Generator().manual_seed(base.SEED)
    tr = list(tracks("train"))
    va = list(tracks("validation"))
    assert not {d for d, _ in tr} & {d for d, _ in va}
    freq = patterns(tr)
    keys = sorted(k for k in freq if supported(k))
    parts = []
    validation = []
    weights = []
    quotas = []
    for k in keys:
        train = pool(tr, k)
        val = pool(va, k)
        quota = freq[k] * (k[1] - 1)
        assert len(train[0]) >= quota
        parts.append(train)
        validation.append(val)
        weights.append(
            torch.full((len(train[0]),), quota / len(train[0]), dtype=torch.float64)
        )
        quotas.append(quota)

    def concat(blocks, i):
        return torch.cat([p[i] for p in blocks])

    def weighted_stats(z, w):
        mu = (z * w[:, None]).sum(0)
        std = ((z - mu).square() * w[:, None]).sum(0).sqrt().clamp_min(1e-8)
        return mu, std

    w = torch.cat(weights) / sum(quotas)
    mu, sd = weighted_stats(concat(parts, 0), w)
    center, spread = weighted_stats(concat(parts, 2), w)
    scales = torch.tensor(
        json.loads((base.ROOT / "first/results.json").read_text())["scales"]
    )
    vw = torch.cat(
        [torch.full((len(v[0]),), q / len(v[0])) for v, q in zip(validation, quotas)]
    ) / sum(quotas)
    x, y, vx, vy, c, s, scale, vw = [
        z.float().cuda()
        for z in [
            (concat(parts, 0) - mu) / sd,
            concat(parts, 2),
            (concat(validation, 0) - mu) / sd,
            concat(validation, 2),
            center,
            spread,
            scales,
            vw,
        ]
    ]
    net = mlp(len(COLUMNS)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
    history = []
    best = float("inf")
    print("Training targets per epoch", sum(quotas), "patterns", len(keys), flush=True)
    for epoch in range(1, 101):
        # Draw fresh dense examples per pattern without replacement. Keep both
        # query times together for a three-second interval.
        batches = []
        offset = 0
        for k, p in zip(keys, parts):
            m = k[1] - 1
            ids = torch.randperm(len(p[0]) // m, generator=rng)[: freq[k]]
            batches.append(offset + (ids[:, None] * m + torch.arange(m)).flatten())
            offset += len(p[0])
        order = torch.cat(batches)[torch.randperm(sum(quotas), generator=rng)].cuda()
        net.train()
        total = torch.zeros((), device="cuda")
        for ids in order.split(256):
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x[ids]) * s + c, y[ids], scale)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
        net.eval()
        with torch.no_grad():
            diff = (net(vx) * s + c - vy) / scale
            score = (diff.square().sum(1) * vw).sum().item() / 2
        history.append([total.item() / len(order), score])
        if score < best:
            best = score
            chosen = epoch
            state = {k: v.cpu() for k, v in net.state_dict().items()}
        if epoch - chosen >= base.PATIENCE:
            break
    ck = dict(
        state=state,
        epoch=chosen,
        columns=COLUMNS,
        mu=mu,
        sd=sd,
        center=center,
        spread=spread,
        scales=scales,
        patterns=keys,
        counts=[freq[k] for k in keys],
        seed=base.SEED,
        history=history,
    )
    torch.save(ck, OUT / "mixed.pt")
    print("Best validation loss", best, "epoch", chosen, "of", epoch, flush=True)


if __name__ == "__main__":
    if (OUT / "mixed.pt").exists():
        raise FileExistsError("Existing checkpoint")
    main()
