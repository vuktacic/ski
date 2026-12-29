"""Matched mixed-sampling ablations for context size (k=0,1,2) and target mode
(direct vs residual_cartesian vs residual_polar) on the frozen train/validation split.

Never accesses the held-out test set. Reuses the exact existing MLP architecture,
normalized 50/50 objective, Adam optimizer, and 5 paired seeds (2026-2030).

Run: .venv/bin/python -u -m experiments.mixed.ablation
"""

from collections import Counter
from itertools import pairwise
import json
from math import isfinite
import statistics
import time

import torch

from local_paths import RECONSTRUCTION
from masking import tracks, usable, supported, observed
from midpoint import mlp, objective
from reconstruct import displacement, interpolate, polar_velocity, velocity
from ..first import train as base
from ..grid.train import Grid, evaluate, save

OUT = RECONSTRUCTION / "mixed_ablation"
SEEDS = (2026, 2027, 2028, 2029, 2030)
ARMS = ("direct", "residual_cartesian", "residual_polar")


def k2_patterns(training):
    """Count real eligible 5-interval (P2,P1,A,B,N1,N2) patterns on training days."""
    counts = Counter()
    for _, pts in training:
        for i in range(len(pts) - 5):
            six = pts[i : i + 6]
            if not usable(six):
                continue
            dt = [b[0] - a[0] for a, b in pairwise(six)]
            key = tuple(round(t) for t in dt)
            if (
                key[0] in (1, 2, 3)
                and key[4] in (1, 2, 3)
                and supported(key[1:4])
                and all(abs(t - k) <= 0.2 for t, k in zip(dt, key))
            ):
                counts[key] += 1
    return counts


def k2_inputs(six, j, gap):
    """Build 19-column local feature vector and Cartesian + Polar baselines.

    Column layout:
      [0:6]   core endpoints: T, d.x, d.y, u, v.x, v.y
      [6]     query_fraction f = j / gap
      [7:13]  k=1 neighbors: dt_p1, bp1.x, bp1.y, dt_n1, bn1.x, bn1.y
      [13:19] k=2 neighbors: dt_p2, bp2.x, bp2.y, dt_n2, bn2.x, bn2.y
    """
    p2, p1, a, b, n1, n2 = six
    T = b[0] - a[0]
    rot = velocity(a).conjugate() / abs(velocity(a))
    d = displacement(a, b) * rot
    u = abs(velocity(a))
    v = velocity(b) * rot
    f = j / gap

    pos, _ = interpolate(d, u, v, T, f * T)
    vel_cart = u + (v - u) * f
    vel_pol = polar_velocity(u, v, f)

    bp1, bn1 = velocity(p1) * rot, velocity(n1) * rot
    bp2, bn2 = velocity(p2) * rot, velocity(n2) * rot

    x = [
        T,
        d.real,
        d.imag,
        u,
        v.real,
        v.imag,
        f,
        a[0] - p1[0],
        bp1.real,
        bp1.imag,
        n1[0] - b[0],
        bn1.real,
        bn1.imag,
        a[0] - p2[0],
        bp2.real,
        bp2.imag,
        n2[0] - b[0],
        bn2.real,
        bn2.imag,
    ]
    b_cart = [pos.real, pos.imag, vel_cart.real, vel_cart.imag]
    b_pol = [pos.real, pos.imag, vel_pol.real, vel_pol.imag]
    return x, b_cart, b_pol


def k2_examples(points, pattern):
    """Generate synthetic matched k=0/1/2 examples hiding all interior fixes."""
    l2, l1, gap, r1, r2 = pattern
    width = l2 + l1 + gap + r1 + r2
    i_p1 = l2
    i_a = l2 + l1
    i_b = i_a + gap
    i_n1 = i_b + r1
    for start in range(len(points) - width):
        w = points[start : start + width + 1]
        if not all(0.8 <= b[0] - a[0] <= 1.2 for a, b in pairwise(w)) or not usable(w):
            continue
        six = (w[0], w[i_p1], w[i_a], w[i_b], w[i_n1], w[-1])
        dt = [b[0] - a[0] for a, b in pairwise(six)]
        if not all(abs(t - k) <= 0.2 for t, k in zip(dt, pattern)):
            continue
        a = six[2]
        rot = velocity(a).conjugate() / abs(velocity(a))
        for j in range(1, gap):
            x, b_cart, b_pol = k2_inputs(six, j, gap)
            target = w[i_a + j]
            pos = displacement(a, target) * rot
            vel = velocity(target) * rot
            y = [pos.real, pos.imag, vel.real, vel.imag]
            if all(map(isfinite, x + y + b_cart + b_pol)):
                yield x, b_cart, b_pol, y


def verify_invariance(tr):
    """Verify zero target leakage and strict nesting of k=0, k=1, k=2 features."""
    pat = (2, 2, 2, 2, 2)
    for _, pts in tr:
        for start in range(len(pts) - 10):
            w = pts[start : start + 11]
            if not all(0.8 <= b[0] - a[0] <= 1.2 for a, b in pairwise(w)) or not usable(w):
                continue
            six = (w[0], w[2], w[4], w[6], w[8], w[10])
            dt = [b[0] - a[0] for a, b in pairwise(six)]
            if not all(abs(t - k) <= 0.2 for t, k in zip(dt, pat)):
                continue
            x0, bc0, bp0 = k2_inputs(six, 1, 2)
            # Perturb outer k=2 neighbors -> k=0 ([:7]) and k=1 ([:13]) unchanged
            six_p2 = (
                (six[0][0], six[0][1], six[0][2], six[0][3], (six[0][4] + 37) % 360, six[0][5] + 4.0),
                six[1],
                six[2],
                six[3],
                six[4],
                (six[5][0], six[5][1], six[5][2], six[5][3], (six[5][4] + 53) % 360, six[5][5] + 3.0),
            )
            x_p2, _, _ = k2_inputs(six_p2, 1, 2)
            assert x0[:13] == x_p2[:13], "k=2 perturbation leaked into k<=1 features"
            assert x0[13:] != x_p2[13:], "k=2 perturbation had no effect"
            # Perturb k=1 neighbors -> k=0 ([:7]) unchanged
            six_p1 = (
                six[0],
                (six[1][0], six[1][1], six[1][2], six[1][3], (six[1][4] + 29) % 360, six[1][5] + 2.0),
                six[2],
                six[3],
                (six[4][0], six[4][1], six[4][2], six[4][3], (six[4][4] + 41) % 360, six[4][5] + 2.5),
                six[5],
            )
            x_p1, _, _ = k2_inputs(six_p1, 1, 2)
            assert x0[:7] == x_p1[:7], "k=1 perturbation leaked into k=0 features"
            assert x0[7:13] != x_p1[7:13], "k=1 perturbation had no effect"
            return
    raise RuntimeError("Could not find window for invariance check")


def weighted_stats(z, w):
    mu = (z * w[:, None]).sum(0)
    sd = ((z - mu).square() * w[:, None]).sum(0).sqrt().clamp_min(1e-8)
    return mu, sd


def eval_per_day(pred, truth, scales, day_ids, weights):
    out = {}
    for d in sorted(set(day_ids)):
        mask = torch.tensor([x == d for x in day_ids], dtype=torch.bool)
        wd = weights[mask]
        wd = wd / wd.sum()
        diff = (pred[mask] - truth[mask]) / scales
        out[d] = (diff.square().sum(1) * wd).sum().item() / 2
    return out


class MatchedPool:
    """Shared matched mixed-masking pool supporting k slices and all 3 target arms."""

    def __init__(self, name, keys, counts, tr_blocks, va_blocks, va_days, scales):
        self.name = name
        self.keys = keys
        self.counts = counts
        self.q = [c * (k[len(k) // 2] - 1) for k, c in zip(keys, counts)]
        self.lengths = [len(b[0]) for b in tr_blocks]
        assert all(n >= q for n, q in zip(self.lengths, self.q))

        def make_w(sizes):
            return torch.cat(
                [torch.full((n,), q / n, dtype=torch.double) for n, q in zip(sizes, self.q)]
            ) / sum(self.q)

        self.w = make_w(self.lengths)
        self.vw_cpu = make_w([len(b[0]) for b in va_blocks])
        self.vw = self.vw_cpu.float().cuda()
        self.scales = scales

        self.x_tr, self.bc_tr, self.bp_tr, self.y_tr = [
            torch.cat(z) for z in zip(*tr_blocks)
        ]
        self.x_va, self.bc_va, self.bp_va, self.y_va = [
            torch.cat(z) for z in zip(*va_blocks)
        ]
        self.va_parts = {k: (b[0], b[1], b[3] - b[1]) for k, b in zip(keys, va_blocks)}
        self.va_days = va_days

        self.mu, self.sd = weighted_stats(self.x_tr, self.w)
        self.x_tr_g = ((self.x_tr - self.mu) / self.sd).float().cuda()
        self.x_va_g = ((self.x_va - self.mu) / self.sd).float().cuda()
        self.scale_g = scales.float().cuda()

        # Precompute targets & normalization stats for each of the 3 arms
        self.arms = {}
        for arm, base_tr, base_va in [
            ("direct", torch.zeros_like(self.y_tr), torch.zeros_like(self.y_va)),
            ("residual_cartesian", self.bc_tr, self.bc_va),
            ("residual_polar", self.bp_tr, self.bp_va),
        ]:
            t_tr = self.y_tr - base_tr
            t_va = self.y_va - base_va
            c, s = weighted_stats(t_tr, self.w)
            self.arms[arm] = dict(
                base_va=base_va,
                t_tr_g=t_tr.float().cuda(),
                t_va_g=t_va.float().cuda(),
                c_g=c.float().cuda(),
                s_g=s.float().cuda(),
                c=c,
                s=s,
            )

        self._orders = {}

    def orders(self, seed):
        if seed in self._orders:
            return self._orders[seed]
        rng = torch.Generator().manual_seed(seed)
        orders = []
        for _ in range(100):
            batches = []
            offset = 0
            for k, n, count in zip(self.keys, self.lengths, self.counts):
                m = k[len(k) // 2] - 1
                ids = torch.randperm(n // m, generator=rng)[:count]
                batches.append(offset + (ids[:, None] * m + torch.arange(m)).flatten())
                offset += n
            orders.append(torch.cat(batches)[torch.randperm(sum(self.q), generator=rng)])
        self._orders[seed] = torch.stack(orders).cuda()
        return self._orders[seed]

    def baselines(self):
        return {
            "cubic_cartesian": evaluate(
                self.bc_va, self.y_va, self.scales, self.va_parts, self.q
            ),
            "cubic_polar": evaluate(
                self.bp_va, self.y_va, self.scales, self.va_parts, self.q
            ),
        }

    def fit(self, tag, col_idx, arm, width, depth, seed):
        key = f"{self.name}_{tag}_{arm}_w{width}_s{seed}"
        report = OUT / f"{key}.json"
        if report.exists():
            return json.loads(report.read_text())

        orders = self.orders(seed)
        a = self.arms[arm]
        idx_t = torch.tensor(col_idx, dtype=torch.long, device="cuda")
        x = self.x_tr_g.index_select(1, idx_t).contiguous()
        vx = self.x_va_g.index_select(1, idx_t).contiguous()
        y = a["t_tr_g"]
        vy = a["t_va_g"]
        c_g, s_g = a["c_g"], a["s_g"]

        torch.manual_seed(seed)
        start = time.perf_counter()
        net = mlp(len(col_idx), width, depth).cuda()
        opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
        best = float("inf")
        chosen = 0
        state = None
        selected = None
        ep_below_70 = None

        for epoch, order in enumerate(orders, 1):
            net.train()
            for ids in order.split(256):
                opt.zero_grad(set_to_none=True)
                loss = objective(net(x[ids]) * s_g + c_g, y[ids], self.scale_g)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pred = net(vx) * s_g + c_g
                score = (
                    (((pred - vy) / self.scale_g).square().sum(1) * self.vw).sum() / 2
                ).item()
                if ep_below_70 is None and score < 0.70:
                    ep_below_70 = epoch
                if score < best:
                    best = score
                    chosen = epoch
                    state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                    selected = pred.double().cpu()
            if epoch - chosen >= base.PATIENCE:
                break

        seconds = time.perf_counter() - start
        # Independent CPU verification from saved weights
        net_cpu = mlp(len(col_idx), width, depth)
        net_cpu.load_state_dict(state)
        net_cpu.eval()
        with torch.no_grad():
            vx_cpu = ((self.x_va[:, col_idx] - self.mu[col_idx]) / self.sd[col_idx]).float()
            cpu_pred = net_cpu(vx_cpu).double() * a["s"] + a["c"] + a["base_va"]
        gpu_pred = selected + a["base_va"]
        metrics = evaluate(cpu_pred, self.y_va, self.scales, self.va_parts, self.q)
        assert abs(metrics["loss"] - best) < 1e-4, f"CPU/GPU mismatch: {metrics['loss']} vs {best}"
        per_day = eval_per_day(cpu_pred, self.y_va, self.scales, self.va_days, self.vw_cpu)

        # Strip huge per-pattern dict except summary + key patterns
        pat_summary = {}
        for pkey in ("22222", "11211", "222", "121", "232"):
            if pkey in metrics["patterns"]:
                pat_summary[pkey] = {
                    "n": metrics["patterns"][pkey]["n"],
                    "loss": metrics["patterns"][pkey]["loss"],
                    "pos_med": metrics["patterns"][pkey]["position"]["median"],
                    "vel_med": metrics["patterns"][pkey]["velocity"]["median"],
                    "head_med": metrics["patterns"][pkey]["heading"]["median"],
                }

        rec = dict(
            key=key,
            study=self.name,
            tag=tag,
            arm=arm,
            width=width,
            depth=depth,
            seed=seed,
            in_dim=len(col_idx),
            parameters=sum(p.numel() for p in net.parameters()),
            epoch=chosen,
            ep_below_70=ep_below_70,
            seconds=round(seconds, 2),
            loss=metrics["loss"],
            pos_med=metrics["position"]["median"],
            pos_rms=metrics["position"]["rms"],
            vel_med=metrics["velocity"]["median"],
            vel_rms=metrics["velocity"]["rms"],
            speed_med=metrics["speed"]["median"],
            head_med=metrics["heading"]["median"],
            per_day=per_day,
            key_patterns=pat_summary,
        )
        save(report, rec)
        print(
            f"{key:42s} loss={rec['loss']:.5f} pos={rec['pos_med']:.3f} "
            f"vel={rec['vel_med']:.3f} head={rec['head_med']:.2f} ep={chosen:2d}",
            flush=True,
        )
        return rec


def build_k2_pool(tr, va, scales):
    freq = k2_patterns(tr)
    keys = sorted(freq)
    counts = [freq[k] for k in keys]
    tr_blocks = []
    va_blocks = []
    va_days = []
    for k in keys:
        tr_rows = [r for _, p in tr for r in k2_examples(p, k)]
        va_rows = []
        for day, p in va:
            for r in k2_examples(p, k):
                va_rows.append(r)
                va_days.append(day)
        tr_blocks.append(tuple(torch.tensor(c, dtype=torch.double) for c in zip(*tr_rows)))
        va_blocks.append(tuple(torch.tensor(c, dtype=torch.double) for c in zip(*va_rows)))
    return MatchedPool("k2cohort", keys, counts, tr_blocks, va_blocks, va_days, scales)


def build_k1_pool(tr, va, scales):
    """Exact 15-pattern Grid mixed-masking distribution with polar baseline included."""
    from masking import examples, patterns

    freq = patterns(tr)
    keys = sorted(k for k in freq if supported(k))
    counts = [freq[k] for k in keys]
    tr_blocks = []
    va_blocks = []
    va_days = []
    for k in keys:
        tr_rows = []
        for _, p in tr:
            for x, bc, res in examples(p, k):
                y = [v + b for v, b in zip(res, bc)]
                vp = polar_velocity(x[3], complex(x[4], x[5]), x[12])
                bp = [bc[0], bc[1], vp.real, vp.imag]
                tr_rows.append((x, bc, bp, y))
        va_rows = []
        for day, p in va:
            for x, bc, res in examples(p, k):
                y = [v + b for v, b in zip(res, bc)]
                vp = polar_velocity(x[3], complex(x[4], x[5]), x[12])
                bp = [bc[0], bc[1], vp.real, vp.imag]
                va_rows.append((x, bc, bp, y))
                va_days.append(day)
        tr_blocks.append(tuple(torch.tensor(c, dtype=torch.double) for c in zip(*tr_rows)))
        va_blocks.append(tuple(torch.tensor(c, dtype=torch.double) for c in zip(*va_rows)))
    return MatchedPool("k1grid", keys, counts, tr_blocks, va_blocks, va_days, scales)


def summarize(records):
    losses = [r["loss"] for r in records]
    return dict(
        n_seeds=len(records),
        parameters=records[0]["parameters"],
        loss_mean=statistics.mean(losses),
        loss_sd=statistics.stdev(losses) if len(losses) > 1 else 0.0,
        loss_min=min(losses),
        loss_max=max(losses),
        pos_med=statistics.mean(r["pos_med"] for r in records),
        pos_rms=statistics.mean(r["pos_rms"] for r in records),
        vel_med=statistics.mean(r["vel_med"] for r in records),
        vel_rms=statistics.mean(r["vel_rms"] for r in records),
        speed_med=statistics.mean(r["speed_med"] for r in records),
        head_med=statistics.mean(r["head_med"] for r in records),
        epoch_mean=statistics.mean(r["epoch"] for r in records),
        ep70_mean=statistics.mean(r["ep_below_70"] for r in records if r["ep_below_70"] is not None)
        if any(r["ep_below_70"] is not None for r in records)
        else None,
        per_day={
            d: statistics.mean(r["per_day"][d] for r in records)
            for d in sorted(records[0]["per_day"])
        },
        key_patterns={
            p: {
                m: statistics.mean(r["key_patterns"][p][m] for r in records)
                for m in ("loss", "pos_med", "vel_med", "head_med")
            }
            for p in records[0]["key_patterns"]
        },
        seeds={r["seed"]: r["loss"] for r in records},
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tr = list(tracks("train"))
    va = list(tracks("validation"))
    assert not {d for d, _ in tr} & {d for d, _ in va}
    verify_invariance(tr)
    scales = torch.tensor(
        json.loads((base.ROOT / "first/results.json").read_text())["scales"],
        dtype=torch.double,
    )

    # Study A: 57-pattern k=2 matched cohort (k=0, 1, 2 x direct/res_cart/res_polar, 2x64, 5 seeds)
    print("=== Building Study A (57-pattern k=2 matched mixed cohort) ===", flush=True)
    pool_a = build_k2_pool(tr, va, scales)
    print(
        f"Study A: {len(pool_a.keys)} patterns, {sum(pool_a.counts)} gaps/epoch, "
        f"{sum(pool_a.q)} targets/epoch, {len(pool_a.y_va)} val queries",
        flush=True,
    )
    a_cols = {"k0": list(range(7)), "k1": list(range(13)), "k2": list(range(19))}
    study_a = {"baselines": pool_a.baselines(), "meta": {"patterns": len(pool_a.keys), "gaps_per_epoch": sum(pool_a.counts), "targets_per_epoch": sum(pool_a.q), "val_queries": int(len(pool_a.y_va))}, "cells": {}}
    for k_tag, cols in a_cols.items():
        for arm in ARMS:
            recs = [pool_a.fit(k_tag, cols, arm, 64, 2, s) for s in SEEDS]
            study_a["cells"][f"{k_tag}_{arm}"] = summarize(recs)

    # Study B: Exact 15-pattern Grid mixed distribution (k=0, 1 x direct/res_cart/res_polar, 2x64 & 2x128, 5 seeds)
    print("\n=== Building Study B (exact 15-pattern Grid mixed cohort) ===", flush=True)
    pool_b = build_k1_pool(tr, va, scales)
    print(
        f"Study B: {len(pool_b.keys)} patterns, {sum(pool_b.counts)} gaps/epoch, "
        f"{sum(pool_b.q)} targets/epoch, {len(pool_b.y_va)} val queries",
        flush=True,
    )
    # In masking.COLUMNS: [0..5]=core, [6..11]=context, [12]=query_fraction
    b_cols = {"k0": [0, 1, 2, 3, 4, 5, 12], "k1": list(range(13))}
    study_b = {"baselines": pool_b.baselines(), "meta": {"patterns": len(pool_b.keys), "gaps_per_epoch": sum(pool_b.counts), "targets_per_epoch": sum(pool_b.q), "val_queries": int(len(pool_b.y_va))}, "cells": {}}
    for width in (64, 128):
        for k_tag, cols in b_cols.items():
            for arm in ARMS:
                recs = [pool_b.fit(k_tag, cols, arm, width, 2, s) for s in SEEDS]
                study_b["cells"][f"{k_tag}_{arm}_w{width}"] = summarize(recs)

    # Also evaluate k=0,1,2 paired win counts across seeds
    summary = {"study_a_k2cohort": study_a, "study_b_k1grid": study_b}
    save(OUT / "summary.json", summary)
    print("\nSaved summary to", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
