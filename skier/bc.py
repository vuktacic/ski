"""Behavioral cloning (v2) training and closed-loop MuJoCo evaluation.

Compares feature sets (v1 11-dim vs v2 35-dim), left-right mirror augmentation,
target horizons (1 s vs 2 s), and control cadences, evaluating pure-NN control
(no terrain screening heuristic and no clearance override) alongside optional
guarded control.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from signals.style import winter
from terrain.surface import Terrain

from .corridors import lookup
from .descent import DURATION, arrival_time, launches as descent_launches
from .evaluate import SEEDS, launches as short_launches
from .free import ROOT, SEED, Site, turns
from .policy_v2 import (
    OBS_DIM_V1,
    OBS_DIM_V2,
    SPEED_SCALE,
    YAW_SCALE,
    ContinuousPolicy,
    GaussianActor,
    load_examples,
    mirror_actions,
    mirror_obs,
)
from .recent import TRAIN, VALIDATION
from .score_eval import outcome, profile, sample, summarize
from .skis import simulate

OUT = ROOT / "overnight" / "bc"


def fit_bc(
    x_train,
    y_train,
    early_mask,
    val_sets,
    *,
    hidden=64,
    layers=2,
    mirror=True,
    old_weight=0.25,
    epochs=60,
    lr=3e-3,
    weight_decay=1e-4,
    seed=SEED,
    device="cuda",
):
    torch.manual_seed(seed)
    obs_dim = x_train.shape[1]
    actor = GaussianActor(obs_dim=obs_dim, hidden=hidden, layers=layers).to(device)

    if mirror:
        x = torch.cat([x_train, mirror_obs(x_train)], dim=0)
        y = torch.cat([y_train, mirror_actions(y_train)], dim=0)
        early = torch.cat([early_mask, early_mask], dim=0)
    else:
        x, y, early = x_train, y_train, early_mask

    x, y, early = x.to(device), y.to(device), early.to(device)
    weights = torch.where(early, old_weight, 1.0)
    w_mean = weights.mean()

    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        actor.train()
        for idx in torch.randperm(len(x), device=device).split(128):
            dist = actor.dist(x[idx])
            nll = -dist.log_prob(y[idx]).sum(dim=-1)
            loss = (nll * weights[idx]).mean() / w_mean
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
        sched.step()

    actor.cpu().eval()
    metrics = {}
    with torch.no_grad():
        for name, (vx, vy) in val_sets.items():
            dist = actor.dist(vx)
            nll = float(-dist.log_prob(vy).sum(dim=-1).mean().item())
            err = (dist.loc - vy).abs()
            yaw_mae = float(np.degrees(err[:, 0].mean().item() * YAW_SCALE))
            speed_mae = float(err[:, 1].mean().item() * SPEED_SCALE)
            metrics[name] = {
                "nll": nll,
                "yaw_mae_deg_s": yaw_mae,
                "speed_mae_mps": speed_mae,
                "std_yaw_deg_s": float(np.degrees(dist.scale[0, 0].item() * YAW_SCALE)),
                "std_speed_mps": float(dist.scale[0, 1].item() * SPEED_SCALE),
            }
    return actor, metrics


def _eval_short_job(job):
    key, start, seed = job
    ground = _site.patch(start[1:3])
    policy = ContinuousPolicy(_site, ground, _actor, seed, **_pol_kwargs)
    f, _ = simulate(ground, start, policy, duration=30, keep_stops=True)
    pads = f[:, 17:].reshape(-1, 2)
    hits = (_site.mask[lookup(_site.g, pads)] >= 2).reshape(-1, 4).any(axis=1)
    run = {
        "metrics": {
            "seconds": float(f[-1, 0]),
            "drop": float(f[0, 3] - f[-1, 3]),
            "flags": int(hits.sum()),
            "interventions": sum(i < 150 for i in policy.interventions),
        },
        "frames": f[:, :17].tolist(),
        "guard_ticks": policy.interventions,
        "flag_frames": np.flatnonzero(hits).tolist(),
    }
    return f"{key}-{seed}", outcome(run), f[:, :6]


def _eval_descent_job(job):
    key, start, seed, margin = job
    ground = Terrain(
        _site.g.z[margin:-margin, margin:-margin],
        _site.g.west + margin,
        _site.g.north - margin,
    )
    policy = ContinuousPolicy(_site, ground, _actor, seed, **_pol_kwargs)
    f, _ = simulate(ground, start, policy, duration=DURATION, keep_stops=True)
    hits = (
        (_site.mask[lookup(_site.g, f[:, 17:].reshape(-1, 2))] >= 2)
        .reshape(-1, 4)
        .any(axis=1)
    )
    arrival_s = arrival_time(f)
    guards = [i for i in policy.interventions if i * 4 < len(f) - 1]
    flags_pre = int(hits[f[:, 0] <= arrival_s].sum()) if arrival_s is not None else int(hits.sum())
    return f"{key}-{seed}", {
        "arrived": arrival_s is not None,
        "arrival_s": arrival_s,
        "seconds": float(f[-1, 0]),
        "drop": float(f[0, 3] - f[-1, 3]),
        "distance": float(np.linalg.norm(np.diff(f[:, 1:3], axis=0), axis=1).sum()),
        "flags": int(hits.sum()),
        "flags_to_base": flags_pre,
        "interventions": len(guards),
        "turns": len(turns(f)),
    }


def evaluate_actor(
    site,
    actor,
    *,
    short_data=None,
    descent_manifest=None,
    descent_starts=None,
    run_descents=True,
    workers=8,
    **pol_kwargs,
):
    """Run standardized 104 short trials (and optionally 24 full descents) in MuJoCo."""
    global _site, _actor, _pol_kwargs
    _site = site
    _actor = actor.cpu().eval()
    _pol_kwargs = pol_kwargs
    torch.set_num_threads(1)

    if short_data is None:
        short_data = dict(short_launches())
    # If deterministic, seeds produce identical rollouts — run 1 seed and replicate
    # across the 4 seed slots so scoring matches the exact 104-trial denominator.
    stochastic = pol_kwargs.get("stochastic", False)
    eval_seeds = list(SEEDS) if stochastic else [SEEDS[0]]
    short_jobs = [
        (key, item["gps"][0], seed)
        for key, item in short_data.items()
        for seed in eval_seeds
    ]
    raw_rec, raw_fr = {}, {}
    with mp.get_context("fork").Pool(workers) as pool:
        for run_id, rec, fr in pool.imap_unordered(_eval_short_job, short_jobs):
            raw_rec[run_id] = rec
            raw_fr[run_id] = fr

    records, frames_map = {}, {}
    for key, item in short_data.items():
        for seed in SEEDS:
            src_id = f"{key}-{seed if stochastic else SEEDS[0]}"
            dst_id = f"{key}-{seed}"
            records[dst_id] = dict(raw_rec[src_id], development=item["development"])
            frames_map[dst_id] = raw_fr[src_id]

    measured_openings, sim_openings = [], []
    for key, item in short_data.items():
        gps = np.array(item["gps"])
        pairs = []
        for seed in SEEDS:
            m = sample(frames_map[f"{key}-{seed}"], gps[:, 0])
            if m is not None:
                pairs.append(m)
        if len(pairs) == len(SEEDS):
            measured_openings.append(gps[:, [0, 3, 4]])
            sim_openings.extend(pairs)

    out = {
        "all": summarize(list(records.values())),
        "new": summarize([r for r in records.values() if not r["development"]]),
        "recorded_style": profile(measured_openings),
        "simulated_style": profile(sim_openings),
    }

    if run_descents:
        if descent_manifest is None:
            descent_manifest = json.loads((ROOT / "descent/manifest.json").read_text())
        if descent_starts is None:
            descent_starts = dict(descent_launches())
        descents = {}
        for grp_name, group in descent_manifest["groups"].items():
            margin = group["margin"]
            jobs = []
            for spec in group["trials"]:
                key, seed = spec.rsplit("-", 1)
                jobs.append((key, descent_starts[key], int(seed), margin))
            grp_res = {}
            with mp.get_context("fork").Pool(min(6, workers)) as pool:
                for run_id, metrics in pool.imap_unordered(_eval_descent_job, jobs):
                    grp_res[run_id] = metrics
            descents[grp_name] = {
                "arrived": sum(v["arrived"] for v in grp_res.values()),
                "clear_to_base": sum(
                    v["arrived"] and v["flags_to_base"] == 0 for v in grp_res.values()
                ),
                "clear_arrived": sum(
                    v["arrived"] and v["flags"] == 0 for v in grp_res.values()
                ),
                "attempts": len(grp_res),
                "trials": grp_res,
            }
        out["descents"] = descents
    return out


def save_actor(path, actor, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "config": actor.config(), "meta": meta}, path)


def load_actor(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    actor = GaussianActor(**blob["config"])
    actor.load_state_dict(blob["state_dict"])
    return actor.eval(), blob["meta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--features", choices=("v1", "v2"), default="v2")
    parser.add_argument("--full", action="store_true", default=True)
    parser.add_argument("--measured-only", action="store_true")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--horizon", type=int, choices=(1, 2), default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--old-weight", type=float, default=0.25)
    parser.add_argument("--cadence", type=int, default=1, help="Control ticks between NN queries (1=5Hz, 5=1Hz)")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-descents", action="store_true")
    args = parser.parse_args()

    use_full = not args.measured_only
    use_mirror = not args.no_mirror
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)

    site = Site()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr, y_tr, days_tr = load_examples(
        site, TRAIN, feature_mode=args.features, full=use_full, horizon=args.horizon
    )
    early_tr = torch.tensor([winter(d) == 2024 for d in days_tr])
    vx_m, vy_m, _ = load_examples(
        site, VALIDATION, feature_mode=args.features, full=False, horizon=args.horizon
    )
    vx_f, vy_f, _ = load_examples(
        site, VALIDATION, feature_mode=args.features, full=True, horizon=args.horizon
    )
    val_sets = {"val_measured": (vx_m, vy_m), "val_full": (vx_f, vy_f)}

    seed_metrics = {}
    rollout_actor = None
    for seed in range(SEED, SEED + 5):
        actor, m = fit_bc(
            x_tr,
            y_tr,
            early_tr,
            val_sets,
            hidden=args.hidden,
            layers=args.layers,
            mirror=use_mirror,
            old_weight=args.old_weight,
            epochs=args.epochs,
            seed=seed,
            device=device,
        )
        seed_metrics[str(seed)] = m
        if seed == SEED:
            rollout_actor = actor
            save_actor(
                folder / "actor.pt",
                actor,
                dict(
                    name=args.name,
                    feature_mode=args.features,
                    full=use_full,
                    mirror=use_mirror,
                    horizon=args.horizon,
                    old_weight=args.old_weight,
                    cadence_ticks=args.cadence,
                    train_n=len(x_tr),
                ),
            )

    mean_val = {
        vname: {
            k: mean(seed_metrics[str(s)][vname][k] for s in range(SEED, SEED + 5))
            for k in ("nll", "yaw_mae_deg_s", "speed_mae_mps")
        }
        for vname in val_sets
    }
    print(f"[{args.name}] train_n={len(x_tr)} (mirror={use_mirror}) val_mean={json.dumps(mean_val)}", flush=True)

    short_data = dict(short_launches())
    descent_manifest = json.loads((ROOT / "descent/manifest.json").read_text())
    descent_starts = dict(descent_launches())

    evals = {}
    for eval_name, extra in (
        ("pure_nn", dict(use_guard=False)),
        ("guarded_4m", dict(use_guard=True, guard_clearance=4.0)),
    ):
        res = evaluate_actor(
            site,
            rollout_actor,
            short_data=short_data,
            descent_manifest=descent_manifest,
            descent_starts=descent_starts,
            run_descents=not args.no_descents,
            feature_mode=args.features,
            cadence_ticks=args.cadence,
            stochastic=args.stochastic,
            **extra,
        )
        evals[eval_name] = res
        d_str = ""
        if "descents" in res:
            bm = res["descents"]["Black Mountain"]["arrived"]
            st = res["descents"]["Strachan"]["arrived"]
            d_str = f" BM={bm}/12 Strachan={st}/12"
        st_prof = res["simulated_style"]
        print(
            f"[{args.name}:{eval_name}] clear={res['all']['clear']}/104 "
            f"complete={res['all']['complete']}/104 "
            f"overrides={res['all']['overrides']}/{res['all']['ticks']}{d_str} "
            f"speed={st_prof['speed_mps']:.2f} rad={st_prof['radius_m'] or 0:.1f}m",
            flush=True,
        )

    report = {
        "args": vars(args),
        "train_n": len(x_tr),
        "val_measured_n": len(vx_m),
        "val_full_n": len(vx_f),
        "val_mean": mean_val,
        "seeds": seed_metrics,
        "evals": evals,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
