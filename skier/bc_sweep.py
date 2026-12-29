"""Controlled Track 1 ablation sweep for the continuous neural steering policy (BC)."""

import json
from statistics import mean

import torch

from signals.style import winter

from .bc import OUT, evaluate_actor, fit_bc, save_actor
from .descent import launches as descent_launches
from .evaluate import launches as short_launches
from .free import ROOT, SEED, Site
from .policy_v2 import load_examples
from .recent import TRAIN, VALIDATION

EXPERIMENTS = [
    ("bc_v1_cont", dict(features="v1", full=True, mirror=False, horizon=2, hidden=64, cadence=1)),
    ("bc_v2_nomirror", dict(features="v2", full=True, mirror=False, horizon=2, hidden=64, cadence=1)),
    ("bc_v2_mirror", dict(features="v2", full=True, mirror=True, horizon=2, hidden=64, cadence=1)),
    ("bc_v2_h1", dict(features="v2", full=True, mirror=True, horizon=1, hidden=64, cadence=1)),
    ("bc_v2_1hz", dict(features="v2", full=True, mirror=True, horizon=2, hidden=64, cadence=5)),
    ("bc_v2_w128", dict(features="v2", full=True, mirror=True, horizon=2, hidden=128, cadence=1)),
    ("bc_v2_measured", dict(features="v2", full=False, mirror=True, horizon=2, hidden=64, cadence=1)),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    site = Site()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    short_data = dict(short_launches())
    descent_manifest = json.loads((ROOT / "descent/manifest.json").read_text())
    descent_starts = dict(descent_launches())

    # Cache loaded datasets by (features, full, horizon)
    cache = {}
    def get_data(features, full, horizon):
        key = (features, full, horizon)
        if key not in cache:
            x_tr, y_tr, days_tr = load_examples(
                site, TRAIN, feature_mode=features, full=full, horizon=horizon
            )
            early_tr = torch.tensor([winter(d) == 2024 for d in days_tr])
            vx_m, vy_m, _ = load_examples(
                site, VALIDATION, feature_mode=features, full=False, horizon=horizon
            )
            vx_f, vy_f, _ = load_examples(
                site, VALIDATION, feature_mode=features, full=True, horizon=horizon
            )
            cache[key] = (x_tr, y_tr, early_tr, {"val_measured": (vx_m, vy_m), "val_full": (vx_f, vy_f)})
        return cache[key]

    summary = {}
    for name, cfg in EXPERIMENTS:
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        x_tr, y_tr, early_tr, val_sets = get_data(cfg["features"], cfg["full"], cfg["horizon"])

        seed_metrics = {}
        rollout_actor = None
        for seed in range(SEED, SEED + 5):
            actor, m = fit_bc(
                x_tr,
                y_tr,
                early_tr,
                val_sets,
                hidden=cfg["hidden"],
                layers=2,
                mirror=cfg["mirror"],
                old_weight=0.25,
                epochs=60,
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
                        name=name,
                        feature_mode=cfg["features"],
                        full=cfg["full"],
                        mirror=cfg["mirror"],
                        horizon=cfg["horizon"],
                        hidden=cfg["hidden"],
                        cadence_ticks=cfg["cadence"],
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

        evals = {}
        for mode_name, extra in (
            ("pure_nn", dict(use_guard=False)),
            ("guarded_4m", dict(use_guard=True, guard_clearance=4.0)),
        ):
            ev = evaluate_actor(
                site,
                rollout_actor,
                short_data=short_data,
                descent_manifest=descent_manifest,
                descent_starts=descent_starts,
                run_descents=True,
                workers=6,
                feature_mode=cfg["features"],
                cadence_ticks=cfg["cadence"],
                stochastic=False,
                **extra,
            )
            evals[mode_name] = ev

        report = {
            "name": name,
            "config": cfg,
            "train_n": len(x_tr),
            "val_mean": mean_val,
            "seeds": seed_metrics,
            "evals": evals,
        }
        (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))

        p = evals["pure_nn"]
        g = evals["guarded_4m"]
        summary[name] = {
            "train_n": len(x_tr),
            "val_m_nll": round(mean_val["val_measured"]["nll"], 4),
            "val_m_yaw": round(mean_val["val_measured"]["yaw_mae_deg_s"], 2),
            "val_m_sp": round(mean_val["val_measured"]["speed_mae_mps"], 3),
            "val_f_nll": round(mean_val["val_full"]["nll"], 4),
            "pure_clear": p["all"]["clear"],
            "pure_comp": p["all"]["complete"],
            "pure_bm": p["descents"]["Black Mountain"]["arrived"],
            "pure_strachan": p["descents"]["Strachan"]["arrived"],
            "pure_speed": round(p["simulated_style"]["speed_mps"] or 0, 2),
            "pure_rad": round(p["simulated_style"]["radius_m"] or 0, 1),
            "guard_clear": g["all"]["clear"],
            "guard_ovr": g["all"]["overrides"],
            "guard_bm": g["descents"]["Black Mountain"]["arrived"],
            "guard_strachan": g["descents"]["Strachan"]["arrived"],
        }
        print(f"[{name}] {json.dumps(summary[name])}", flush=True)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
