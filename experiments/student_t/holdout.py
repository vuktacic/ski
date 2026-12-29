"""Single locked held-out 3-day test evaluation for Track 0 GPS reconstruction.

Compares on the exact frozen 3-day test split (March 28, April 4, April 18, 2026):
  - Polar (Cubic Hermite position + Polar velocity)
  - Deployed v1 Gaussian (A3x128_full_2028)
  - Locked Track 0 winner (single median seed + 5-seed Deep Ensemble)
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from local_paths import RECONSTRUCTION

from ..grid.holdout import load_test
from ..grid.train import evaluate, pool, save
from ..probability.train import factor, model as gauss_model
from .phase2 import (
    RegReconNet,
    add_kinematic_features,
    ensemble_moment_match,
    mirror_x_any,
    predict_equivariant_any,
)
from .train import OUT, eval_nll_from_mu_L, joint_coverage_and_risk, polar_baseline


def score_test_split(runs, ens_ck, gauss_ck):
    patterns = ens_ck["patterns"]
    counts = ens_ck["counts"]
    parts = {k: pool(runs, k) for k in patterns}
    quotas = [n * (k[1] - 1) for k, n in zip(patterns, counts)]
    x_raw, b_cart, r_cart = [torch.cat(col) for col in zip(*parts.values())]
    truth = b_cart + r_cart
    b_polar = polar_baseline(x_raw, b_cart)

    w = torch.cat(
        [
            torch.full((len(row[0]),), q / len(row[0]), dtype=torch.double)
            for row, q in zip(parts.values(), quotas)
        ]
    ) / sum(quotas)

    # 1. Baseline: Cubic Hermite + Polar velocity
    res = {
        "Polar": evaluate(b_polar, truth, ens_ck["scales"], parts, quotas),
    }

    # 2. Deployed v1 Gaussian (A3x128_full_2028)
    d_g = len(gauss_ck["columns"])
    gnet = gauss_model(d_g, gauss_ck["width"], gauss_ck["depth"], gauss_ck["kind"]).eval()
    gnet.load_state_dict(gauss_ck["state"])
    xg = ((x_raw[:, :d_g] - gauss_ck["mu"]) / gauss_ck["sd"]).float()
    with torch.no_grad():
        graw = gnet(xg).double()
    gs = gauss_ck["spread"]
    g_mu = b_cart + graw[:, :4] * gs + gauss_ck["center"]
    g_L = gs[None, :, None] * factor(graw)
    g_det = evaluate(g_mu, truth, ens_ck["scales"], parts, quotas)
    g_cal = joint_coverage_and_risk(g_mu, g_L, truth, x_raw, w, nu=None)
    g_nll = eval_nll_from_mu_L(g_mu, g_L, truth, w, "gaussian", nu=None)
    res["Gaussian_v1"] = {**g_det, "nll": g_nll, **g_cal}

    # 3. Track 0 Winner: single members + 5-seed Deep Ensemble
    cfg = ens_ck["cfg"]
    x_in = add_kinematic_features(x_raw[:, :14]) if cfg["kin"] else x_raw[:, :14]
    x_norm = ((x_in - ens_ck["mu"]) / ens_ck["sd"]).float()
    x_norm_m = ((mirror_x_any(x_in) - ens_ck["mu"]) / ens_ck["sd"]).float()
    s = ens_ck["spread"]
    c = ens_ck["center"]

    mu_list, L_list, nu_list, member_nlls = [], [], [], []
    for mem in ens_ck["members"]:
        net = RegReconNet(
            x_in.shape[1],
            width=cfg["width"],
            depth=cfg["depth"],
            arch=cfg["arch"],
            dropout=cfg["dropout"],
        ).eval()
        net.load_state_dict(mem["state"])
        with torch.no_grad():
            mu_s, L_s = predict_equivariant_any(net, x_norm, x_norm_m)
        mu_p = b_polar + mu_s * s + c
        L_p = s[None, :, None] * L_s
        nll_m = eval_nll_from_mu_L(mu_p, L_p, truth, w, "student_t", nu=mem["nu"])
        mu_list.append(mu_p)
        L_list.append(L_p)
        nu_list.append(mem["nu"])
        member_nlls.append((nll_m, mem["seed"], mu_p, L_p, mem["nu"]))

    # Median member (by validation order — pick middle seed index 2 = seed 2028, or median)
    mid_idx = len(ens_ck["members"]) // 2
    _, mid_seed, mid_mu, mid_L, mid_nu = member_nlls[mid_idx]
    mid_det = evaluate(mid_mu, truth, ens_ck["scales"], parts, quotas)
    mid_cal = joint_coverage_and_risk(mid_mu, mid_L, truth, x_raw, w, nu=mid_nu)
    res["StudentT_single"] = {
        **mid_det,
        "seed": mid_seed,
        "nu": mid_nu,
        "nll": eval_nll_from_mu_L(mid_mu, mid_L, truth, w, "student_t", nu=mid_nu),
        **mid_cal,
    }

    ens_mu, ens_L, ens_nu = ensemble_moment_match(mu_list, L_list, nu_list)
    ens_det = evaluate(ens_mu, truth, ens_ck["scales"], parts, quotas)
    ens_cal = joint_coverage_and_risk(ens_mu, ens_L, truth, x_raw, w, nu=ens_nu)
    res["StudentT_ens5"] = {
        **ens_det,
        "nu": ens_nu,
        "nll": eval_nll_from_mu_L(ens_mu, ens_L, truth, w, "student_t", nu=ens_nu),
        **ens_cal,
    }
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winner", required=True, help="Name of locked validation winner (e.g. 09_kin_d2w128)")
    args = parser.parse_args()
    torch.set_num_threads(1)

    ens_path = OUT / f"{args.winner}_ens.pt"
    gauss_path = RECONSTRUCTION / "probability/runs/A3x128_full_2028.pt"
    ens_ck = torch.load(ens_path, map_location="cpu", weights_only=False)
    gauss_ck = torch.load(gauss_path, map_location="cpu", weights_only=True)

    test = list(load_test())
    days = sorted({d for d, _ in test})
    assert len(days) == 3

    pooled = score_test_split(test, ens_ck, gauss_ck)
    by_day = {d: score_test_split([r for r in test if r[0] == d], ens_ck, gauss_ck) for d in days}

    out = {
        "winner": args.winner,
        "winner_sha256": hashlib.sha256(ens_path.read_bytes()).hexdigest(),
        "pooled": pooled,
        "days": by_day,
    }
    save(OUT / "test.json", out)
    for name, s in pooled.items():
        extra = (
            f" nll={s['nll']:.4f} cov50/95={s['cov50']:.3f}/{s['cov95']:.3f} top20={s['top20_over10_share']:.3f}"
            if "nll" in s
            else ""
        )
        print(
            f"[TEST {name}] loss={s['loss']:.4f} "
            f"pos={s['position']['median']:.4f}m(rms {s['position']['rms']:.4f}) "
            f"vel={s['velocity']['median']:.4f}(rms {s['velocity']['rms']:.4f}) "
            f"head={s['heading']['median']:.3f}° sp={s['speed']['median']:.4f}{extra}",
            flush=True,
        )
    for d, vals in by_day.items():
        print(
            f"  day {d}:",
            {
                k: {
                    "loss": round(v["loss"], 4),
                    "nll": round(v["nll"], 4) if "nll" in v else None,
                    "cov95": round(v["cov95"], 3) if "cov95" in v else None,
                }
                for k, v in vals.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
