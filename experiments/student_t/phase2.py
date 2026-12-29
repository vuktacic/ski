"""Track 0 Phase 2: Regularization, kinematic features, and 5-seed Deep Ensembles
for heavy-tailed mirror-equivariant GPS path reconstruction (validation only).
"""

import hashlib
import json
import math
import statistics
import time

import torch
from scipy.stats import f as f_dist
from torch import nn

from ..grid.train import NAMES, evaluate, save
from ..probability.train import FLOOR, factor
from .train import (
    OUT,
    SEEDS,
    ReconBench,
    eval_nll_from_mu_L,
    joint_coverage_and_risk,
    mirror_cov,
    mirror_x,
    mirror_y,
    polar_baseline,
    student_t_nll,
)

# Kinematic features derived solely from the 4 observed endpoints (P, A, B, N):
#   14: turn_angle = atan2(v.y, v.x)                          [ODD under mirror]
#   15: entry_rate = atan2(-before.y, before.x) / dt_p        [ODD under mirror]
#   16: exit_rate  = wrap(atan2(after.y, after.x) - turn) / dt_n  [ODD under mirror]
#   17: accel      = (|v| - u) / T                            [EVEN under mirror]
KIN_NAMES = ["turn_angle", "entry_rate", "exit_rate", "accel"]


def add_kinematic_features(x_raw):
    """Append 4 zero-leakage kinematic features to the 14-col B feature matrix."""
    T = x_raw[:, 0]
    u = x_raw[:, 3]
    vx, vy = x_raw[:, 4], x_raw[:, 5]
    dt_p = x_raw[:, 6].clamp_min(0.5)
    bx, by = x_raw[:, 7], x_raw[:, 8]
    dt_n = x_raw[:, 9].clamp_min(0.5)
    ax, ay = x_raw[:, 10], x_raw[:, 11]

    turn = torch.atan2(vy, vx)
    # Direction entering A: heading from P to A is 0 - atan2(by, bx) = atan2(-by, bx)
    entry_ang = torch.atan2(-by, bx)
    entry_rate = entry_ang / dt_p
    after_ang = torch.atan2(ay, ax)
    exit_diff = torch.atan2(torch.sin(after_ang - turn), torch.cos(after_ang - turn))
    exit_rate = exit_diff / dt_n
    accel = (torch.hypot(vx, vy) - u) / T.clamp_min(0.5)
    extra = torch.stack([turn, entry_rate, exit_rate, accel], dim=1)
    return torch.cat([x_raw, extra], dim=1)


def mirror_x_any(x):
    """Exact mirror reflection for 13/14-col (A/B) or 18-col (B+kin) inputs."""
    m = mirror_x(x)
    if m.shape[-1] == 18:
        for i in (14, 15, 16):
            m[..., i] = -m[..., i]
    return m


class RegResBlock(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.block(x)


class RegReconNet(nn.Module):
    def __init__(self, in_dim, width=128, depth=2, arch="resmlp", dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.arch = arch
        self.dropout = dropout
        if arch == "resmlp":
            self.body = nn.Sequential(
                nn.Linear(in_dim, width),
                *[RegResBlock(width, dropout) for _ in range(depth)],
                nn.LayerNorm(width),
                nn.SiLU(),
            )
        elif arch == "lnmlp":
            layers = []
            d = in_dim
            for _ in range(depth):
                layers.extend(
                    [nn.Linear(d, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
                )
                d = width
            self.body = nn.Sequential(*layers)
        else:
            raise ValueError(arch)
        self.head = nn.Linear(width, 14)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.bias[4:8].fill_(math.log(math.expm1(1.0 - FLOOR)))
        self.df_param = nn.Parameter(torch.tensor(math.log(math.expm1(3.0))))

    def forward(self, x):
        return self.head(self.body(x))


def predict_equivariant_any(net, x_norm, x_norm_m):
    raw = net(x_norm).double()
    mu = raw[:, :4]
    L = factor(raw)
    raw_m = net(x_norm_m).double()
    mu_m = mirror_y(raw_m[:, :4])
    L_m = factor(raw_m)
    cov = L @ L.transpose(1, 2)
    cov_m = mirror_cov(L_m @ L_m.transpose(1, 2))
    mu_avg = 0.5 * (mu + mu_m)
    diff = 0.5 * (mu - mu_m)
    cov_avg = 0.5 * (cov + cov_m) + diff.unsqueeze(2) * diff.unsqueeze(1)
    eye = torch.eye(4, dtype=torch.double, device=cov_avg.device).unsqueeze(0)
    L_avg = torch.linalg.cholesky(cov_avg + 1e-9 * eye)
    return mu_avg, L_avg


def ensemble_moment_match(mu_list, L_list, nu_list):
    """Combine M Student-t predictions (in physical space) via moment matching."""
    mus = torch.stack(mu_list, dim=0)  # (M, N, 4)
    mu_ens = mus.mean(dim=0)
    diff = mus - mu_ens.unsqueeze(0)
    covs = torch.stack([L @ L.transpose(1, 2) for L in L_list], dim=0)  # (M, N, 4, 4)
    # Convert Student-t scale matrix -> covariance using nu/(nu-2), combine with
    # epistemic variance, then convert back to scale matrix with mean nu.
    nu_ens = float(statistics.mean(nu_list))
    scale_factors = torch.tensor(
        [nu / (nu - 2.0) for nu in nu_list], dtype=torch.double
    )[:, None, None, None]
    total_cov = (covs * scale_factors).mean(dim=0) + (
        diff.unsqueeze(3) * diff.unsqueeze(2)
    ).mean(dim=0)
    scale_ens = total_cov * ((nu_ens - 2.0) / nu_ens)
    eye = torch.eye(4, dtype=torch.double).unsqueeze(0)
    L_ens = torch.linalg.cholesky(scale_ens + 1e-9 * eye)
    return mu_ens, L_ens, nu_ens


EXPERIMENTS = [
    ("07_reg_d2w128", dict(kin=False, arch="resmlp", depth=2, width=128, dropout=0.10, wd=1e-3, lr=1e-3, epochs=100)),
    ("08_reg_d2w96_do15", dict(kin=False, arch="resmlp", depth=2, width=96, dropout=0.15, wd=3e-3, lr=1e-3, epochs=100)),
    ("09_kin_d2w128", dict(kin=True, arch="resmlp", depth=2, width=128, dropout=0.10, wd=1e-3, lr=1e-3, epochs=100)),
    ("10_kin_d2w128_do15", dict(kin=True, arch="resmlp", depth=2, width=128, dropout=0.15, wd=3e-3, lr=1e-3, epochs=100)),
    ("11_kin_lnmlp", dict(kin=True, arch="lnmlp", depth=3, width=128, dropout=0.10, wd=1e-3, lr=1e-3, epochs=100)),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    bench = ReconBench()
    x_tr_14 = bench.x_tr_raw[:, :14]
    x_va_14 = bench.x_va_raw[:, :14]
    x_tr_18 = add_kinematic_features(x_tr_14)
    x_va_18 = add_kinematic_features(x_va_14)

    # Sanity check exact mirror parity of kinematic features
    torch.testing.assert_close(
        add_kinematic_features(mirror_x(x_va_14[:64])),
        mirror_x_any(x_va_18[:64]),
        atol=1e-6,
        rtol=1e-6,
    )

    summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}

    for name, cfg in EXPERIMENTS:
        x_tr_raw = x_tr_18 if cfg["kin"] else x_tr_14
        x_va_raw = x_va_18 if cfg["kin"] else x_va_14
        y_tr_raw = bench.y_tr_polar
        b_va = bench.b_va_polar
        y_va_raw = bench.y_va_polar
        cols = NAMES[:14] + (KIN_NAMES if cfg["kin"] else [])

        x_aug = torch.cat([x_tr_raw, mirror_x_any(x_tr_raw)], dim=0)
        y_aug = torch.cat([y_tr_raw, mirror_y(y_tr_raw)], dim=0)
        w_aug = torch.cat([bench.w_tr, bench.w_tr], dim=0) * 0.5
        mu = (x_aug * w_aug[:, None]).sum(0)
        sd = ((x_aug - mu).square() * w_aug[:, None]).sum(0).sqrt().clamp_min(1e-8)
        c = (y_aug * w_aug[:, None]).sum(0)
        s = ((y_aug - c).square() * w_aug[:, None]).sum(0).sqrt().clamp_min(1e-8)

        x_tr = ((x_tr_raw - mu) / sd).float().cuda()
        x_tr_m = ((mirror_x_any(x_tr_raw) - mu) / sd).float().cuda()
        y_tr = ((y_tr_raw - c) / s).float().cuda()
        y_tr_m = ((mirror_y(y_tr_raw) - c) / s).float().cuda()

        x_va = ((x_va_raw - mu) / sd).float().cuda()
        x_va_m = ((mirror_x_any(x_va_raw) - mu) / sd).float().cuda()
        y_va = ((y_va_raw - c) / s).float().cuda()
        vw = bench.grid.vw
        offset = s.log().sum().item()

        runs_rec = []
        mu_list, L_list, nu_list, states = [], [], [], {}

        for seed in SEEDS:
            orders = bench.grid.orders(seed)
            torch.manual_seed(seed)
            net = RegReconNet(
                x_tr.shape[1],
                width=cfg["width"],
                depth=cfg["depth"],
                arch=cfg["arch"],
                dropout=cfg["dropout"],
            ).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

            best = math.inf
            chosen = 0
            best_state = None
            t0 = time.perf_counter()

            for epoch, order in enumerate(orders[: cfg["epochs"]], 1):
                net.train()
                for ids in order.split(256):
                    bx = torch.cat([x_tr[ids], x_tr_m[ids]], dim=0)
                    by = torch.cat([y_tr[ids], y_tr_m[ids]], dim=0)
                    opt.zero_grad(set_to_none=True)
                    loss = student_t_nll(net(bx), by, net.df_param).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step()
                sched.step()

                net.eval()
                with torch.no_grad():
                    vloss = (student_t_nll(net(x_va), y_va, net.df_param) * vw).sum().item() + offset
                    if vloss < best:
                        best, chosen = vloss, epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            sec = time.perf_counter() - t0
            net.load_state_dict(best_state)
            net.eval()
            nu_val = float((2.0 + nn.functional.softplus(net.df_param)).item())
            with torch.no_grad():
                mu_std, L_std = predict_equivariant_any(net, x_va, x_va_m)
                mu_std, L_std = mu_std.cpu(), L_std.cpu()
            mu_phys = b_va + mu_std * s + c
            L_phys = s[None, :, None] * L_std
            nll_val = eval_nll_from_mu_L(mu_phys, L_phys, bench.truth_va, bench.w_va, "student_t", nu=nu_val)
            det = evaluate(mu_phys, bench.truth_va, bench.grid.scales, bench.grid.val, bench.grid.q)
            cal = joint_coverage_and_risk(mu_phys, L_phys, bench.truth_va, bench.x_va_raw, bench.w_va, nu=nu_val)
            runs_rec.append(
                dict(
                    seed=seed,
                    epoch=chosen,
                    seconds=round(sec, 2),
                    nll=nll_val,
                    nu=nu_val,
                    loss=det["loss"],
                    pos_med=det["position"]["median"],
                    pos_rms=det["position"]["rms"],
                    vel_med=det["velocity"]["median"],
                    vel_rms=det["velocity"]["rms"],
                    speed_med=det["speed"]["median"],
                    head_med=det["heading"]["median"],
                    **cal,
                )
            )
            mu_list.append(mu_phys)
            L_list.append(L_phys)
            nu_list.append(nu_val)
            states[seed] = (best_state, chosen, nu_val)

        # Evaluate 5-seed Deep Ensemble
        mu_ens, L_ens, nu_ens = ensemble_moment_match(mu_list, L_list, nu_list)
        ens_nll = eval_nll_from_mu_L(mu_ens, L_ens, bench.truth_va, bench.w_va, "student_t", nu=nu_ens)
        ens_det = evaluate(mu_ens, bench.truth_va, bench.grid.scales, bench.grid.val, bench.grid.q)
        ens_cal = joint_coverage_and_risk(mu_ens, L_ens, bench.truth_va, bench.x_va_raw, bench.w_va, nu=nu_ens)

        # Save ensemble checkpoint bundle (all 5 seeds + normalization stats)
        ck_path = OUT / f"{name}_ens.pt"
        torch.save(
            {
                **bench.grid.info,
                "cfg": cfg,
                "columns": cols,
                "mu": mu,
                "sd": sd,
                "center": c,
                "spread": s,
                "members": [
                    {"seed": sd_i, "state": states[sd_i][0], "epoch": states[sd_i][1], "nu": states[sd_i][2]}
                    for sd_i in SEEDS
                ],
            },
            ck_path,
        )

        agg = {
            k: round(statistics.mean(r[k] for r in runs_rec), 5)
            for k in (
                "nll",
                "loss",
                "pos_med",
                "pos_rms",
                "vel_med",
                "vel_rms",
                "speed_med",
                "head_med",
                "cov50",
                "cov80",
                "cov95",
                "top20_over10_share",
            )
        }
        agg["nll_sd"] = round(statistics.stdev(r["nll"] for r in runs_rec), 5)
        agg["nu"] = round(statistics.mean(r["nu"] for r in runs_rec), 3)
        ens_rec = {
            "nll": round(ens_nll, 5),
            "nu": round(nu_ens, 3),
            "loss": round(ens_det["loss"], 5),
            "pos_med": round(ens_det["position"]["median"], 5),
            "pos_rms": round(ens_det["position"]["rms"], 5),
            "vel_med": round(ens_det["velocity"]["median"], 5),
            "vel_rms": round(ens_det["velocity"]["rms"], 5),
            "speed_med": round(ens_det["speed"]["median"], 5),
            "head_med": round(ens_det["heading"]["median"], 5),
            "cov50": round(ens_cal["cov50"], 4),
            "cov80": round(ens_cal["cov80"], 4),
            "cov95": round(ens_cal["cov95"], 4),
            "top20_over10_share": round(ens_cal["top20_over10_share"], 4),
            "quintile_mae": ens_cal["quintile_mae"],
            "reversals": ens_cal["reversals"],
            "sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
        }
        summary[name] = agg
        summary[f"{name}_ens5"] = ens_rec
        save(OUT / f"{name}.json", {"single_mean": agg, "ensemble": ens_rec, "seeds": runs_rec})
        save(OUT / "summary.json", summary)
        print(
            f"[{name}] 1-seed nll={agg['nll']:.4f}±{agg['nll_sd']:.4f} loss={agg['loss']:.4f} "
            f"pos={agg['pos_med']:.4f}m({agg['pos_rms']:.4f}) vel={agg['vel_med']:.4f} "
            f"head={agg['head_med']:.3f}° cov50/95={agg['cov50']:.3f}/{agg['cov95']:.3f}",
            flush=True,
        )
        print(
            f"[{name}_ens5] nll={ens_rec['nll']:.4f} loss={ens_rec['loss']:.4f} "
            f"pos={ens_rec['pos_med']:.4f}m({ens_rec['pos_rms']:.4f}) vel={ens_rec['vel_med']:.4f} "
            f"head={ens_rec['head_med']:.3f}° cov50/95={ens_rec['cov50']:.3f}/{ens_rec['cov95']:.3f} "
            f"top20={ens_rec['top20_over10_share']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
