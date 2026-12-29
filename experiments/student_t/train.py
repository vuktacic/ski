"""Track 0: Heavy-tailed, mirror-equivariant GPS path reconstruction.

Systematically tests principled upgrades over the v1 Gaussian MLP baseline on
the exact frozen Slopes train/validation split (keeping the 3-day test split
untouched until a single winner is locked):
  1. Exact left-right mirror symmetry augmentation & equivariant inference
  2. Multivariate Student-t full-covariance likelihood (heavy-tailed GPS errors)
  3. Residual MLP with LayerNorm + SiLU + AdamW + cosine LR
  4. Polar-velocity + Cubic-Hermite residual anchor
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
from scipy.stats import f as f_dist
from torch import nn

from local_paths import RECONSTRUCTION
from masking import examples, tracks
from reconstruct import polar_velocity

from ..grid.train import Grid, NAMES, evaluate, pool, save
from ..probability.reliability import bands, reversal
from ..probability.train import FLOOR, factor, nll as gaussian_nll

OUT = RECONSTRUCTION / "student_t"
SEEDS = (2026, 2027, 2028, 2029, 2030)
# Odd-parity input indices under left-right mirror reflection:
# x = [T, d.x, d.y, u, v.x, v.y, dt_p, bp.x, bp.y, dt_n, bn.x, bn.y, f, (dz, grade)]
OBS_FLIP_IDX = (2, 5, 8, 11)
TARGET_FLIP_IDX = (1, 3)


def mirror_x(x):
    m = x.clone()
    for i in OBS_FLIP_IDX:
        if i < m.shape[-1]:
            m[..., i] = -m[..., i]
    return m


def mirror_y(y):
    m = y.clone()
    for i in TARGET_FLIP_IDX:
        m[..., i] = -m[..., i]
    return m


def mirror_cov(cov):
    """Reflect a (..., 4, 4) covariance matrix under S = diag(+1, -1, +1, -1)."""
    s = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=cov.dtype, device=cov.device)
    return cov * (s[:, None] * s[None, :])


def student_t_nll(raw, y, df_param):
    """4D Multivariate Student-t negative log-likelihood with scale-tril L."""
    d = 4
    L = factor(raw)
    delta = y - raw[:, :4]
    z = torch.linalg.solve_triangular(L, delta.unsqueeze(-1), upper=False).squeeze(-1)
    maha = z.square().sum(dim=1)
    nu = 2.0 + nn.functional.softplus(df_param)  # > 2 so covariance exists
    log_det = L.diagonal(dim1=1, dim2=2).log().sum(dim=1)
    c = (
        torch.lgamma(0.5 * nu)
        - torch.lgamma(0.5 * (nu + d))
        + 0.5 * d * (torch.log(nu) + math.log(math.pi))
    )
    return c + log_det + 0.5 * (nu + d) * torch.log1p(maha / nu)


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.block(x)


class ReconNet(nn.Module):
    def __init__(self, in_dim, width=128, depth=3, arch="resmlp", dist="student_t"):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.arch = arch
        self.dist = dist
        if arch == "mlp":
            layers = [nn.Linear(in_dim, width), nn.ReLU()]
            for _ in range(depth - 1):
                layers.extend([nn.Linear(width, width), nn.ReLU()])
            self.body = nn.Sequential(*layers)
        elif arch == "resmlp":
            self.body = nn.Sequential(
                nn.Linear(in_dim, width),
                *[ResBlock(width) for _ in range(depth)],
                nn.LayerNorm(width),
                nn.SiLU(),
            )
        else:
            raise ValueError(f"Unknown arch {arch}")
        self.head = nn.Linear(width, 14)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.bias[4:8].fill_(math.log(math.expm1(1.0 - FLOOR)))
        # Learnable degrees of freedom parameter (init nu ~= 5.0)
        self.df_param = nn.Parameter(torch.tensor(math.log(math.expm1(3.0))))

    def forward(self, x):
        return self.head(self.body(x))


def polar_baseline(x_raw, b_cart):
    """Replace Cartesian linear velocity baseline with exact polar velocity."""
    out = b_cart.clone()
    vel = [polar_velocity(row[3], complex(*row[4:6]), row[12]) for row in x_raw.tolist()]
    out[:, 2:] = torch.tensor([[v.real, v.imag] for v in vel], dtype=b_cart.dtype)
    return out


def predict_equivariant(net, x_norm, x_norm_mirror, mirror_eval=True):
    """Return physical-space (in standardized target coords) mean and Cholesky L."""
    raw = net(x_norm).double()
    mu = raw[:, :4]
    L = factor(raw)
    if not mirror_eval:
        return mu, L
    raw_m = net(x_norm_mirror).double()
    mu_m = mirror_y(raw_m[:, :4])
    L_m = factor(raw_m)
    cov = L @ L.transpose(1, 2)
    cov_m = mirror_cov(L_m @ L_m.transpose(1, 2))
    # Exact moment-matched mixture of f(x) and mirror(f(mirror(x)))
    mu_avg = 0.5 * (mu + mu_m)
    diff = 0.5 * (mu - mu_m)
    cov_avg = 0.5 * (cov + cov_m) + diff.unsqueeze(2) * diff.unsqueeze(1)
    # Small jitter for numerical Cholesky stability
    eye = torch.eye(4, dtype=torch.double, device=cov_avg.device).unsqueeze(0)
    L_avg = torch.linalg.cholesky(cov_avg + 1e-9 * eye)
    return mu_avg, L_avg


def joint_coverage_and_risk(mu_phys, L_phys, truth, x_raw, w, nu=None):
    """Evaluate exact 4D joint coverage (chi2 for Gaussian, F(4,nu) for Student-t)
    and heading-risk quintile ranking on validation."""
    delta = truth - mu_phys
    z = torch.linalg.solve_triangular(L_phys, delta.unsqueeze(2), upper=False).squeeze(2)
    maha = z.square().sum(1)
    if nu is None:
        half = maha / 2.0
        percentile = 1.0 - (1.0 + half) * (-half).exp()
    else:
        percentile = torch.from_numpy(f_dist.cdf((maha / 4.0).numpy(), 4.0, float(nu)))

    # Heading risk proxy: lateral velocity std / predicted speed (radians -> degrees)
    cov_v = (L_phys @ L_phys.transpose(1, 2))[:, 2:, 2:]
    v = mu_phys[:, 2:]
    sp = v.norm(dim=1).clamp_min(0.5)
    perp = torch.stack([-v[:, 1], v[:, 0]], dim=1) / sp[:, None]
    lat_var = (perp[:, None, :] @ cov_v @ perp[:, :, None]).squeeze(-1).squeeze(-1).clamp_min(1e-12)
    if nu is not None and nu > 2.0:
        lat_var = lat_var * (nu / (nu - 2.0))
    risk_deg = (lat_var.sqrt() / sp).rad2deg()

    def ang(vec):
        return torch.atan2(vec[:, 1], vec[:, 0]).rad2deg()

    err = ((ang(mu_phys[:, 2:]) - ang(truth[:, 2:]) + 180) % 360 - 180).abs()
    avg = lambda a: float(w @ a.double())
    cov50 = avg(percentile <= 0.50)
    cov80 = avg(percentile <= 0.80)
    cov95 = avg(percentile <= 0.95)
    over10 = avg(err > 10.0)
    quintiles = []
    for part in bands(risk_deg, w, n=5):
        quintiles.append(
            {
                "mae": float(part @ err.double()),
                "over10": float(part @ (err > 10.0).double()),
                "risk": float(part @ risk_deg.double()),
            }
        )
    top20_share = quintiles[-1]["over10"] * 0.2 / max(over10, 1e-12)
    # Reversal precision/recall on 2-second subset
    turn = ang(x_raw[:, 4:6])
    true_rev = reversal(ang(truth[:, 2:]), turn)
    pred_rev = reversal(ang(mu_phys[:, 2:]), turn)
    revs = {}
    for thr in (0, 2, 5):
        ref_e = true_rev.abs() > thr
        cand = pred_rev.abs() > thr
        ok = ref_e & cand & (true_rev * pred_rev > 0)
        m2 = x_raw[:, 0] < 2.5
        p_mass = float(w[cand & m2].sum())
        r_mass = float(w[ref_e & m2].sum())
        c_mass = float(w[ok & m2].sum())
        revs[str(thr)] = {
            "precision": c_mass / max(p_mass, 1e-12),
            "recall": c_mass / max(r_mass, 1e-12),
        }
    return {
        "cov50": cov50,
        "cov80": cov80,
        "cov95": cov95,
        "heading_mae": avg(err),
        "over10": over10,
        "top20_over10_share": top20_share,
        "quintile_mae": [round(q["mae"], 3) for q in quintiles],
        "reversals": revs,
    }


def eval_nll_from_mu_L(mu, L, target, w, dist, nu=None):
    delta = target - mu
    z = torch.linalg.solve_triangular(L, delta.unsqueeze(2), upper=False).squeeze(2)
    maha = z.square().sum(1)
    log_det = L.diagonal(dim1=1, dim2=2).log().sum(1)
    if dist == "gaussian":
        per = 0.5 * maha + log_det + 2.0 * math.log(2.0 * math.pi)
    else:
        nu_t = torch.tensor(float(nu), dtype=torch.double)
        c = (
            torch.lgamma(0.5 * nu_t)
            - torch.lgamma(0.5 * (nu_t + 4.0))
            + 2.0 * (torch.log(nu_t) + math.log(math.pi))
        )
        per = c + log_det + 0.5 * (nu_t + 4.0) * torch.log1p(maha / nu_t)
    return float((per * w).sum().item())


class ReconBench:
    """Loads the frozen train/val split once (matching Grid exactly)."""

    def __init__(self):
        self.grid = Grid()
        tr = list(tracks("train"))
        parts = [pool(tr, k) for k in self.grid.keys]
        self.x_tr_raw, self.b_tr_cart, self.y_tr_cart = [
            torch.cat(z) for z in zip(*parts)
        ]
        self.x_va_raw = torch.cat([v[0] for v in self.grid.val.values()])
        self.b_va_cart = self.grid.b
        self.truth_va = self.grid.truth
        self.b_tr_polar = polar_baseline(self.x_tr_raw, self.b_tr_cart)
        self.b_va_polar = polar_baseline(self.x_va_raw, self.b_va_cart)
        self.y_tr_polar = (self.b_tr_cart + self.y_tr_cart) - self.b_tr_polar
        self.y_va_polar = self.truth_va - self.b_va_polar

        # Precompute training pattern weights
        w_tr = torch.cat(
            [
                torch.full((n,), q / n, dtype=torch.double)
                for n, q in zip(self.grid.lengths, self.grid.q)
            ]
        )
        self.w_tr = w_tr / w_tr.sum()
        self.w_va = self.grid.vw.cpu().double()

    def fit_one(self, cfg, seed):
        d = 13 + "ABC".index(cfg["variant"])
        use_polar = cfg["polar_base"]
        use_mirror = cfg["mirror"]
        dist = cfg["dist"]
        arch = cfg["arch"]
        width = cfg["width"]
        depth = cfg["depth"]
        wd = cfg["wd"]

        x_tr_raw = self.x_tr_raw[:, :d]
        x_va_raw = self.x_va_raw[:, :d]
        y_tr_raw = self.y_tr_polar if use_polar else self.y_tr_cart
        b_va = self.b_va_polar if use_polar else self.b_va_cart
        y_va_raw = self.y_va_polar if use_polar else (self.truth_va - self.b_va_cart)

        # Symmetric normalization stats when mirror=True so odd features have exact zero mean
        if use_mirror:
            x_aug = torch.cat([x_tr_raw, mirror_x(x_tr_raw)], dim=0)
            y_aug = torch.cat([y_tr_raw, mirror_y(y_tr_raw)], dim=0)
            w_aug = torch.cat([self.w_tr, self.w_tr], dim=0) * 0.5
            mu = (x_aug * w_aug[:, None]).sum(0)
            sd = ((x_aug - mu).square() * w_aug[:, None]).sum(0).sqrt().clamp_min(1e-8)
            c = (y_aug * w_aug[:, None]).sum(0)
            s = ((y_aug - c).square() * w_aug[:, None]).sum(0).sqrt().clamp_min(1e-8)
        else:
            mu = (x_tr_raw * self.w_tr[:, None]).sum(0)
            sd = ((x_tr_raw - mu).square() * self.w_tr[:, None]).sum(0).sqrt().clamp_min(1e-8)
            c = (y_tr_raw * self.w_tr[:, None]).sum(0)
            s = ((y_tr_raw - c).square() * self.w_tr[:, None]).sum(0).sqrt().clamp_min(1e-8)

        x_tr = ((x_tr_raw - mu) / sd).float().cuda()
        x_tr_m = ((mirror_x(x_tr_raw) - mu) / sd).float().cuda()
        y_tr = ((y_tr_raw - c) / s).float().cuda()
        y_tr_m = ((mirror_y(y_tr_raw) - c) / s).float().cuda()

        x_va = ((x_va_raw - mu) / sd).float().cuda()
        x_va_m = ((mirror_x(x_va_raw) - mu) / sd).float().cuda()
        y_va = ((y_va_raw - c) / s).float().cuda()
        vw = self.grid.vw
        offset = s.log().sum().item()

        orders = self.grid.orders(seed)
        torch.manual_seed(seed)
        net = ReconNet(d, width=width, depth=depth, arch=arch, dist=dist).cuda()
        epochs = cfg.get("epochs", 100)
        opt = (
            torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=wd)
            if wd > 0
            else torch.optim.Adam(net.parameters(), lr=cfg["lr"])
        )
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            if cfg.get("cosine", False)
            else None
        )

        best = math.inf
        chosen = 0
        state = None
        t0 = time.perf_counter()

        for epoch, order in enumerate(orders[:epochs], 1):
            net.train()
            for ids in order.split(256):
                if use_mirror:
                    bx = torch.cat([x_tr[ids], x_tr_m[ids]], dim=0)
                    by = torch.cat([y_tr[ids], y_tr_m[ids]], dim=0)
                else:
                    bx, by = x_tr[ids], y_tr[ids]
                opt.zero_grad(set_to_none=True)
                raw = net(bx)
                if dist == "gaussian":
                    loss = gaussian_nll(raw, by).mean()
                else:
                    loss = student_t_nll(raw, by, net.df_param).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if sched is not None:
                sched.step()

            net.eval()
            with torch.no_grad():
                vraw = net(x_va)
                if dist == "gaussian":
                    vloss = (gaussian_nll(vraw, y_va) * vw).sum().item() + offset
                else:
                    vloss = (student_t_nll(vraw, y_va, net.df_param) * vw).sum().item() + offset
                if vloss < best:
                    best, chosen = vloss, epoch
                    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                if not cfg.get("cosine", False) and epoch - chosen >= 15:
                    break

        seconds = time.perf_counter() - t0
        net.load_state_dict(state)
        net.eval()
        nu_val = (
            float((2.0 + nn.functional.softplus(net.df_param)).item())
            if dist == "student_t"
            else None
        )

        with torch.no_grad():
            mu_std, L_std = predict_equivariant(net, x_va, x_va_m, mirror_eval=use_mirror)
            mu_std, L_std = mu_std.cpu(), L_std.cpu()

        # Convert standardized residual space -> physical space
        mu_phys = b_va + mu_std * s + c
        L_phys = s[None, :, None] * L_std
        nll_val = eval_nll_from_mu_L(mu_phys, L_phys, self.truth_va, self.w_va, dist, nu=nu_val)

        det = evaluate(
            mu_phys, self.truth_va, self.grid.scales, self.grid.val, self.grid.q
        )
        cal = joint_coverage_and_risk(
            mu_phys, L_phys, self.truth_va, self.x_va_raw, self.w_va, nu=nu_val
        )
        ck = {
            **self.grid.info,
            "cfg": cfg,
            "columns": NAMES[:d],
            "mu": mu,
            "sd": sd,
            "center": c,
            "spread": s,
            "seed": seed,
            "epoch": chosen,
            "nu": nu_val,
            "state": state,
        }
        rec = dict(
            cfg=cfg,
            seed=seed,
            epoch=chosen,
            seconds=round(seconds, 2),
            params=sum(p.numel() for p in net.parameters()),
            nll=nll_val,
            nu=nu_val,
            loss=det["loss"],
            pos_med=det["position"]["median"],
            pos_p90=det["position"]["p90"],
            pos_rms=det["position"]["rms"],
            vel_med=det["velocity"]["median"],
            vel_rms=det["velocity"]["rms"],
            speed_med=det["speed"]["median"],
            head_med=det["heading"]["median"],
            **cal,
        )
        return rec, ck


EXPERIMENTS = [
    ("01_gauss_v1", dict(variant="A", arch="mlp", depth=3, width=128, dist="gaussian", mirror=False, polar_base=False, wd=0.0, lr=1e-3, cosine=False)),
    ("02_gauss_mirror", dict(variant="A", arch="mlp", depth=3, width=128, dist="gaussian", mirror=True, polar_base=False, wd=0.0, lr=1e-3, cosine=False)),
    ("03_student_t", dict(variant="A", arch="mlp", depth=3, width=128, dist="student_t", mirror=True, polar_base=False, wd=0.0, lr=1e-3, cosine=False)),
    ("04_st_resmlp", dict(variant="A", arch="resmlp", depth=3, width=128, dist="student_t", mirror=True, polar_base=False, wd=1e-4, lr=1e-3, cosine=True)),
    ("05_st_polar", dict(variant="A", arch="resmlp", depth=3, width=128, dist="student_t", mirror=True, polar_base=True, wd=1e-4, lr=1e-3, cosine=True)),
    ("06_st_polar_B", dict(variant="B", arch="resmlp", depth=3, width=128, dist="student_t", mirror=True, polar_base=True, wd=1e-4, lr=1e-3, cosine=True)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    bench = ReconBench()
    # Also compute exact Cubic+Polar baseline on validation for reference
    base_polar = evaluate(
        bench.b_va_polar, bench.truth_va, bench.grid.scales, bench.grid.val, bench.grid.q
    )
    print(
        f"[baseline_polar] loss={base_polar['loss']:.4f} "
        f"pos={base_polar['position']['median']:.4f}m (rms {base_polar['position']['rms']:.4f}) "
        f"vel={base_polar['velocity']['median']:.4f}m/s head={base_polar['heading']['median']:.3f}deg "
        f"sp={base_polar['speed']['median']:.4f}",
        flush=True,
    )

    summary = {"baseline_polar": {
        "loss": base_polar["loss"],
        "pos_med": base_polar["position"]["median"],
        "pos_rms": base_polar["position"]["rms"],
        "vel_med": base_polar["velocity"]["median"],
        "speed_med": base_polar["speed"]["median"],
        "head_med": base_polar["heading"]["median"],
    }}
    seeds = SEEDS[: args.seeds]
    for name, cfg in EXPERIMENTS:
        runs_rec = []
        cks = {}
        for s in seeds:
            rec, ck = bench.fit_one(cfg, s)
            runs_rec.append(rec)
            cks[s] = ck
        # Save median-NLL seed checkpoint
        mid = sorted(runs_rec, key=lambda r: r["nll"])[len(runs_rec) // 2]
        ck_path = OUT / f"{name}.pt"
        torch.save(cks[mid["seed"]], ck_path)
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
        agg["nll_sd"] = round(statistics.stdev(r["nll"] for r in runs_rec), 5) if len(runs_rec) > 1 else 0.0
        agg["nu"] = round(statistics.mean(r["nu"] for r in runs_rec), 3) if mid["nu"] is not None else None
        agg["median_seed"] = mid["seed"]
        agg["sha256"] = hashlib.sha256(ck_path.read_bytes()).hexdigest()
        agg["quintile_mae_mid"] = mid["quintile_mae"]
        agg["reversals_mid"] = mid["reversals"]
        summary[name] = agg
        save(OUT / f"{name}.json", {"summary": agg, "seeds": runs_rec})
        save(OUT / "summary.json", summary)
        print(
            f"[{name}] nll={agg['nll']:.4f}±{agg['nll_sd']:.4f} nu={agg['nu']} "
            f"loss={agg['loss']:.4f} pos={agg['pos_med']:.4f}m (rms {agg['pos_rms']:.4f}) "
            f"vel={agg['vel_med']:.4f} head={agg['head_med']:.3f}° sp={agg['speed_med']:.4f} "
            f"cov50/95={agg['cov50']:.3f}/{agg['cov95']:.3f} top20={agg['top20_over10_share']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
