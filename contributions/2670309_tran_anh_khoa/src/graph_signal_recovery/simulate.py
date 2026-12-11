"""Synthetic ground truth on the real graphs, calibrated to the real observations (Part 4).

Truth on node positions p_i in the unit square:
    x*_i = mu + g . (p_i - centre) + sum_k a_k exp(-||p_i - c_k||^2 / (2 ell^2))   [+ optional step]
Observation:
    y_i = x*_i + N(0, sigma^2)  (+ outliers: n_out random nodes shifted by +-U(out_lo, out_hi))

Calibration: choose (sigma, gradient, bump amplitude, ell) so that the pooled empirical semivariogram of
simulated y over the 100 real graphs matches that of the real y. This fixes the noise level and how
smooth/large the signal is, which decide the best lambda. It cannot tell outliers from a slightly
larger sigma or a rougher signal, so robustness is tested with extra scenarios rather than assumed.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, replace

import numpy as np

from .data import Problem

VARIO_BINS = np.linspace(0.0, 0.9, 10)


@dataclass(frozen=True)
class SignalParams:
    sigma: float = 0.85         # Gaussian noise sd
    gradient: float = 3.0       # |g| of the linear trend (units of y per unit of coordinate)
    bump_amp: float = 1.0       # sd of each bump amplitude a_k
    n_bumps: int = 3
    ell: float = 0.25           # bump length scale
    n_out: int = 0              # number of outliers
    out_lo: float = 2.5         # outlier shift magnitude range
    out_hi: float = 4.0
    step: float = 0.0           # height of a straight-line step (a "true edge"), 0 = none

    def to_dict(self):
        return asdict(self)


def simulate_truth(pos: np.ndarray, prm: SignalParams, rng: np.random.Generator) -> np.ndarray:
    mu = rng.uniform(18.0, 22.0)
    theta = rng.uniform(0, 2 * np.pi)
    g = prm.gradient * np.array([np.cos(theta), np.sin(theta)])
    x = mu + (pos - 0.5) @ g
    for _ in range(prm.n_bumps):
        c = rng.uniform(0.1, 0.9, 2)
        x = x + rng.normal(0, prm.bump_amp) * np.exp(-np.sum((pos - c) ** 2, 1) / (2 * prm.ell**2))
    if prm.step:
        phi = rng.uniform(0, 2 * np.pi)
        nrm = np.array([np.cos(phi), np.sin(phi)])
        off = rng.uniform(-0.15, 0.15)
        x = x + prm.step * ((pos - 0.5) @ nrm > off)
    return x


def simulate_observation(x_true, prm: SignalParams, rng: np.random.Generator):
    n = len(x_true)
    y = x_true + rng.normal(0, prm.sigma, n)
    out_idx = np.sort(rng.choice(n, prm.n_out, replace=False)) if prm.n_out else np.array([], int)
    y[out_idx] += rng.choice([-1, 1], len(out_idx)) * rng.uniform(prm.out_lo, prm.out_hi, len(out_idx))
    return y, out_idx


def simulate(problem: Problem, prm: SignalParams, rng: np.random.Generator):
    """Returns (problem with synthetic y, x_true, outlier indices)."""
    x = simulate_truth(problem.positions, prm, rng)
    y, out = simulate_observation(x, prm, rng)
    return problem.with_y(y, f"{problem.case_id}/sim"), x, out


# ------------------------------------------------------------------ semivariogram calibration
GAUSS_MEDIAN = 0.4549364231195724   # median of chi^2_1; median(diff^2/2)/this = gamma for Gaussian data


class PairIndex:
    """All node pairs of all graphs, stacked, with their distance bin."""

    def __init__(self, problems, bins=VARIO_BINS):
        I, J, K, off = [], [], [], 0
        for p in problems:
            i, j = np.triu_indices(p.n, 1)
            d = np.linalg.norm(p.positions[i] - p.positions[j], axis=1)
            I.append(i + off); J.append(j + off); K.append(np.digitize(d, bins) - 1)
            off += p.n
        self.i, self.j, self.k = map(np.concatenate, (I, J, K))
        self.nb = len(bins) - 1
        self.groups = [np.flatnonzero(self.k == b) for b in range(self.nb)]


def variogram_features(pidx: PairIndex, y_stacked):
    """Classical (mean) and robust (median-based) semivariogram per distance bin.
    Outliers inflate the mean version much more than the median version, which is what lets
    the calibration separate 'a few outliers' from 'larger Gaussian noise'."""
    g = 0.5 * (y_stacked[pidx.i] - y_stacked[pidx.j]) ** 2
    mean = np.array([g[ix].mean() for ix in pidx.groups])
    robust = np.array([np.median(g[ix]) / GAUSS_MEDIAN for ix in pidx.groups])
    return mean, robust


def calibrate(problems, reps=3, seed=0, grid=None):
    """Grid search for SignalParams whose simulated variograms (mean and median-based) best match the
    real ones; loss = mean squared log ratio over bins, both curves weighted equally."""
    grid = grid or dict(sigma=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                        gradient=[2, 3, 4, 5, 6],
                        bump_amp=[0.0, 0.5, 1.0, 1.5],
                        ell=[0.15, 0.3],
                        n_out=[0, 1, 2, 3, 4])
    pidx = PairIndex(problems)
    t_mean, t_rob = variogram_features(pidx, np.concatenate([p.y for p in problems]))
    best, table = None, []
    for vals in itertools.product(*grid.values()):
        prm = SignalParams(**dict(zip(grid.keys(), vals)))
        rng = np.random.default_rng(seed)
        loss = 0.0
        sims = []
        for _ in range(reps):
            ys = [simulate_observation(simulate_truth(p.positions, prm, rng), prm, rng)[0] for p in problems]
            sims.append(variogram_features(pidx, np.concatenate(ys)))
        s_mean = np.mean([s[0] for s in sims], 0)
        s_rob = np.mean([s[1] for s in sims], 0)
        loss = float(np.mean(np.log(s_mean / t_mean) ** 2) + np.mean(np.log(s_rob / t_rob) ** 2))
        table.append({**prm.to_dict(), "loss": loss})
        if best is None or loss < best[0]:
            best = (loss, prm, s_mean, s_rob)
    return {"params": best[1], "loss": best[0], "bins": VARIO_BINS,
            "target_mean": t_mean, "target_robust": t_rob,
            "sim_mean": best[2], "sim_robust": best[3], "table": table}


def scenarios(base: SignalParams) -> dict[str, SignalParams]:
    """The calibrated scenario plus stress tests around it. The assignment says the data contain
    'a few outliers', so S2 (calibrated + 2 outliers) is treated as the main scenario together with S1."""
    return {
        "S1_calibrated": base,
        "S2_calib_2out": replace(base, n_out=2),
        "S3_calib_5out": replace(base, n_out=5),
        "S4_low_noise": replace(base, sigma=base.sigma / 3, n_out=2),
        "S5_rough_signal": replace(base, ell=0.1, bump_amp=base.bump_amp * 1.5 + 0.5, n_out=2),
        "S6_true_step": replace(base, step=3.0, n_out=2),
    }
