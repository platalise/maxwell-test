"""Experiment B — Maxwell test. Core: domains, disguises, translators.

All protocol constants mirror PREREG.md (sha256 03bd9f26...5787).
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
from scipy.special import k1
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# ----------------------------- protocol constants (PREREG §2–§4) ----------
R_MIN, R_MAX = 0.05, 80.0
Q_MIN, Q_MAX = 0.3, 3.0
EPS0 = 0.31          # domain-B unit system
SHELL_A_SCALE = 3.7  # domain-A speed unit
SHELL_B_SCALE = 0.25
SHELL_C_SCALE = 1.6
N_TRAIN = 20_000
N_TEST_PER_R = 400
N_TEST_RADII = 60
EPS_THRESH = 0.20
EPS_ROBUST = (0.10, 0.30)
M_GRID = np.logspace(np.log10(0.05), np.log10(1.55), 8)
SEEDS = (0, 1, 2)
MLP_KW = dict(hidden_layer_sizes=(64, 64), activation="tanh", solver="adam",
              max_iter=400, early_stopping=True, validation_fraction=0.1,
              n_iter_no_change=20, tol=1e-6)


# ----------------------------- sampling -----------------------------------
def sample_config(rng, n):
    """Random (q, r, theta): signed log-uniform strength, log-uniform radius."""
    q = np.exp(rng.uniform(np.log(Q_MIN), np.log(Q_MAX), n))
    q *= rng.choice([-1.0, 1.0], n)
    r = np.exp(rng.uniform(np.log(R_MIN), np.log(R_MAX), n))
    th = rng.uniform(0.0, 2.0 * np.pi, n)
    return q, r, th


# ----------------------------- physical fields ----------------------------
def field_A(q, r, th):
    """Potential-flow velocity of a 2D source: u = (q/2πr) r̂."""
    mag = q / (2.0 * np.pi * r)
    return mag * np.cos(th), mag * np.sin(th)


def field_B(q, r, th):
    """2D line-charge field: E = (q/2πε0 r) r̂."""
    mag = q / (2.0 * np.pi * EPS0 * r)
    return mag * np.cos(th), mag * np.sin(th)


L_BIH = 0.01  # biharmonic gauge (PREREG_D)


def field_D(q, r, th):
    """Biharmonic slope field: |S| = q r (2 ln(r/L) + 1)/8pi (sign-definite on range)."""
    mag = q * r * (2.0 * np.log(r / L_BIH) + 1.0) / (8.0 * np.pi)
    return mag * np.cos(th), mag * np.sin(th)


def shell_D(q, r, th):
    sx, sy = field_D(q, r, th)
    return np.column_stack([0.9 * sx, 0.9 * sy])


def field_C(q, r, th, m):
    """Screened Poisson force F = -∇φ, φ = q K0(mr)/2π → |F| = q m K1(mr)/2π."""
    mag = q * m * k1(m * r) / (2.0 * np.pi)
    return mag * np.cos(th), mag * np.sin(th)


# ----------------------------- disguised representations ------------------
def shell_A(q, r, th):
    """[ln(3.7|u|), cos α, sin α] — log-speed + heading (nonlinear shell)."""
    ux, uy = field_A(q, r, th)
    s = np.hypot(ux, uy)
    al = np.arctan2(uy, ux)
    return np.column_stack([np.log(SHELL_A_SCALE * s), np.cos(al), np.sin(al)])


def shell_B(q, r, th):
    ex, ey = field_B(q, r, th)
    return np.column_stack([-SHELL_B_SCALE * ex, SHELL_B_SCALE * ey])


def shell_C(q, r, th, m):
    fx, fy = field_C(q, r, th, m)
    return np.column_stack([SHELL_C_SCALE * fx, -SHELL_C_SCALE * fy])


def make_pair(rng, n, pair, m=None):
    """Paired (X_A, X_target) samples plus the hidden radius (for analysis)."""
    q, r, th = sample_config(rng, n)
    xa = shell_A(q, r, th)
    if pair == "AB":
        xt = shell_B(q, r, th)
    elif pair == "AC":
        xt = shell_C(q, r, th, m)
    elif pair == "AD":
        xt = shell_D(q, r, th)
    else:
        raise ValueError(pair)
    return xa, xt, r


# ----------------------------- translator ---------------------------------
def _encode(v):
    """Amendment A1: 2-component disguised vectors -> (ln|y|, cos, sin).
    3-component (domain A, already log-polar) passes through unchanged."""
    if v.shape[1] == 3:
        return v
    rho = np.linalg.norm(v, axis=1)
    psi = np.arctan2(v[:, 1], v[:, 0])
    return np.column_stack([np.log(rho + 1e-300), np.cos(psi), np.sin(psi)])


def _decode(z, ncols):
    if ncols == 3:
        return z
    rho = np.exp(z[:, 0])
    c, s = z[:, 1], z[:, 2]
    nrm = np.hypot(c, s) + 1e-12
    return np.column_stack([rho * c / nrm, rho * s / nrm])


class Translator:
    """Standardized MLP regressor on log-polar encodings (PREREG §3 + A1)."""

    def __init__(self, seed):
        self.inx = StandardScaler()
        # Amendment A2: gaussianize output density so the low-conditional-
        # variance (information-rich) region gets a fair share of the loss.
        self.outx = QuantileTransformer(output_distribution="normal",
                                        subsample=N_TRAIN, random_state=seed)
        self.mlp = MLPRegressor(random_state=seed, **MLP_KW)

    def fit(self, x, y):
        self._ny = y.shape[1]
        self.mlp.fit(self.inx.fit_transform(_encode(x)),
                     self.outx.fit_transform(_encode(y)))
        return self

    def predict(self, x):
        z = self.outx.inverse_transform(
            self.mlp.predict(self.inx.transform(_encode(x))))
        return _decode(z, self._ny)


def rel_err(yhat, y):
    return np.linalg.norm(yhat - y, axis=1) / (np.linalg.norm(y, axis=1) + 1e-12)


# ----------------------------- error curve & R_eff -------------------------
def test_radii():
    return np.logspace(np.log10(R_MIN), np.log10(R_MAX), N_TEST_RADII)


def error_curve(fwd, bwd, rng, pair, m=None):
    """median rel. error vs r for forward map and A→X→A cycle."""
    radii = test_radii()
    med_f, med_c = [], []
    for r0 in radii:
        n = N_TEST_PER_R
        q = np.exp(rng.uniform(np.log(Q_MIN), np.log(Q_MAX), n))
        q *= rng.choice([-1.0, 1.0], n)
        th = rng.uniform(0.0, 2.0 * np.pi, n)
        r = np.full(n, r0)
        xa = shell_A(q, r, th)
        xt = (shell_B(q, r, th) if pair == "AB" else
              shell_D(q, r, th) if pair == "AD" else shell_C(q, r, th, m))
        yh = fwd.predict(xa)
        med_f.append(float(np.median(rel_err(yh, xt))))
        med_c.append(float(np.median(rel_err(bwd.predict(yh), xa))))
    return radii, np.array(med_f), np.array(med_c)


def medfilt3_log(y):
    """3-point median filter (PREREG §4 smoothing; grid already log-spaced)."""
    z = y.copy()
    for i in range(1, len(y) - 1):
        z[i] = np.median(y[i - 1:i + 2])
    return z


def r_eff(radii, err, eps):
    """Smallest r where smoothed err crosses eps upward; log-interp; None=censored."""
    e = medfilt3_log(err)
    for i in range(1, len(e)):
        if e[i - 1] < eps <= e[i]:
            lr = np.interp(eps, [e[i - 1], e[i]],
                           [np.log(radii[i - 1]), np.log(radii[i])])
            return float(np.exp(lr))
    if e[0] >= eps:
        return float(radii[0])
    return None  # censored at R_MAX


# ----------------------------- one run, checkpointed -----------------------
def run_one(pair, m, seed, outdir):
    tag = f"{pair}_m{m:.4f}_s{seed}" if m is not None else f"{pair}_s{seed}"
    path = os.path.join(outdir, f"ckpt_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    rng = np.random.default_rng(10_000 + seed * 100 + (0 if m is None else 1))
    xa, xt, _ = make_pair(rng, N_TRAIN, pair, m)
    fwd = Translator(seed).fit(xa, xt)
    bwd = Translator(seed + 777).fit(xt, xa)

    rng_test = np.random.default_rng(20_000 + seed)
    radii, ef, ec = error_curve(fwd, bwd, rng_test, pair, m)

    rec = dict(pair=pair, m=m, seed=seed,
               radii=radii.tolist(), err_fwd=ef.tolist(), err_cyc=ec.tolist(),
               r_eff={f"{eps:.2f}": r_eff(radii, ef, eps)
                      for eps in (EPS_THRESH, *EPS_ROBUST)},
               r_eff_cyc=r_eff(radii, ec, EPS_THRESH),
               median_err_full=float(np.median(ef)),
               max_err_full=float(np.max(medfilt3_log(ef))),
               n_iter=int(fwd.mlp.n_iter_))
    fd, tmp = tempfile.mkstemp(dir=outdir)
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)  # atomic
    return rec
