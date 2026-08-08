"""S1-S4: model-class / N_train / seed sweeps and the learner-free Bayes bound.

PREREG_S sha256 230cb185...1d70. Run via PRODUCTION_GUIDE.md.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer, StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from core import (EPS_THRESH, M_GRID, MLP_KW, N_TEST_PER_R, N_TRAIN,  # noqa: E402
                  Q_MAX, Q_MIN, SHELL_C_SCALE, Translator, _decode, _encode,
                  k1, make_pair, r_eff, rel_err, shell_A, shell_C, test_radii)


def _mlp(hidden, seed):
    """Parent MLP_KW with only the width overridden, so 'mlp64' IS the
    parent baseline (identical solver, tol, early stopping, validation split).
    hidden_layer_sizes passed by KEYWORD: recent sklearn makes 'loss' the first
    positional parameter of MLPRegressor."""
    kw = dict(MLP_KW)
    kw["hidden_layer_sizes"] = hidden
    return MLPRegressor(random_state=seed, **kw)

OUT = "results_sweep"

# ----------------------------- S4: Bayes-optimal bound ---------------------
N_POST = 4000          # posterior samples per input draw
N_CAND = 400           # candidate predictors on the log grid
LNR_LO, LNR_HI = np.log(0.05), np.log(80.0)


def _bayes_rho_hat(s, m, rng):
    """Bayes-optimal |F| predictor given measured speed s (median rel. error)."""
    lo = max(LNR_LO, np.log(Q_MIN / (2 * np.pi * s)))
    hi = min(LNR_HI, np.log(Q_MAX / (2 * np.pi * s)))
    if hi <= lo:
        return s  # degenerate posterior -> massless dictionary value
    lnr = rng.uniform(lo, hi, N_POST)
    x = m * np.exp(lnr)
    rho = s * x * k1(x)                      # achievable targets
    cand = np.exp(np.linspace(np.log(rho.min()), np.log(rho.max()), N_CAND))
    # median over posterior of |cand/rho - 1|, vectorized (N_CAND, N_POST)
    err = np.abs(cand[:, None] / rho[None, :] - 1.0)
    return float(cand[np.argmin(np.median(err, axis=1))])


N_STAB = 400   # tabulation grid for rho_hat(s); log-log interpolated (see note)


def bayes_curve(m, seed):
    """err_Bayes(r) with no learner: pure information bound under the prior.

    rho_hat(s) is smooth and near-proportional to s, so it is tabulated on a
    log grid of N_STAB points spanning the reachable s range and interpolated
    in log-log; this is a numerical device, not a change of estimator.
    """
    rng = np.random.default_rng(90_000 + seed)
    radii = test_radii()
    s_lo = Q_MIN / (2 * np.pi * radii.max()) * 0.9
    s_hi = Q_MAX / (2 * np.pi * radii.min()) * 1.1
    s_tab = np.exp(np.linspace(np.log(s_lo), np.log(s_hi), N_STAB))
    rho_tab = np.log([_bayes_rho_hat(si, m, rng) for si in s_tab])
    ls_tab = np.log(s_tab)
    out = []
    for r0 in radii:
        q = np.exp(rng.uniform(np.log(Q_MIN), np.log(Q_MAX), N_TEST_PER_R))
        s = q / (2 * np.pi * r0)                      # |q|/(2 pi r), q > 0 wlog
        x0 = m * r0
        rho_true = s * x0 * k1(x0)
        rho_hat = np.exp(np.interp(np.log(s), ls_tab, rho_tab))
        out.append(float(np.median(np.abs(rho_hat / rho_true - 1.0))))
    return radii, np.array(out)


def run_bayes(m, seed, outdir=OUT):
    path = os.path.join(outdir, f"ckpt_BAYES_m{m:.4f}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    radii, err = bayes_curve(m, seed)
    rec = dict(kind="bayes", m=m, seed=seed, radii=radii.tolist(),
               err=err.tolist(), r_eff=r_eff(radii, err, EPS_THRESH))
    _atomic(rec, path, outdir)
    return rec


# ----------------------------- S1/S2: learners -----------------------------
class GenericTranslator(Translator):
    """Parent encoding (A1+A2) with a swappable regressor."""

    def __init__(self, seed, kind="mlp64"):
        self.inx = StandardScaler()
        self.outx = QuantileTransformer(output_distribution="normal",
                                        subsample=200_000, random_state=seed)
        self.kind = kind
        self._mk = {
            "mlp32": lambda: _mlp((32, 32), seed),
            "mlp64": lambda: _mlp((64, 64), seed),
            "mlp128": lambda: _mlp((128, 128, 128), seed),
            "knn": lambda: KNeighborsRegressor(n_neighbors=25),
            "hgb": lambda: [HistGradientBoostingRegressor(max_iter=300,
                                                          random_state=seed)
                            for _ in range(3)],
        }[kind]

    def fit(self, x, y):
        self._ny = y.shape[1]
        X = self.inx.fit_transform(_encode(x))
        Y = self.outx.fit_transform(_encode(y))
        self.model = self._mk()
        if self.kind == "hgb":
            for j, mdl in enumerate(self.model):
                mdl.fit(X, Y[:, j])
        else:
            self.model.fit(X, Y)
        return self

    def predict(self, x):
        X = self.inx.transform(_encode(x))
        if self.kind == "hgb":
            P = np.column_stack([mdl.predict(X) for mdl in self.model])
        else:
            P = self.model.predict(X)
        return _decode(self.outx.inverse_transform(P), self._ny)


def _atomic(rec, path, outdir):
    os.makedirs(outdir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=outdir)
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)


def run_sweep(kind, m, seed, n_train=N_TRAIN, outdir=OUT):
    tag = f"{kind}_n{n_train}_m{m:.4f}_s{seed}"
    path = os.path.join(outdir, f"ckpt_SW_{tag}.json")
    if os.path.exists(path):
        return json.load(open(path))

    rng = np.random.default_rng(70_000 + seed * 100 + n_train // 1000)
    xa, xt, _ = make_pair(rng, n_train, "AC", m)
    tr = GenericTranslator(seed, kind).fit(xa, xt)

    rng_t = np.random.default_rng(80_000 + seed)
    radii = test_radii()
    med = []
    for r0 in radii:
        n = N_TEST_PER_R
        q = np.exp(rng_t.uniform(np.log(Q_MIN), np.log(Q_MAX), n))
        q *= rng_t.choice([-1.0, 1.0], n)
        th = rng_t.uniform(0, 2 * np.pi, n)
        r = np.full(n, r0)
        med.append(float(np.median(rel_err(tr.predict(shell_A(q, r, th)),
                                           shell_C(q, r, th, m)))))
    med = np.array(med)
    rec = dict(kind=kind, n_train=n_train, m=m, seed=seed,
               radii=radii.tolist(), err=med.tolist(),
               r_eff=r_eff(radii, med, EPS_THRESH))
    _atomic(rec, path, outdir)
    return rec


# ----------------------------- CLI ----------------------------------------
if __name__ == "__main__":
    cmd = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if cmd == "bayes":                      # S4
        idxs = list(map(int, sys.argv[2:])) or list(range(8))
        for i in idxs:
            for s in (0, 1, 2):
                r = run_bayes(float(M_GRID[i]), s)
                print(f"BAYES m={r['m']:.4f} s={s} R_eff={r['r_eff']}")
    elif cmd == "learner":                  # S1: learner m_idx...
        kind = sys.argv[2]
        for i in map(int, sys.argv[3:]):
            for s in (0, 1, 2):
                r = run_sweep(kind, float(M_GRID[i]), s)
                print(f"{kind} m={r['m']:.4f} s={s} R_eff={r['r_eff']}")
    elif cmd == "ntrain":                   # S2: ntrain N m_idx...
        n = int(sys.argv[2])
        for i in map(int, sys.argv[3:]):
            for s in (0, 1, 2):
                r = run_sweep("mlp64", float(M_GRID[i]), s, n_train=n)
                print(f"N={n} m={r['m']:.4f} s={s} R_eff={r['r_eff']}")
    elif cmd == "seeds":                    # S3: seeds m_idx...
        from core import run_one
        for i in map(int, sys.argv[2:]):
            for s in range(3, 10):
                r = run_one("AC", float(M_GRID[i]), s, "results")
                print(f"seed{s} m={r['m']:.4f} R_eff={r['r_eff']['0.20']}")
