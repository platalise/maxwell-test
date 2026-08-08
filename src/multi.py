"""Multi-source extension (PREREG_M, sha256 533923f8...84f7).

Reuses the parent translator (A1+A2). Pairs: MB (A->B), MC (A->C).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from core import (EPS_THRESH, N_TRAIN, Q_MAX, Q_MIN, SHELL_A_SCALE,  # noqa: E402
                  SHELL_B_SCALE, SHELL_C_SCALE, EPS0, Translator, k1,
                  medfilt3_log, r_eff, rel_err)

# ----------------------------- protocol constants (PREREG_M) ---------------
N_SRC = 3
BOX = 60.0
D_MIN_SEP = 40.0
D_LO, D_HI = 0.05, 15.0
N_TEST_PER_BIN = 400
N_D_BINS = 60
S_BINS = np.logspace(-3, 1, 41)   # 40 bins
S_MIN_COUNT = 50
M_WINDOW_MIN = 0.1334             # 6-mass fit window


def sample_positions(rng, n):
    """(n, N_SRC, 2) source positions, min pairwise separation D_MIN_SEP."""
    pos = rng.uniform(-BOX, BOX, (n, N_SRC, 2))
    while True:
        d01 = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
        d02 = np.linalg.norm(pos[:, 0] - pos[:, 2], axis=1)
        d12 = np.linalg.norm(pos[:, 1] - pos[:, 2], axis=1)
        bad = (d01 < D_MIN_SEP) | (d02 < D_MIN_SEP) | (d12 < D_MIN_SEP)
        if not bad.any():
            return pos
        pos[bad] = rng.uniform(-BOX, BOX, (int(bad.sum()), N_SRC, 2))


def sample_multi(rng, n, d_fixed=None):
    """Configurations + one sample point each. Returns (pts, pos, qs, d)."""
    pos = sample_positions(rng, n)
    qs = np.exp(rng.uniform(np.log(Q_MIN), np.log(Q_MAX), (n, N_SRC)))
    qs *= rng.choice([-1.0, 1.0], (n, N_SRC))
    idx = rng.integers(0, N_SRC, n)
    d = (np.full(n, d_fixed) if d_fixed is not None
         else np.exp(rng.uniform(np.log(D_LO), np.log(D_HI), n)))
    phi = rng.uniform(0, 2 * np.pi, n)
    anchor = pos[np.arange(n), idx]
    pts = anchor + d[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])
    return pts, pos, qs, d


def superpose(pts, pos, qs, kind, m=None):
    """Total field at pts. kind in {'A','B','C'}. Returns (n,2)."""
    dx = pts[:, None, :] - pos                       # (n, N_SRC, 2)
    r = np.linalg.norm(dx, axis=2)                   # (n, N_SRC)
    if kind == "A":
        mag = qs / (2 * np.pi * r)
    elif kind == "B":
        mag = qs / (2 * np.pi * EPS0 * r)
    else:
        mag = qs * m * k1(m * r) / (2 * np.pi)
    return np.sum((mag / r)[:, :, None] * dx, axis=1)


def shells(pts, pos, qs, m=None):
    """Disguised A input, plus B and C targets, plus |u|."""
    u = superpose(pts, pos, qs, "A")
    s = np.linalg.norm(u, axis=1)
    al = np.arctan2(u[:, 1], u[:, 0])
    xa = np.column_stack([np.log(SHELL_A_SCALE * s), np.cos(al), np.sin(al)])
    e = superpose(pts, pos, qs, "B")
    xb = np.column_stack([-SHELL_B_SCALE * e[:, 0], SHELL_B_SCALE * e[:, 1]])
    xc = None
    if m is not None:
        f = superpose(pts, pos, qs, "C", m)
        xc = np.column_stack([SHELL_C_SCALE * f[:, 0], -SHELL_C_SCALE * f[:, 1]])
    return xa, xb, xc, s


def s_eff_from_pool(s_all, err_all, eps=EPS_THRESH):
    """Median err per |u| bin; LAST downward crossing through eps (PREREG_M)."""
    med, centers = [], []
    for i in range(len(S_BINS) - 1):
        msk = (s_all >= S_BINS[i]) & (s_all < S_BINS[i + 1])
        if msk.sum() >= S_MIN_COUNT:
            med.append(float(np.median(err_all[msk])))
            centers.append(float(np.sqrt(S_BINS[i] * S_BINS[i + 1])))
    med = medfilt3_log(np.array(med))
    cross = None
    for i in range(1, len(med)):
        if med[i - 1] >= eps > med[i]:
            ls = np.interp(eps, [med[i], med[i - 1]],
                           [np.log(centers[i]), np.log(centers[i - 1])])
            cross = float(np.exp(ls))
    return cross, centers, med.tolist()


def run_multi(pair, m, seed, outdir="results"):
    tag = f"{pair}_m{m:.4f}_s{seed}" if m is not None else f"{pair}_s{seed}"
    path = os.path.join(outdir, f"ckpt_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    rng = np.random.default_rng(50_000 + seed * 100 + (0 if m is None else 1))
    pts, pos, qs, _ = sample_multi(rng, N_TRAIN)
    xa, xb, xc, _ = shells(pts, pos, qs, m)
    xt = xb if pair == "MB" else xc
    fwd = Translator(seed).fit(xa, xt)

    rng_t = np.random.default_rng(60_000 + seed)
    d_grid = np.logspace(np.log10(D_LO), np.log10(D_HI), N_D_BINS)
    med_d, s_pool, e_pool = [], [], []
    for d0 in d_grid:
        pts, pos, qs, _ = sample_multi(rng_t, N_TEST_PER_BIN, d_fixed=d0)
        xa, xb, xc, s = shells(pts, pos, qs, m)
        e = rel_err(fwd.predict(xa), xb if pair == "MB" else xc)
        med_d.append(float(np.median(e)))
        s_pool.append(s)
        e_pool.append(e)
    med_d = np.array(med_d)
    se, s_centers, s_med = s_eff_from_pool(np.concatenate(s_pool),
                                           np.concatenate(e_pool))
    rec = dict(pair=pair, m=m, seed=seed, d_grid=d_grid.tolist(),
               err_d=med_d.tolist(),
               r_eff=r_eff(d_grid, med_d, EPS_THRESH),
               s_eff=se, s_centers=s_centers, err_s=s_med,
               median_err_full=float(np.median(med_d)),
               n_iter=int(fwd.mlp.n_iter_))
    fd, tmp = tempfile.mkstemp(dir=outdir)
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)
    return rec


if __name__ == "__main__":
    from core import M_GRID, SEEDS
    mode = sys.argv[1]
    if mode == "smoke":
        for pr, mm in [("MB", None), ("MC", float(M_GRID[3]))]:
            r = run_multi(pr, mm, 0, "results_smoke")
            print(pr, mm, "R_eff:", r["r_eff"], "s_eff:", r["s_eff"],
                  "med:", round(r["median_err_full"], 4))
    elif mode == "MB":
        for s in SEEDS:
            r = run_multi("MB", None, s)
            print("MB", s, "R_eff:", r["r_eff"], "med:", round(r["median_err_full"], 4))
    elif mode == "MC":
        for idx in map(int, sys.argv[2:]):
            for s in SEEDS:
                r = run_multi("MC", float(M_GRID[idx]), s)
                print(f"MC m={r['m']:.4f} s={s} R_eff={r['r_eff']} s_eff={r['s_eff']}")
