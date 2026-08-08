"""S1-S5 analysis per PREREG_S (230cb185...1d70). Zero hand-typed numbers."""
import glob
import json
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import k1

sys.path.insert(0, "src")

SW = "results_sweep"
LEARNERS = ["mlp32", "mlp64", "mlp128", "knn", "hgb"]
NTRAINS = [5000, 20000, 80000]


def load(pat):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{SW}/{pat}"))]


def ols(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (sl, ic), res = np.linalg.lstsq(A, y, rcond=None)[:2]
    return float(sl), float(ic), 1 - float(res[0]) / float(np.sum((y - y.mean()) ** 2))


bay = load("ckpt_BAYES_*.json")
sw = load("ckpt_SW_*.json")
par = [json.load(open(p)) for p in sorted(glob.glob("results/ckpt_AC_*.json"))]
m_vals = sorted({r["m"] for r in bay})
out = {"n_bayes": len(bay), "n_sweep": len(sw), "n_parent_ac": len(par)}


def avg(recs, m, key="r_eff"):
    v = [r[key] for r in recs if abs(r["m"] - m) < 1e-9 and r[key] is not None]
    return float(np.mean(v)) if v else None


# ---------------- S4: Bayes bound ------------------------------------------
bR = {m: avg(bay, m) for m in m_vals}
pR = {m: float(np.mean([r["r_eff"]["0.20"] for r in par if abs(r["m"] - m) < 1e-9]))
      for m in m_vals}
ratios = {f"{m:.4f}": pR[m] / bR[m] for m in m_vals}
sl_b, _, r2_b = ols(np.array([np.log(1 / m) for m in m_vals]),
                    np.array([np.log(bR[m]) for m in m_vals]))
out.update(s4_ratios=ratios,
           s4_max_dev=float(max(abs(v - 1) for v in ratios.values())),
           s4_pass=bool(max(abs(v - 1) for v in ratios.values()) <= 0.25),
           s4b_slope=sl_b, s4b_r2=r2_b, s4b_pass=bool(abs(sl_b - 1) <= 0.10),
           bayes_c=float(np.mean([bR[m] * m for m in m_vals])))

# ---------------- S1: model-class invariance -------------------------------
have = sorted({r["kind"] for r in sw if r["n_train"] == 20000})
spread, slopes = {}, {}
for m in m_vals:
    vals = [avg([r for r in sw if r["kind"] == k and r["n_train"] == 20000], m)
            for k in have]
    vals = [v for v in vals if v is not None]
    if len(vals) == len(have) and len(have) > 1:
        spread[f"{m:.4f}"] = float(max(vals) / min(vals))
for k in have:
    rs = [r for r in sw if r["kind"] == k and r["n_train"] == 20000]
    ms = sorted({r["m"] for r in rs})
    if len(ms) >= 4:
        s_, _, r2_ = ols(np.array([np.log(1 / m) for m in ms]),
                         np.array([np.log(avg(rs, m)) for m in ms]))
        slopes[k] = dict(slope=s_, r2=r2_, n_masses=len(ms))
cov = {k: len({r["m"] for r in sw if r["kind"] == k and r["n_train"] == 20000})
       for k in have}
incomplete = {k: v for k, v in cov.items() if v < len(m_vals)}
if incomplete or len(have) < len(LEARNERS):
    print(f"[WARN] S1 incomplete. coverage(masses/{len(m_vals)}) = {cov}; "
          f"missing learners = {sorted(set(LEARNERS) - set(have))}", file=sys.stderr)
out.update(s1_learners_present=have, s1_coverage=cov, s1_spread=spread,
           s1_max_spread=float(max(spread.values())) if spread else None,
           s1_pass=bool(spread and max(spread.values()) <= 1.35),
           s1b_slopes=slopes,
           s1b_pass=bool(slopes and all(abs(v["slope"] - 1) <= 0.20
                                        for v in slopes.values())),
           s1_complete=bool(len(have) == len(LEARNERS) and len(spread) == len(m_vals)))

# ---------------- S2: N_train invariance -----------------------------------
n_have = sorted({r["n_train"] for r in sw if r["kind"] == "mlp64"})
s2 = {}
if 20000 in n_have and 80000 in n_have:
    devs = []
    for m in m_vals:
        a = avg([r for r in sw if r["kind"] == "mlp64" and r["n_train"] == 20000], m)
        b = avg([r for r in sw if r["kind"] == "mlp64" and r["n_train"] == 80000], m)
        if a and b:
            devs.append(abs(b / a - 1))
    s2 = dict(max_dev=float(max(devs)), n=len(devs), passed=bool(max(devs) <= 0.25))
below = []
if 5000 in n_have:
    for m in m_vals:
        a = avg([r for r in sw if r["kind"] == "mlp64" and r["n_train"] == 5000], m)
        b = avg([r for r in sw if r["kind"] == "mlp64" and r["n_train"] == 20000], m)
        if a and b:
            below.append(bool(a < b))
out.update(s2_ntrains_present=n_have, s2=s2, s2b_below=below,
           s2b_pass=bool(below and sum(below) > len(below) / 2))

# ---------------- S3: 10-seed precision ------------------------------------
seeds = sorted({r["seed"] for r in par})
if len(seeds) >= 10:
    sls, r2s = [], []
    for s in seeds:
        pts = [(np.log(1 / r["m"]), np.log(r["r_eff"]["0.20"]))
               for r in par if r["seed"] == s and r["r_eff"]["0.20"]]
        x, y = map(np.array, zip(*sorted(pts)))
        sl_, _, r2_ = ols(x, y)
        sls.append(sl_)
        r2s.append(r2_)
    out.update(s3_n_seeds=len(seeds), s3_slope=float(np.mean(sls)),
               s3_slope_sd=float(np.std(sls, ddof=1)), s3_r2_min=float(min(r2s)),
               s3_pass=bool(abs(np.mean(sls) - 1) <= 0.15 and min(r2s) >= 0.98))
else:
    out.update(s3_n_seeds=len(seeds), s3_pass=None)

# ---------------- S5: held-out closed-form prefactor -----------------------
c_th = {e: float(brentq(lambda x: (1 - x * k1(x)) - e, 1e-6, 5))
        for e in (0.10, 0.20, 0.30)}
c_ms = {}
for ek, e in (("0.10", 0.10), ("0.30", 0.30)):
    vals = [r["r_eff"][ek] * r["m"] for r in par if r["r_eff"][ek]]
    c_ms[ek] = float(np.mean(vals))
out.update(s5_c_theory={f"{k:.2f}": v for k, v in c_th.items()}, s5_c_measured=c_ms,
           s5_rel_dev={k: float(abs(c_ms[k] / c_th[float(k)] - 1)) for k in c_ms},
           s5_pass=bool(all(abs(c_ms[k] / c_th[float(k)] - 1) <= 0.20 for k in c_ms)))

json.dump(out, open("results/analysis_sweep.json", "w"), indent=1)

mac = json.load(open("results/macros.json"))
t = lambda x, d=3: f"{x:.{d}f}"
mac.update(MTSbayesDev=t(out["s4_max_dev"] * 100, 1),
           MTSbayesSlope=t(out["s4b_slope"]), MTSbayesC=t(out["bayes_c"]),
           MTScThA=t(c_th[0.10], 3), MTScThB=t(c_th[0.20], 3), MTScThC=t(c_th[0.30], 3),
           MTScMsA=t(c_ms["0.10"], 3), MTScMsC=t(c_ms["0.30"], 3))
if out["s1_max_spread"]:
    mac["MTSspread"] = t(out["s1_max_spread"], 2)
    mac["MTSnLearners"] = str(len(have))
json.dump(mac, open("results/macros.json", "w"), indent=1)
with open("results/macros.tex", "w") as f:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print(json.dumps(out, indent=1))
