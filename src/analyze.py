"""Analysis per PREREG §4: slope fits, robustness, H3, macros. Zero hand-typed numbers."""
import glob
import json

import numpy as np
import sys
sys.path.insert(0, "src")
from core import medfilt3_log  # noqa: E402

CKPT = sorted(glob.glob("results/ckpt_*.json"))
recs = [json.load(open(p)) for p in CKPT]
ab = [r for r in recs if r["pair"] == "AB"]
ac = [r for r in recs if r["pair"] == "AC"]
ad = [r for r in recs if r["pair"] == "AD"]
m_vals = sorted({r["m"] for r in ac})
seeds = sorted({r["seed"] for r in ac})
assert len(ab) == 3 and len(ac) == len(m_vals) * len(seeds) and len(ad) == 3

out = {"n_ab": len(ab), "n_ac": len(ac), "n_m": len(m_vals), "n_seeds": len(seeds)}

# ---------------- H1: massless pair global ---------------------------------
h1_censored = all(r["r_eff"]["0.20"] is None for r in ab)
h1_med = float(np.median([r["median_err_full"] for r in ab]))
h1_med_max = float(max(r["median_err_full"] for r in ab))
h1_maxerr = float(max(r["max_err_full"] for r in ab))
out.update(h1_censored=h1_censored, h1_median_err=h1_med,
           h1_median_err_worst_seed=h1_med_max, h1_max_err=h1_maxerr,
           h1_pass=bool(h1_censored and h1_med < 0.05))

# ---------------- H2: slope of ln R_eff vs ln(1/m) -------------------------
def fit_slope(eps_key):
    slopes, r2s, ncens = [], [], 0
    for s in seeds:
        pts = []
        for r in ac:
            if r["seed"] != s:
                continue
            re = r["r_eff"][eps_key]
            if re is None:
                ncens += 1
                continue
            pts.append((np.log(1.0 / r["m"]), np.log(re)))
        x, y = map(np.array, zip(*sorted(pts)))
        A = np.vstack([x, np.ones_like(x)]).T
        (sl, ic), res = np.linalg.lstsq(A, y, rcond=None)[:2]
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(res[0]) / ss_tot
        slopes.append(float(sl))
        r2s.append(r2)
    return slopes, r2s, ncens

sl20, r2_20, cens20 = fit_slope("0.20")
out.update(h2_slopes=sl20, h2_slope_mean=float(np.mean(sl20)),
           h2_slope_sd=float(np.std(sl20, ddof=1)),
           h2_r2=r2_20, h2_r2_min=float(min(r2_20)), h2_n_censored=cens20,
           h2_pass=bool(abs(np.mean(sl20) - 1.0) <= 0.15 and min(r2_20) >= 0.98))

# c = m * R_eff (prefactor; must be m-independent if slope is -1)
c_by_m = {f"{m:.4f}": float(np.mean([r["r_eff"]["0.20"] * r["m"] for r in ac
                                     if r["m"] == m and r["r_eff"]["0.20"]]))
          for m in m_vals}
c_all = [r["r_eff"]["0.20"] * r["m"] for r in ac if r["r_eff"]["0.20"]]
out.update(c_by_m=c_by_m, c_mean=float(np.mean(c_all)), c_sd=float(np.std(c_all, ddof=1)))

# ---------------- robustness eps in {0.10, 0.30} ----------------------------
rob = {}
for ek in ("0.10", "0.30"):
    sls, r2s, nc = fit_slope(ek)
    rob[ek] = dict(slope_mean=float(np.mean(sls)), slope_sd=float(np.std(sls, ddof=1)),
                   r2_min=float(min(r2s)), n_censored=nc,
                   within=bool(abs(np.mean(sls) - 1.0) <= 0.20))
out["robustness"] = rob
out["robust_pass"] = bool(all(v["within"] for v in rob.values()))

# ---------------- H3: cycle breakdown radius --------------------------------
h3_ratios = []
for r in ac:
    rf, rc = r["r_eff"]["0.20"], r["r_eff_cyc"]
    if rf is not None and rc is not None:
        h3_ratios.append(rc / rf)
h3_cyc_censored = sum(1 for r in ac if r["r_eff_cyc"] is None)
h3_cyc_maxerr = float(max(np.max(r["err_cyc"]) for r in ac))
h3_ok = bool(h3_ratios and all(0.5 <= x <= 2.0 for x in h3_ratios))
out.update(h3_n=len(h3_ratios), h3_n_cycle_censored=h3_cyc_censored,
           h3_cycle_max_err=h3_cyc_maxerr,
           h3_ratio_min=float(min(h3_ratios)) if h3_ratios else None,
           h3_ratio_max=float(max(h3_ratios)) if h3_ratios else None,
           h3_pass=h3_ok,
           h3_note="FALSIFIED: cycle error never crosses eps at any m; "
                   "cycle-consistency certifies invertibility, not correctness")

# ---------------- D1/D2: biharmonic no-analogy null (PREREG_D) -------------
def frac_below(errs, eps=0.20):
    e = medfilt3_log(np.array(errs))
    return float(np.mean(e < eps))

d1_fracs = [frac_below(r["err_fwd"]) for r in ad]
d2_fracs = [frac_below(r["err_cyc"]) for r in ad]
out.update(d1_fracs=d1_fracs, d1_frac_max=float(max(d1_fracs)),
           d1_med_err=float(np.median([r["median_err_full"] for r in ad])),
           d1_pass=bool(max(d1_fracs) <= 0.10),
           d2_fracs=d2_fracs, d2_frac_min=float(min(d2_fracs)),
           d2_pass=bool(min(d2_fracs) >= 0.90))

json.dump(out, open("results/analysis.json", "w"), indent=1)

# ---------------- macros -----------------------------------------------------
def tex(x, d=3):
    return f"{x:.{d}f}"

mac = {
    "MTnM": str(len(m_vals)), "MTnSeeds": str(len(seeds)),
    "MTnTrain": "20{,}000", "MTeps": "0.20",
    "MTHoneMedErr": tex(h1_med * 100, 1), "MTHoneMaxErr": tex(h1_maxerr * 100, 1),
    "MTslope": tex(out["h2_slope_mean"]), "MTslopeSD": tex(out["h2_slope_sd"]),
    "MTrTwoMin": tex(out["h2_r2_min"], 4),
    "MTcMean": tex(out["c_mean"]), "MTcSD": tex(out["c_sd"]),
    "MTslopeEpsLo": tex(rob["0.10"]["slope_mean"]),
    "MTslopeEpsHi": tex(rob["0.30"]["slope_mean"]),
    "MTcycMaxErr": tex(h3_cyc_maxerr * 100, 1),
    "MTmMin": tex(min(m_vals), 3), "MTmMax": tex(max(m_vals), 2),
    "MTDfracBelow": tex(out["d1_frac_max"] * 100, 1),
    "MTDmedErr": tex(out["d1_med_err"] * 100, 1),
    "MTDcycFrac": tex(out["d2_frac_min"] * 100, 1),
    "MTrmin": "0.05", "MTrmax": "80",
}
json.dump(mac, open("results/macros.json", "w"), indent=1)
with open("results/macros.tex", "w") as f:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")

print(json.dumps({k: v for k, v in out.items()
                  if k not in ("h2_slopes", "h2_r2", "c_by_m")}, indent=1))
print("c(m):", {k: round(v, 3) for k, v in c_by_m.items()})
