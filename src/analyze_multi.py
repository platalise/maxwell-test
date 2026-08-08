"""Multi-source analysis per PREREG_M. Appends MTM* macros; zero hand-typed numbers."""
import glob, json
import numpy as np
import sys; sys.path.insert(0, "src")

recs = [json.load(open(p)) for p in sorted(glob.glob("results/ckpt_M*.json"))]
mb = [r for r in recs if r["pair"] == "MB"]
mc = [r for r in recs if r["pair"] == "MC"]
m_vals = sorted({r["m"] for r in mc}); seeds = sorted({r["seed"] for r in mc})
assert len(mb) == 3 and len(mc) == 24
W = [m for m in m_vals if m >= 0.10]  # pre-registered 6-mass window (0.1334 stored as 0.13337...)
EX = [m for m in m_vals if m < 0.10]

out = {}
# M0
out["m0_censored"] = all(r["r_eff"] is None for r in mb)
out["m0_med"] = float(np.median([r["median_err_full"] for r in mb]))
out["m0_med_worst"] = float(max(r["median_err_full"] for r in mb))
out["m0_pass"] = bool(out["m0_censored"] and out["m0_med"] < 0.05)

def ols(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (sl, ic), res = np.linalg.lstsq(A, y, rcond=None)[:2]
    r2 = 1 - float(res[0]) / float(np.sum((y - y.mean())**2))
    return float(sl), float(ic), r2

# M1: R_eff vs 1/m in window; excluded masses below the line
sl_R, r2_R = [], []
resid = {m: [] for m in EX}   # criterion as locked: SEED-AVERAGED residual per mass
for s in seeds:
    x = np.array([np.log(1/m) for m in W])
    y = np.array([np.log([r["r_eff"] for r in mc if r["m"]==m and r["seed"]==s][0]) for m in W])
    sl, ic, r2 = ols(x, y); sl_R.append(sl); r2_R.append(r2)
    for m in EX:
        obs = np.log([r["r_eff"] for r in mc if r["m"]==m and r["seed"]==s][0])
        resid[m].append(obs - (sl*np.log(1/m) + ic))
mean_resid = {f"{m:.4f}": float(np.mean(v)) for m, v in resid.items()}
out.update(m1_slope_mean=float(np.mean(sl_R)), m1_slope_sd=float(np.std(sl_R, ddof=1)),
           m1_r2_min=float(min(r2_R)), m1_excluded_mean_resid=mean_resid,
           m1_pass=bool(abs(np.mean(sl_R)-1) <= 0.20 and min(r2_R) >= 0.97
                        and all(v < 0 for v in mean_resid.values())))

# M2: s_eff vs m in window
sl_S, r2_S = [], []
for s in seeds:
    x = np.array([np.log(m) for m in W])
    y = np.array([np.log([r["s_eff"] for r in mc if r["m"]==m and r["seed"]==s][0]) for m in W])
    sl, ic, r2 = ols(x, y); sl_S.append(sl); r2_S.append(r2)
out.update(m2_slope_mean=float(np.mean(sl_S)), m2_slope_sd=float(np.std(sl_S, ddof=1)),
           m2_r2_min=float(min(r2_S)), m2_pass=bool(abs(np.mean(sl_S)-1) <= 0.25))

# M3: prefactor vs single-source
cvals = [r["r_eff"]*r["m"] for r in mc if r["m"] in W]
ss = json.load(open("results/analysis.json"))
out.update(m3_c_mean=float(np.mean(cvals)), m3_c_sd=float(np.std(cvals, ddof=1)),
           m3_rel_dev=float(abs(np.mean(cvals)-ss["c_mean"])/ss["c_mean"]),
           m3_pass=bool(abs(np.mean(cvals)-ss["c_mean"])/ss["c_mean"] <= 0.25))

json.dump(out, open("results/analysis_multi.json", "w"), indent=1)

mac = json.load(open("results/macros.json"))
t = lambda x, d=3: f"{x:.{d}f}"
mac.update(MTMslope=t(out["m1_slope_mean"]), MTMslopeSD=t(out["m1_slope_sd"]),
           MTMrTwoMin=t(out["m1_r2_min"], 3), MTMsSlope=t(out["m2_slope_mean"]),
           MTMsSlopeSD=t(out["m2_slope_sd"]), MTMcMean=t(out["m3_c_mean"]),
           MTMcSD=t(out["m3_c_sd"]), MTMrelDev=t(out["m3_rel_dev"]*100, 1),
           MTMmedErr=t(out["m0_med"]*100, 1), MTMnWin=str(len(W)),
           MTMdHi="15", MTMdminSep="40")
json.dump(mac, open("results/macros.json", "w"), indent=1)
with open("results/macros.tex", "w") as f:
    for k, v in mac.items(): f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print(json.dumps(out, indent=1))
