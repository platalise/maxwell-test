import glob, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, 'src')
from freshness import require_fresh

plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "savefig.bbox": "tight"})
mc = [json.load(open(p)) for p in sorted(glob.glob("results/ckpt_MC_*.json"))]
am = (require_fresh("results/analysis_multi.json", ['results/ckpt_M*.json'], "python src/analyze_multi.py"), json.load(open("results/analysis_multi.json")))[1]
m_vals = sorted({r["m"] for r in mc})
W = [m for m in m_vals if m >= 0.10]

def stats(key, mset):
    mu = [np.mean([r[key] for r in mc if r["m"] == m]) for m in mset]
    sd = [np.std([r[key] for r in mc if r["m"] == m], ddof=1) for m in mset]
    return np.array(mu), np.array(sd)

fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
fig.subplots_adjust(wspace=0.38)
# panel a: R_eff vs 1/m
Rw, Rw_sd = stats("r_eff", W)
Rx, Rx_sd = stats("r_eff", [m for m in m_vals if m < 0.10])
inv = lambda ms: np.array([1/m for m in ms])
axs[0].errorbar(inv(W), Rw, yerr=Rw_sd, fmt="o", ms=5, color="navy",
                capsize=3, label="fit window (6 masses)")
axs[0].errorbar(inv([m for m in m_vals if m < 0.10]), Rx, yerr=Rx_sd, fmt="s",
                ms=5, mfc="white", color="navy", capsize=3,
                label="excluded (background\ncontamination predicted)")
xf = np.array([0.5, 25])
c = am["m3_c_mean"]
axs[0].plot(xf, c * xf**am["m1_slope_mean"], "r--", lw=1.2,
            label=rf"slope $={am['m1_slope_mean']:.3f}\pm{am['m1_slope_sd']:.3f}$")
axs[0].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel(r"$1/m$"); axs[0].set_ylabel(r"$R_{\rm eff}$")
axs[0].legend(fontsize=6.5, loc="upper left")
axs[0].set_title("(a) geometric coordinate", fontsize=9)
# panel b: s_eff vs m
Sw, Sw_sd = stats("s_eff", W)
Sx, Sx_sd = stats("s_eff", [m for m in m_vals if m < 0.10])
axs[1].errorbar(W, Sw, yerr=Sw_sd, fmt="o", ms=5, color="darkgreen", capsize=3)
axs[1].errorbar([m for m in m_vals if m < 0.10], Sx, yerr=Sx_sd, fmt="s", ms=5,
                mfc="white", color="darkgreen", capsize=3)
mf = np.array([0.04, 2.0])
s0 = np.exp(np.mean(np.log(Sw)) - am["m2_slope_mean"]*np.mean(np.log(W)))
axs[1].plot(mf, s0 * mf**am["m2_slope_mean"], "r--", lw=1.2,
            label=rf"slope $={am['m2_slope_mean']:.3f}\pm{am['m2_slope_sd']:.3f}$")
axs[1].set_xscale("log"); axs[1].set_yscale("log")
axs[1].set_xlabel(r"$m$"); axs[1].set_ylabel(r"$s_{\rm eff}=|\mathbf{u}|$ at boundary")
axs[1].legend(fontsize=7)
axs[1].set_title("(b) observable-only coordinate", fontsize=9)
fig.savefig("figures/F4_multisource.pdf"); fig.savefig("figures/F4_multisource.png", dpi=300)
hdr = "m\tReff_mean\tReff_sd\tseff_mean\tseff_sd"
Ra, Ra_sd = stats("r_eff", m_vals); Sa, Sa_sd = stats("s_eff", m_vals)
np.savetxt("figures/F4_multisource.dat",
           np.column_stack([m_vals, Ra, Ra_sd, Sa, Sa_sd]),
           delimiter="\t", header=hdr, fmt="%.8g")
print("F4 written")
