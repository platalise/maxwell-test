"""Figures F1-F3 per PREREG §6. Every panel exports PDF+PNG and tab-separated .dat."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, 'src')
from freshness import require_fresh
from scipy.special import k0

plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "figure.dpi": 150,
                     "savefig.bbox": "tight"})

recs = [json.load(open(p)) for p in sorted(glob.glob("results/ckpt_*.json"))]
ana = (require_fresh("results/analysis.json", ['results/ckpt_A*.json'], "python src/analyze.py"), json.load(open("results/analysis.json")))[1]
ab = [r for r in recs if r["pair"] == "AB"]
ac = [r for r in recs if r["pair"] == "AC"]
ad = [r for r in recs if r["pair"] == "AD"]
m_vals = sorted({r["m"] for r in ac})


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=300)
    plt.close(fig)


def dat(name, header, cols):
    arr = np.column_stack(cols)
    np.savetxt(f"figures/{name}.dat", arr, delimiter="\t",
               header=header, fmt="%.8g")


# ---------------- F1: three domains, same source configuration -------------
SRC = [(-1.5, 0.0, 1.0), (1.5, 0.5, -0.7)]  # (x, y, q)
M_DEMO = 1.0
g = np.linspace(-4, 4, 300)
X, Y = np.meshgrid(g, g)


def pots(m=None):
    p = np.zeros_like(X)
    for x0, y0, q in SRC:
        r = np.hypot(X - x0, Y - y0) + 1e-9
        p += q * (-np.log(r) if m is None else k0(m * r)) / (2 * np.pi)
    return p

phi = pots()                      # flow potential (=-electro potential shape)
phiS = pots(M_DEMO)
uy, ux = np.gradient(-phi, g, g)  # flow velocity = +grad(phi_source form)

fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.1))
axs[0].streamplot(X, Y, ux, uy, color="0.35", density=1.1, linewidth=0.6,
                  arrowsize=0.7)
axs[0].set_title("A: potential flow", fontsize=9)
lv = np.linspace(np.percentile(phi, 3), np.percentile(phi, 97), 17)
axs[1].contour(X, Y, phi, levels=lv, cmap="coolwarm", linewidths=0.8)
axs[1].set_title("B: 2D electrostatics", fontsize=9)
amp = np.percentile(np.abs(phiS), 99.3)
lvs = np.linspace(-amp, amp, 19)
lvs = lvs[np.abs(lvs) > amp / 40]
axs[2].contour(X, Y, phiS, levels=lvs, cmap="coolwarm", linewidths=0.8)
for x0, y0, _ in SRC:
    axs[2].add_patch(plt.Circle((x0, y0), 1 / M_DEMO, fill=False, ls="--",
                                color="k", lw=1))
axs[2].set_title(rf"C: screened, $m={M_DEMO}$ (dashed: $r=1/m$)", fontsize=9)
for a in axs:
    a.set_aspect("equal")
    a.set_xticks([]), a.set_yticks([])
    for x0, y0, q in SRC:
        a.plot(x0, y0, "o", ms=5, color="crimson" if q > 0 else "navy")
fig.suptitle("Same sources, three theories — Maxwell's analogy and its screened cousin", y=1.02)
save(fig, "F1_field_maps")
dat("F1_field_maps", "x\ty\tphi_laplace\tphi_screened(m=1)",
    [X.ravel(), Y.ravel(), phi.ravel(), phiS.ravel()])

# ---------------- F2: error vs r ------------------------------------------
fig, ax = plt.subplots(figsize=(4.4, 3.3))
radii = np.array(ab[0]["radii"])
eab = np.mean([r["err_fwd"] for r in ab], axis=0)
ax.loglog(radii, eab, "k-", lw=2, label=r"A$\to$B (massless, Maxwell pair)")
cols = plt.cm.viridis(np.linspace(0.15, 0.85, 3))
show_m = [m_vals[1], m_vals[4], m_vals[7]]
datacols = [radii, eab]
hdr = "r\terr_AB"
from scipy.special import k1  # noqa: E402
for mv, col in zip(show_m, cols):
    e = np.mean([r["err_fwd"] for r in ac if r["m"] == mv], axis=0)
    # Amendment A3: mask where typical |y| (q=1) is below 1e-10 -> the 1e-12
    # regularizer in the metric dominates and deflates the displayed error.
    valid = 1.6 * mv * k1(mv * radii) / (2 * np.pi) > 1e-10
    ax.loglog(radii[valid], e[valid], color=col, lw=1.6,
              label=rf"A$\to$C, $m={mv:.2f}$")
    ax.axvline(ana["c_mean"] / mv, color=col, ls=":", lw=1)
    datacols.append(np.where(valid, e, np.nan))
    hdr += f"\terr_AC_m{mv:.4f}"
ead = np.mean([r["err_fwd"] for r in ad], axis=0)
ax.loglog(radii, ead, color="0.55", lw=1.6, ls="-.",
          label=r"A$\to$D (biharmonic: no analogy)")
datacols.append(ead)
hdr += "\terr_AD"
ax.axhline(0.20, color="crimson", ls="--", lw=1, label=r"$\varepsilon=0.2$")
ax.set_xlabel(r"$r$")
ax.set_ylabel("median relative translation error")
ax.set_ylim(3e-3, 30)
ax.legend(fontsize=7, loc="upper left")
ax.set_title("Three tiers: exact analogy, screened analogy,\nno analogy")
save(fig, "F2_error_vs_r")
dat("F2_error_vs_r", hdr, datacols)

# ---------------- F3: R_eff vs 1/m ----------------------------------------
fig, ax = plt.subplots(figsize=(4.0, 3.3))
inv_m = np.array([1 / m for m in m_vals])
mean_R = np.array([np.mean([r["r_eff"]["0.20"] for r in ac if r["m"] == m])
                   for m in m_vals])
sd_R = np.array([np.std([r["r_eff"]["0.20"] for r in ac if r["m"] == m], ddof=1)
                 for m in m_vals])
ax.errorbar(inv_m, mean_R, yerr=sd_R, fmt="o", ms=5, color="navy", capsize=3,
            label=r"measured $R_{\rm eff}$")
xf = np.array([inv_m.min() * 0.8, inv_m.max() * 1.2])
ax.plot(xf, ana["c_mean"] * xf ** ana["h2_slope_mean"], "r--", lw=1.3,
        label=(rf"fit: slope $={ana['h2_slope_mean']:.3f}\pm"
               rf"{ana['h2_slope_sd']:.3f}$"))
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlabel(r"screening length $1/m$")
ax.set_ylabel(r"validity radius of the analogy $R_{\rm eff}$")
ax.legend(fontsize=8)
ax.set_title("The domain of validity of an analogy\nis a physical quantity")
save(fig, "F3_Reff_scaling")
dat("F3_Reff_scaling", "inv_m\tR_eff_mean\tR_eff_sd", [inv_m, mean_R, sd_R])
print("figures written:", sorted(glob.glob("figures/*")))
