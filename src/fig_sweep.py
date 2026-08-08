"""F5: the two invariance criteria (S4 Bayes bound, S1 learner spread)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, 'src')
from freshness import require_fresh

plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "savefig.bbox": "tight"})
s = (require_fresh("results/analysis_sweep.json", ['results_sweep/ckpt_*.json', 'results/ckpt_AC_*.json'], "python src/analyze_sweep.py"), json.load(open("results/analysis_sweep.json")))[1]
ms = np.array(sorted(float(k) for k in s["s4_ratios"]))
ratio = np.array([s["s4_ratios"][f"{m:.4f}"] for m in ms])
ms_sp = np.array(sorted(float(k) for k in s["s1_spread"]))
spread = np.array([s["s1_spread"][f"{m:.4f}"] for m in ms_sp])
cov = s.get("s1_coverage", {})
if len(ms_sp) < len(ms) or len(s["s1_learners_present"]) < 5:
    print(f"[WARN] panel (b) partial: {len(ms_sp)}/{len(ms)} masses, "
          f"learners {s['s1_learners_present']}, coverage {cov}", file=sys.stderr)

fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
fig.subplots_adjust(wspace=0.33)

axs[0].axhspan(0.75, 1.25, color="crimson", alpha=0.10,
               label="pre-registered criterion")
axs[0].axhline(1.0, color="0.4", lw=1, ls="--")
axs[0].plot(ms, ratio, "o-", ms=5, color="navy", lw=1.2)
axs[0].set_xscale("log"); axs[0].set_ylim(0.70, 1.30)
axs[0].set_xlabel(r"$m$")
axs[0].set_ylabel(r"$R_{\rm eff}\,/\,R_{\rm eff}^{\rm Bayes}$")
axs[0].legend(fontsize=7, loc="lower right")
axs[0].set_title("(a) learner vs information bound", fontsize=9)

axs[1].axhspan(1.0, 1.35, color="seagreen", alpha=0.10,
               label="pre-registered criterion")
axs[1].axhline(1.35, color="seagreen", lw=1, ls="--")
axs[1].plot(ms_sp, spread, "s-", ms=5, color="darkgreen", lw=1.2)
axs[1].set_xscale("log"); axs[1].set_ylim(0.98, 1.45)
axs[1].set_xlabel(r"$m$")
axs[1].set_ylabel(r"$\max/\min$ of $R_{\rm eff}$ across learners")
axs[1].legend(fontsize=7, loc="upper right")
nL = len(s["s1_learners_present"])
axs[1].set_title(f"(b) spread over {nL} learner classes"
                 + ("" if nL >= 5 and len(ms_sp) == len(ms) else " [PARTIAL]"),
                 fontsize=9)

fig.savefig("figures/F5_invariance.pdf"); fig.savefig("figures/F5_invariance.png", dpi=300)
np.savetxt("figures/F5a_bayes_ratio.dat", np.column_stack([ms, ratio]),
           delimiter="\t", header="m\tratio_measured_over_bayes", fmt="%.8g")
np.savetxt("figures/F5b_learner_spread.dat", np.column_stack([ms_sp, spread]),
           delimiter="\t", header="m\tlearner_spread", fmt="%.8g")
print("F5 written; learners:", s["s1_learners_present"])
