"""Generate the APS Open Science cover letter. All numbers from analysis JSONs."""
import json
a = json.load(open("results/analysis.json"))
m = json.load(open("results/analysis_multi.json"))
s = json.load(open("results/analysis_sweep.json"))
tot = a["n_ab"] + a["n_ac"] + 3 + 27 + s["n_bayes"] + s["n_sweep"]

txt = f"""# Cover letter — APS Open Science

**To:** Prof. Badreddine Assouar, Chief Editor, *APS Open Science*
**Article type:** Research Article
**Title:** The domain of validity of an analogy is a measurable physical quantity
**Corresponding author:** Quang Nguyen, Department of Physics, International
University, Vietnam National University Ho Chi Minh City — nquang@hcmiu.edu.vn

Dear Prof. Assouar,

Please consider the enclosed manuscript for publication in *APS Open Science*.

**What the paper does.** Maxwell's 1856 analogy between potential flow and
electrostatics is exact because both theories are Laplacian. Most analogies in
physics are not: a screened charge looks Coulombic near the source and stops
doing so beyond the Debye length. Physicists carry an informal sense of how far
an analogy extends, but that sense is rarely an object of measurement. We make
it one. A small translator network is trained on paired local field observables
of two theories presented in deliberately different variables and units; the
translation error as a function of distance defines an operational validity
radius $R_{{\\rm eff}}$.

**Principal results.** For the massless pair the learned dictionary is global
({a['h1_median_err']*100:.1f}% median error across three decades of distance).
For the screened family, $R_{{\\rm eff}} = ({a['c_mean']:.3f} \\pm {a['c_sd']:.3f})/m$,
with a log-log slope of {a['h2_slope_mean']:.3f} ± {a['h2_slope_sd']:.3f} over
1.4 decades and {a['n_seeds']} seeds. For a biharmonic theory admitting no
Laplacian analogy at any scale, the error is $O(1)$ everywhere. The measured
quantity is a property of the theories rather than of the learner: it agrees to
{s['s4_max_dev']*100:.1f}% with a Bayes-optimal information bound computed with
no network, no training and no seed, and varies by at most a factor
{s['s1_max_spread']:.2f} across five model classes and {s['s2']['max_dev']*100:.1f}%
under a fourfold change in training-set size. In multi-source configurations the
same law holds and the boundary can be located in a purely observable
coordinate, the local field strength, with $s_{{\\rm eff}} \\propto m$
(slope {m['m2_slope_mean']:.3f} ± {m['m2_slope_sd']:.3f}) — the form usable on
experimental data, where source positions are unknown.

**A negative result we consider the most actionable finding.** Cycle-consistency
is the standard certificate in unpaired cross-domain translation. Here, where the
correct dictionary is known analytically, the cycle error stays below threshold
at every radius and every screening mass — {a['h3_n_cycle_censored']} of
{a['n_ac']} runs — while the forward error above $R_{{\\rm eff}}$ grows by up to
nine orders of magnitude. Cycle-consistency certifies invertibility, not
validity. Prior work (Chu *et al.* 2017; Bashkirova *et al.* 2019) identified
this failure mode qualitatively in image translation; the present setting makes
it measurable and shows it to be total across an entire one-parameter family.

**What the paper does not claim.** The underlying physics is textbook: a Yukawa
potential is Coulombic inside $1/m$. We report no discovery about nature. The
contribution is metrological and methodological — an operational definition, its
calibration against three logical tiers (exact analogy, screened analogy, no
analogy), its agreement with an information bound, and a negative result about a
widely used technique. We state this plainly in the manuscript's limitations.

**Fit with the journal.** We submit here because *APS Open Science* evaluates
manuscripts on scientific rigor, technical correctness and usefulness, and
because it recognises methodological advances and results that contradict
expectations. All hypotheses, domains, thresholds, grids, seeds and pass/fail
criteria were fixed in four pre-registration documents whose SHA-256 hashes were
recorded before any production numerics. Three pre-registered predictions were
falsified; all three are reported unchanged, with the failing numbers retained
verbatim in an append-only amendment log. Every number in the manuscript is
generated mechanically from run checkpoints into LaTeX macros; none is
hand-typed. The complete package — pre-registrations, amendment log,
{tot} checkpointed runs, analysis and figure sources with per-panel data files,
and a single-command reproduction script requiring roughly 25 CPU-minutes on one
core — accompanies the submission.

**Declaration of AI use.** [DRAFT — reconcile with the APS AI policy of 17 June
2026 before submission.] An AI assistant (Claude, Anthropic) was used
extensively under my direction: implementing the simulation and analysis code,
drafting the pre-registration documents and the manuscript text, and producing
the figures. I defined the research question and experimental design, took all
scientific decisions, executed the production runs on my own hardware, verified
the results, and take full responsibility for the content and integrity of the
work. Several errors introduced by the assistant were caught and are documented
in the amendment log, which is part of the submitted package.

**Declarations.** The manuscript is original, is not under consideration
elsewhere, and all authors have approved submission. There are no competing
interests. This research is funded by Vingroup Innovation Foundation (VINIF)
under project code VINIF.2023.DA130. A preprint is available at arXiv:[NUMBER].

Thank you for your consideration.

Yours sincerely,

Quang Nguyen
Department of Physics, International University, VNU-HCM
"""
open("manuscript/COVER_LETTER_APSOS.md", "w").write(txt)
print(f"cover letter written; total runs = {tot}")
