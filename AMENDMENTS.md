# AMENDMENTS — Experiment B (append-only)

## A1 — 2026-08-08 — Translator output/input parametrization (pre-production)

**Trigger (smoke test, recorded verbatim):** under the locked spec (MLP on
standardized disguised components), the massless baseline A↔B FAILED H1:

```
AB m=0.0000 seed=0 R_eff=7.18 med_err=0.0541 max_err=2.0436
AC m=0.0500 seed=0 R_eff=8.40
AC m=1.5500 seed=0 R_eff=0.4605
```

**Diagnosis:** targets span ~4 decades in magnitude over r ∈ [0.05, 80]; MSE on
standardized components is dominated by large-|y| (small-r) samples, so the fit
is arbitrarily bad in *relative* terms at large r even though an exact global
dictionary exists (A↔B). A loss-weighting artifact, not physics. Note the AC
crossings at 7–8 (m=0.05) are contaminated by the same artifact, since the
baseline itself crosses at 7.2.

**Change:** the translator now encodes every 2-component disguised vector
representation as (ln|y|, cos ψ, sin ψ) internally, for both inputs and outputs,
and decodes back to disguised components after prediction. Domain A's shell is
already log-polar and is unchanged. This equalizes relative accuracy across
magnitudes without adding capacity. MLP hyperparameters, data protocol, error
metric (relative vector error in disguised component space), thresholds ε,
m grid, seeds: all unchanged.

**Status of hypotheses:** H1–H3 and all success criteria unchanged. Smoke-test
numbers above are retained; production supersedes them. No production numerics
had been run before this amendment.

## A2 — 2026-08-08 — Quantile-gaussianized output encoding (pre-production)

**Trigger (smoke, verbatim):** at m=1.55 the forward error was 0.32–0.47 in the
clean regime mr ≪ 1 (e.g. err=0.463 at mr=0.077), so R_eff collapsed to r_min —
underfitting, not intrinsic breakdown. Diagnosis: the encoded output ln|y|
spans down to −m·R_MAX ≈ −124; after plain standardization the val loss is
dominated by the high-conditional-variance large-r tail, and early stopping
halts before the (information-rich) small-r structure is resolved.

**Controlled comparison (m=1.55, seed 0, err at r = 0.05/0.1/0.3/1/3):**
- QuantileTransformer(normal) on encoded outputs: 0.065 / 0.068 / 0.126 / 0.531 / 1.000
- longer training only (max_iter 1500, tol 1e-8):  0.998 / 1.282 / 1.213 / 0.875 / 0.999

**Change:** output encodings pass through QuantileTransformer
(output_distribution='normal', fit on train split) before the MLP; inverse
transform on prediction. Monotone, invertible, m-independent. Inputs unchanged
(StandardScaler). All hypotheses, thresholds, grids, seeds unchanged.

## A3 — 2026-08-08 — Display-only: epsilon-floor artifact in the far tail of err(r)

**Trigger:** in F2 the m=1.55 error curve plunges toward zero for r ≳ 16.
Diagnosis: the pre-registered metric |ŷ−y|/(|y|+1e-12) is dominated by the
1e-12 regularizer once the target magnitude |y| ∝ e^{-mr} drops below it
(mr ≳ 25), deflating the displayed relative error.

**Verification (all 24 AC runs):** every R_eff crossing occurs at target
magnitudes |y| = 1.5e-2 … 5.3e-1, i.e. 10-11 decades above the floor; zero
crossings inside the artifact zone. H1, H2, robustness and all checkpointed
quantities are unaffected.

**Change (display only):** F2 masks the curve segments where the typical
target magnitude (q=1) falls below 1e-10, with a caption note. Metric,
checkpoints, and analysis unchanged.

## Note (no protocol change) — 2026-08-08 — D2 outcome

D2 (pre-registered diagnostic) is FALSIFIED: the A→D→A cycle error is below
ε at only 60.0–65.0% of radii (criterion: ≥ 90%), elevated at small r.
Retained verbatim; no re-analysis. Combined with H3 (cycle silent for ALL
screened runs), the instrument-level conclusion sharpens: cycle-consistency
gave a complete false negative across the screened family and only a partial
signal in the no-analogy case — it is not a valid detector of analogy validity
in either direction.

## Note (no protocol change) — 2026-08-08 — analyze_multi code-vs-prereg fixes

First execution of analyze_multi.py deviated from the locked PREREG_M text in
two places, both corrected TOWARD the locked text before any reporting:
(1) the window cutoff `m >= 0.1334` accidentally excluded the third mass
(stored value 0.13337...), producing a 5-mass window where the prereg
specifies six; corrected to a cutoff of 0.10. (2) the M1 sub-criterion was
coded per-seed instead of the locked "seed-averaged residuals negative";
corrected to seed-averaged. First-run outputs (slope 0.978+/-0.025 on the
5-mass window; per-seed booleans 5/9 then 5/6 true) are retained here
verbatim. Final: slope 1.001+/-0.041, R2_min 0.984, mean residuals
-0.220 / -0.052 (both negative).

## Note (no protocol change) — 2026-08-08 — sweep.py MLP construction bug

Reported from the Windows workstation during S2. Two code defects, no protocol
or data impact (every failure was an exception before any checkpoint write; no
corrupt or partial JSON was produced):

1. `MLPRegressor((32,32), ...)` passed the width POSITIONALLY. Recent
   scikit-learn versions make `loss` the first positional parameter, so the
   tuple bound to `loss` and validation raised. Affected sweep learners
   mlp32/mlp64/mlp128 and therefore all of S2. The parent `core.py` was never
   affected because it passes `hidden_layer_sizes` by keyword.
2. The sweep's MLP variants omitted `tol=1e-6` and `solver` from the parent
   `MLP_KW`, so learner L2 ("parent baseline" per PREREG_S) would NOT have
   reproduced the parent configuration. This would have made the S1 spread and
   the S2 N=20000 anchor incomparable to the parent runs for a spurious reason.

Fix: MLP variants are now constructed from `MLP_KW` with only
`hidden_layer_sizes` overridden, passed by keyword. Verified in-sandbox that
all five learners and both the `ntrain` and `learner` code paths execute.

Root cause of the escape: the pre-production pilot exercised only 2 of the 5
learners. PRODUCTION_GUIDE.md now carries a pre-flight command covering every
code path.
