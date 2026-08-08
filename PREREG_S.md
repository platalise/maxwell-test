# PREREG ADDENDUM S — invariance sweeps and the information-theoretic bound

Date locked: 2026-08-08. Locked BEFORE any sweep numerics and BEFORE inspecting
any c(eps) value other than the one already seen (see disclosure in S5).
Parents: PREREG.md (03bd9f26...5787), PREREG_D.md (9af8e160...87ce),
PREREG_M.md (533923f8...84f7).

## Motivation
The manuscript claims R_eff is a property of the PAIR OF THEORIES, not of the
learner. So far that claim is argued analytically and never tested. This
addendum tests it on three axes (model class, training-set size, seed count)
and, more decisively, against a learner-free information bound.

## S4 first: the Bayes-optimal baseline (no learner at all)

For the A->C pair the disguised input determines the target direction exactly
and determines its magnitude only through s = |q|/(2 pi r):
    |F| = s * x * K_1(x),  x = m r,
so all residual uncertainty lives in the posterior of r given s. Under the
locked priors (|q| ~ LogUniform[0.3,3], r ~ LogUniform[0.05,80]), ln r is
uniform on
    [ max(ln 0.05, ln(0.3/(2 pi s))), min(ln 80, ln(3/(2 pi s))) ].
The Bayes-optimal point predictor rho_hat(s) minimizes the median of
|rho_hat/rho(r) - 1| over that posterior (1-D search on a log grid of 400
candidates spanning the posterior range of rho). Evaluating the resulting
achieved error at each test radius yields err_Bayes(r), and R_eff^Bayes by the
parent Eq. (threshold eps = 0.20, log-interpolated). No network, no training,
no seed: R_eff^Bayes is a pure property of the two theories and the prior.

Estimator: 4000 posterior samples per input draw, 400 input draws per test
radius, the parent 60-radius grid, 3 estimator seeds (Monte-Carlo error only).

- **S4 (primary):** the trained translator saturates the bound, i.e.
  |R_eff^measured / R_eff^Bayes - 1| <= 0.25 at every one of the 8 masses.
  Failing this means the reported R_eff is partly a learner property and the
  manuscript's central claim must be weakened.
- **S4b:** slope of ln R_eff^Bayes vs ln(1/m) satisfies |slope - 1| <= 0.10.

## S1 — model-class invariance
Five learners, identical data protocol, identical log-polar + quantile
encoding (A1, A2), pair A->C, full 8-mass grid, seeds {0,1,2}:
  L1 MLP (32,32) tanh          L2 MLP (64,64) tanh  [parent baseline]
  L3 MLP (128,128,128) tanh    L4 KNeighborsRegressor(n_neighbors=25)
  L5 HistGradientBoostingRegressor(max_iter=300)  [per output dimension]
- **S1 (primary):** at every mass, the spread of seed-averaged R_eff across the
  five learners satisfies max/min <= 1.35.
- **S1b:** each learner separately gives |slope - 1| <= 0.20.

## S2 — training-set-size invariance
L2 baseline, N_train in {5 000, 20 000, 80 000}, full mass grid, seeds {0,1,2}.
- **S2 (primary):** seed-averaged R_eff at N = 80 000 differs from N = 20 000
  by <= 25% at every mass (convergence, not drift).
- **S2b (signed):** R_eff at N = 5 000 is BELOW the N = 20 000 value at a
  majority of masses (undertrained learners under-resolve the clean regime).

## S3 — seed precision
Extend the parent A->C grid from 3 to 10 seeds (seeds 3-9 new).
- **S3:** the 10-seed slope still satisfies |slope - 1| <= 0.15 with per-seed
  R^2 >= 0.98, and the reported slope s.d. is recomputed from 10 seeds.
No new mechanism is tested; this is a precision upgrade.

## S5 — closed-form prefactor (heuristic, secondary)
The pointwise deviation of the screened Green function from its Coulomb
asymptote crosses eps at the root of x K_1(x) = 1 - eps, giving
c_theory(0.10) = 0.3400, c_theory(0.20) = 0.5608, c_theory(0.30) = 0.7767.

**DISCLOSURE:** the eps = 0.20 comparison was already performed post hoc
before this addendum was written (measured 0.609 +/- 0.046 vs 0.5608, +8.6%)
and is therefore NOT a pre-registered test; it is reported as an observation.
The eps = 0.10 and eps = 0.30 values of c are present in the existing
checkpoints but have NOT been inspected, and are held out here.

- **S5 (held out):** |c_measured(eps)/c_theory(eps) - 1| <= 0.20 at BOTH
  eps = 0.10 and eps = 0.30.
Note this identification is heuristic: c_theory is a pointwise Green-function
deviation while c_measured is a threshold on a conditional-median translation
error over a distribution of (q, r). S4 is the rigorous version of the same
question. If S5 passes it will be reported as an empirical near-coincidence
with a stated caveat, NOT as a parameter-free theoretical prediction.

## Outputs
results_sweep/ checkpoints; results/analysis_sweep.json; macros MTS*;
figure F5 (R_eff vs 1/m for all learners + Bayes bound overlaid);
PRODUCTION_GUIDE.md with exact CLI commands; RESULTS.md verdict rows.
