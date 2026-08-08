# RESULTS — Maxwell test (FINAL, production complete)

Pre-registrations: 03bd9f26…5787 · 9af8e160…87ce · 533923f8…84f7 · 230cb185…1d70
Runs: 3 AB + 80 AC + 3 AD + 27 multi-source + 24 Bayes + 168 sweep = **305 checkpointed runs**
All numbers generated from results/analysis*.json via gen_macros.py. None hand-typed.

## Verdicts — 16 PASS, 3 FALSIFIED, 0 outstanding

| ID | Criterion | Result | Verdict |
|---|---|---|---|
| H1 massless dictionary global | err<ε all r; median<0.05 | median 1.91%, worst seed 2.56%, max 3.59% | **PASS** |
| H2 R_eff ∝ 1/m | \|slope−1\|≤0.15, R²≥0.98 | 0.9911±0.0219, R²min 0.9890, 0 censored | **PASS** |
| Robustness ε=0.10 | \|slope−1\|≤0.20 | 0.936±0.072 (R²min 0.952) | **PASS** |
| Robustness ε=0.30 | \|slope−1\|≤0.20 | 1.015±0.028 | **PASS** |
| H3 cycle tracks forward | within ×2 | 80/80 censored; max cycle err 0.163 | **FALSIFIED** |
| D1 biharmonic null | frac(err<ε)≤0.10 | 0.000; median err 0.855 | **PASS** |
| D2 cycle small for biharmonic | frac≥0.90 | min 0.600 | **FALSIFIED** |
| M0 multi-source control | H1 criteria | censored; median 1.30% | **PASS** |
| M1 multi R_eff ∝ 1/m, signed dev | slope, R², resid<0 | 1.0009±0.0408, R²min 0.9842; resid -0.220, -0.052 | **PASS** |
| M2 s_eff ∝ m (observable-only) | \|slope−1\|≤0.25 | 0.8958±0.0250, R²min 0.9968 | **PASS** |
| M3 prefactor consistency | ≤25% | 0.601±0.051; dev 3.3% | **PASS** |
| S1 model-class invariance | max/min ≤1.35 | **1.256**; 5/5 learners, coverage 8/8 each | **PASS** |
| S1b per-learner slope | \|slope−1\|≤0.20 | hgb 0.986, knn 0.987, mlp128 0.985, mlp32 0.961, mlp64 0.976 | **PASS** |
| S2 N_train convergence | ≤25%, 20k→80k | 17.0% | **PASS** |
| S2b undertrained → smaller R_eff | majority of masses | 4/8 | **FALSIFIED** |
| S3 10-seed precision | \|slope−1\|≤0.15, R²≥0.98 | 0.9911±0.0219, R²min 0.9890 | **PASS** |
| S4 saturates information bound | ≤25% every mass | max dev **8.0%** | **PASS** |
| S4b Bayes bound scaling | \|slope−1\|≤0.10 | 1.0012, R² 0.9998; c_Bayes 0.638 | **PASS** |
| S5 closed-form prefactor (held out) | ≤20% at ε=0.10, 0.30 | 2.7% / 13.5% | **PASS** |

## Headline
- R_eff = (0.621 ± 0.052)/m; slope 0.9911 ± 0.0219 over 1.4 decades, 10 seeds.
- Saturates the learner-free Bayes bound to 8.0%; bound scales 1/m at slope 1.0012 (R² 0.9998).
- Spread across 5 model classes ≤ 1.256; 4× training data moves R_eff ≤ 17.0%.
- Cycle-consistency: 80/80 complete false negatives across the screened family.
- Multi-source: same law, plus an observable-only boundary s_eff ∝ m.

## Note for the manuscript
Both invariance diagnostics are worst at the SAME mass, m = 0.1334:
S1 spread 1.256 (grid max) and S4 ratio 0.920 (grid min).
Post-hoc reading only: R_eff is most sensitive where err(r) crosses ε shallowly.
Not registered; state as an observation or omit.

## Remaining before submission
1. Verify 4 bibliography entries still flagged `% VERIFY`: Maxwell 1856, Debye–Hückel 1923,
   Brunton SINDy PNAS 2016, Conneau ICLR 2018. (Six others verified, marked `% [V]`.)
2. English proofread, 6 pp.
3. Venue decision — see conversation; APS Open Science APC waiver closes 1 Sept 2026.
