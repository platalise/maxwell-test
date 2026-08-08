# PREREG — Experiment B: "Maxwell test" (automated analogy discovery with a measurable domain of validity)

Date locked: 2026-08-08
Author: Quang Nguyen (VNU-HCM IU), implementation assistant: Claude
Status: LOCKED before any data generation or training. Deviations go to AMENDMENTS.md (append-only).

## 1. Scientific question

Maxwell (1856, "On Faraday's Lines of Force") exploited the isomorphism between
incompressible potential flow and electrostatics: both are governed by the Laplace
equation, so a dictionary between the two theories exists and is *exact at all
distances*. A screened (Debye/Yukawa) theory, (∇² − m²)φ = ρ, is *locally*
isomorphic to the Laplace pair (its Green function K₀(mr)/2π reduces to the
log/1-r form for mr ≪ 1) but the isomorphism has a finite domain of validity
r ≲ 1/m.

Question: can a machine-learned dictionary (small translator network trained on
paired field observables, presented in deliberately different variables and
unit "shells") (i) recover the exact Maxwell dictionary between the two massless
theories, and (ii) *measure* the domain of validity of the analogy to the
screened theory as a physical quantity R_eff(m), with the parameter-free
prediction R_eff ∝ 1/m?

## 2. Domains and disguises (fixed before training)

All domains: 2D, single point source at origin, source strength q with
sign s = ±1 (P(±) = 1/2) and magnitude |q| ~ LogUniform[0.3, 3].
Observation point at radius r ~ LogUniform[0.05, 80], angle θ ~ Uniform[0, 2π).

- Domain A ("hydrodynamics shell"): potential flow velocity u = (q/2πr) r̂.
  Presented as **[ln(3.7·|u|), cos α, sin α]** where α is the direction angle of u
  (log-speed + heading; nonlinear, invertible reparametrization).
- Domain B ("electrostatics shell"): E-field of a 2D line charge,
  E = (q/2πε₀r) r̂ with ε₀ = 0.31 (arbitrary unit system).
  Presented as **[−0.25·E_x, +0.25·E_y]** (component form, one sign flip →
  reflection; a rigid disguise).
- Domain C ("screened/Debye shell"): F = −∇φ with φ = q·K₀(mr)/2π, i.e.
  |F| = q·m·K₁(mr)/2π, radial. Presented as **[1.6·F_x, −1.6·F_y]**.

Rationale for the information structure: from the domain-A observable one can
recover only (q/r, direction), never q and r separately. For A→B the target is
an exact pointwise function of the input (Maxwell dictionary exists globally).
For A→C the target q·m·K₁(mr) is NOT a function of q/r; it degenerates to one
only in the limit mr ≪ 1 (K₁(x) → 1/x). The best possible dictionary therefore
has an irreducible error that switches on at r ~ 1/m. This is the "domain of
validity of the analogy," and it is information-theoretic, not an artifact of
model capacity or extrapolation.

## 3. Translator and training protocol (fixed)

- Translator: sklearn MLPRegressor, hidden layers (64, 64), tanh activation,
  Adam, max_iter = 400, early_stopping = True (validation_fraction 0.1),
  n_iter_no_change = 20. Inputs and outputs standardized (StandardScaler fit on
  train split only).
- Two translators per pair, trained independently: forward (A→X) and backward
  (X→A). Cycle error A→X→A is a *diagnostic* (no joint cycle loss; recorded as
  secondary observable).
- Training set: N_train = 20,000 samples per translator, r ~ LogUniform[0.05, 80]
  (training covers the FULL radial range — failure of the screened dictionary is
  intrinsic, not an extrapolation effect).
- Test protocol: 60 radii on a log grid r ∈ [0.05, 80]; at each radius, 400
  independent (q, θ) draws. Error metric at radius r: median over draws of the
  relative vector error |ŷ − y| / (|y| + 10⁻¹²), computed in the disguised
  target representation.
- m grid (domain C): 8 values, m ∈ logspace(log10 0.05, log10 1.55, 8).
- Seeds: 3 per (pair, m) configuration; all randomness (data + MLP init) keyed
  by seed. Checkpoint JSON per (pair, m, seed) with skip-if-exists.

## 4. Pre-registered observables and hypotheses

Definitions:
- err(r): median relative error curve (per seed), smoothed by a 3-point median
  filter in log r.
- R_eff: smallest r at which err(r) crosses ε = 0.20 from below (log-linear
  interpolation between grid points). If no crossing in [0.05, 80], R_eff is
  right-censored at 80.
- Slope: per seed, OLS fit of ln R_eff vs ln(1/m) over all non-censored m;
  report mean ± sd over seeds.

H1 (Maxwell pair, massless↔massless): the A↔B dictionary is global.
  Success criterion: err(r) < ε = 0.20 for ALL test radii (R_eff censored at 80),
  in every seed, and median err over the full range < 0.05.

H2 (screened pair, primary): R_eff(m) ∝ 1/m.
  Success criterion: |slope − 1| ≤ 0.15 for the fit of ln R_eff vs ln(1/m),
  with per-seed R² ≥ 0.98.

H3 (secondary, diagnostic): cycle error A→C→A exhibits the same breakdown
  radius: R_eff^cycle within a factor 2 of R_eff^forward for every m.
  (Diagnostic only; failure does not falsify H1–H2.)

Robustness checks (pre-registered, reported regardless of outcome):
- ε ∈ {0.10, 0.30}: slope in H2 must remain within |slope − 1| ≤ 0.20.
- Linear-dictionary ablation: replace MLP by ridge regression on the same
  features; A↔B is NOT expected to pass H1 under the nonlinear disguise
  (the exact dictionary involves exp of the log-speed feature); the MLP is the
  minimal model. Reported as a control, no success criterion.

## 5. What would falsify the framing

- H1 fails (massless dictionary not flat): the "shells" are too adversarial for
  the stated model class → report as negative result, do not enlarge the model
  silently.
- H2 slope significantly ≠ −1 vs 1/m (equivalently ≠ +1 vs 1/m as registered
  above): the threshold-crossing definition of R_eff does not track the
  screening length → report, investigate only via amendment.

## 6. Outputs

- checkpoints: results/ckpt_{pair}_{m}_{seed}.json (atomic writes)
- figures (PDF + PNG + tab-separated .dat per panel):
  F1 field maps of the three domains (same multi-source configuration; visual
     demo only, no quantitative claim),
  F2 err(r) curves: A↔B and A↔C at three m values, threshold line,
  F3 log–log R_eff vs 1/m with slope fit.
- macros.json + macros.tex auto-generated from checkpoints (zero hand-typed
  numbers).
- RESULTS.md with explicit pass/fail per hypothesis.

No numerics executed before this file's SHA-256 was recorded in PREREG.lock.
