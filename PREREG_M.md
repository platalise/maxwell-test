# PREREG ADDENDUM M — multi-source configurations

Date locked: 2026-08-08. Locked BEFORE any multi-source numerics.
Parents: PREREG.md (03bd9f26...5787), PREREG_D.md (9af8e160...87ce). This
addendum answers the manuscript's own stated limitation: does the scaling law
survive when radial symmetry is broken, and can the validity boundary be
located in an observable-only (field-strength) coordinate?

## Configurations
N_src = 3 point sources per configuration, positions uniform in the box
[-60, 60]^2 with minimum pairwise separation D_min = 40 (rejection sampling),
strengths independent, sign ± equiprobable, |q| ~ LogUniform[0.3, 3].
A fresh configuration is drawn FOR EVERY sample (train and test). Sample
point: pick one source uniformly, place the point at distance
d ~ LogUniform[0.05, 15] and uniform angle from it. Since D_min - 15 > 15,
the chosen source is always the nearest; d is the exact nearest-source
distance. Observables are the full superposed fields; disguises identical to
the parent protocol (domains A, B, C; domain D is not extended).

## Second scale, declared up front
Multi-source geometry introduces an inter-source scale D ~ 40-120. The
unscreened Laplacian background of the other sources contaminates the input at
relative level ~ d/D, which suppresses R_eff below c/m when 1/m is not small
against D. The scaling window is therefore pre-registered as the 6 masses
m >= 0.1334 (c/m <= ~5 << D_min); the two masses m = 0.05, 0.0817 are
predicted to deviate with R_eff BELOW the line fitted in the window (a signed
prediction; the opposite sign falsifies it).

## Pairs and runs
- MB (multi-source A->B): positive control; the pointwise dictionary
  E = u/eps0 survives superposition exactly. 3 seeds.
- MC (multi-source A->C): full m grid (8 values), 3 seeds.
Translator, N_train = 20,000, metric, eps = 0.20, seeds, checkpointing:
identical to parent (with A1 + A2).

## Test protocol and observables
(i) d-binned: 60 log-spaced d in [0.05, 15], 400 fresh configurations per bin;
err(d) = median relative error; R_eff per Eq. (parent), censoring at 15.
(ii) s-binned (observable-only coordinate): pool all test samples of the run;
bin by measured local speed s = |u| into 40 log-spaced bins over
[1e-3, 1e+1]; err_s(s) = median per bin (bins with < 50 samples discarded),
3-point median smoothing; s_eff = the LAST downward crossing of err_s through
eps as s increases (log-interpolated). Points near a source have large s and
small error, so err_s decreases with s; s_eff is the validity boundary
expressed purely in measured field strength, with prediction s_eff ∝ m.

## Pre-registered hypotheses
- M0 (positive control): MB satisfies the H1 criteria on d in [0.05, 15]
  (err < eps at all bins, every seed; median err < 0.05).
- M1 (primary): per-seed OLS of ln R_eff vs ln(1/m) over the 6-mass window
  gives |slope - 1| <= 0.20 with R^2 >= 0.97; and the two excluded masses fall
  below the fitted line (both se，s-averaged residuals negative).
- M2 (observable-only boundary): per-seed OLS of ln s_eff vs ln m over the
  same window gives slope +1 within |slope - 1| <= 0.25.
- M3 (diagnostic, non-binding): m * R_eff in the window is consistent with the
  single-source prefactor to within 25%.

## Outputs
ckpt_MB_s{seed}.json, ckpt_MC_m{m}_s{seed}.json (include both err(d) and
err_s(s) plus R_eff, s_eff); analysis extension; figure F4 (two panels:
R_eff vs 1/m and s_eff vs m, window and excluded points marked); macros MTM*;
manuscript subsection replacing the multi-source limitation.
