# PREREG ADDENDUM D — fourth domain: biharmonic (no-analogy null)

Date locked: 2026-08-08. Locked BEFORE any domain-D numerics.
Parent: PREREG.md sha256 03bd9f26...5787 (H1-H3 already executed; this addendum
covers only the new domain and does not touch any parent quantity).

## Purpose
H2 established that a *screened* analogy has a finite validity radius R_eff ∝ 1/m.
The remaining logical cell is a theory with NO analogy to Laplace at any scale:
the method must distinguish "analogy valid locally" from "no analogy at all",
otherwise R_eff could be an artifact of the threshold machinery.

## Domain D ("plate/biharmonic shell")
Biharmonic operator, ∇⁴ w = ρ (Kirchhoff plate deflection). Green function
G = q r² ln(r/L) / 8π with gauge L = 0.01 (r² is biharmonic, so L is a
legitimate gauge choice placing the slope zero at r = L·e^{-1/2} ≈ 0.006,
below r_min = 0.05; the observable below is then sign-definite on the range).
Observable: slope field S = ∇G, |S| = q r (2 ln(r/L) + 1)/8π, radial.
Disguise: **[0.9·S_x, 0.9·S_y]**.

Information structure: the target q·r·(2 ln(r/L)+1) is not a function of the
domain-A observable q/r at ANY radius — the (q, r) degeneracy (factor-10 spread
in r at fixed q/r) never collapses, unlike domain C where it collapses for
mr ≪ 1. Best-dictionary error is therefore O(1) at essentially all radii.

## Protocol
Identical to parent (translator per A1+A2, N_train = 20,000, same test grid,
same metric, same ε = 0.20). Seeds {0,1,2}. Pair label "AD".

## Pre-registered hypotheses
- D1 (no-analogy null, primary): fraction of test radii with smoothed
  err(r) < ε is ≤ 0.10 in every seed. (Contrast: 1.00 for A→B; and for A→C the
  fraction is large at small m.) Small-r boundary effects (degeneracy truncation
  at extreme |q|/r) motivate the 10% allowance.
- D2 (diagnostic): cycle error A→D→A stays < ε at ≥ 90% of radii in every
  seed, reinforcing the H3 lesson (cycle-consistency certifies invertibility
  even when no valid analogy exists anywhere). Failure does not falsify D1.

## Outputs
Checkpoints ckpt_AD_s{seed}.json; F2 gains the A→D curve ("no analogy" tier);
macros MTDfracBelow, MTDmedErr; RESULTS.md verdict row.
