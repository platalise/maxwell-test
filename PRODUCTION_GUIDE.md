# PRODUCTION_GUIDE.md — Maxwell test, invariance sweeps (PREREG_S)

PREREG_S sha256: `230cb18570574142dd815d234c9174fd4eed13ae43a84da7d9893386dd431d70`

Everything here is **CPU-only sklearn** — no GPU, no CUDA. The RTX 4080 is
idle for this project; what matters is core count. All runs are checkpointed
per `(config, seed)` with atomic writes and **skip-if-exists**, so any command
can be interrupted and re-issued; completed work is never redone.

---

## 0a. Zip hygiene — read once

Distributed zips contain **code, pre-registrations, documentation and the
manuscript only**. They deliberately contain no `results/`, `results_sweep/` or
`figures/`, so extracting one over a live working directory can never overwrite
a checkpoint or an analysis file. Earlier zips did not respect this; see
RECOVERY.md if you extracted one over production data.

Derived files (`analysis*.json`, `macros.tex`, figures) are never authoritative
— rebuild them from checkpoints with the analysis block in section 2.

---

## 0. Environment

```bash
python3 -m pip install numpy scipy scikit-learn matplotlib
cd maxwell_test
sha256sum -c PREREG.lock          # verify all four pre-registrations
```

Windows: same, with `python` instead of `python3`, and
`Get-FileHash PREREG_S.md -Algorithm SHA256`.

---

## 1. What is already done (shipped in the zip)

| Stage | Runs | Status |
|---|---|---|
| Parent single-source (AB, AC×8m, AD) | 30 | complete, 3 seeds |
| Multi-source (MB, MC×8m) | 27 | complete, 3 seeds |
| **S4** Bayes bound, full mass grid | 24 | **complete** |
| **S5** held-out c(ε) test | — | **complete** (re-analysis) |
| S1 pilot (`knn`, `hgb` at m-idx 4, 7) | 12 | pilot only |

So the two axes that could have **falsified** the framing are already settled.
What remains is precision and coverage.

---

## 1b. Pre-flight — run this before any long job (~4 min)

Exercises **every** code path at one mass, so a construction error cannot
surface three hours into a sweep:

```bash
for K in mlp32 mlp64 mlp128 knn hgb; do python3 src/sweep.py learner $K 7; done
python3 src/sweep.py ntrain 5000 7
python3 src/sweep.py seeds 7
python3 src/analyze_sweep.py | head -20
```

All eight commands must complete without a traceback. Windows: `python`.

---

## 2. Remaining production — exact commands

Mass indices are `0..7` (m = 0.050, 0.082, 0.133, 0.218, 0.356, 0.581, 0.949, 1.550).
Each command below covers **all 3 seeds** for the mass indices listed.

### S1 — model-class invariance (~2.5 CPU-h)

```bash
for K in mlp32 mlp64 mlp128 knn hgb; do
  python3 src/sweep.py learner $K 0 1 2 3 4 5 6 7
done
```

### S2 — training-set-size invariance (~2 CPU-h)

```bash
for N in 5000 20000 80000; do
  python3 src/sweep.py ntrain $N 0 1 2 3 4 5 6 7
done
```

### S3 — seeds 3 → 10 (~40 CPU-min)

```bash
python3 src/sweep.py seeds 0 1 2 3 4 5 6 7
```

### Analysis + figures

**Order matters.** Figure scripts only *read* the `analysis*.json` files; they
never regenerate them. Running a figure script after new checkpoints, without
re-running its analysis script first, would plot stale numbers. Every figure
script now refuses to run in that situation and tells you which command to
issue, so the order below is enforced rather than merely documented.

```bash
python3 src/inventory.py          # what is on disk (run this first if confused)
python3 src/analyze.py
python3 src/analyze_multi.py
python3 src/analyze_sweep.py     # writes results/analysis_sweep.json + macros
python3 src/figures.py
python3 src/fig_multi.py
```

---

## 3. Parallel dispatch

The workload is embarrassingly parallel **over mass index**. Do not parallelize
within a command — sklearn already threads BLAS, and oversubscription is the
usual cause of the slowdown.

### Windows (PowerShell, i9 13th gen)

```powershell
$env:OMP_NUM_THREADS = "2"
$jobs = @()
foreach ($K in @("mlp32","mlp64","mlp128","knn","hgb")) {
  foreach ($i in 0..7) {
    $jobs += Start-Job -ScriptBlock {
      param($k,$idx)
      Set-Location $using:PWD
      python src/sweep.py learner $k $idx
    } -ArgumentList $K,$i
    while ((Get-Job -State Running).Count -ge 6) { Start-Sleep -Seconds 5 }
  }
}
Wait-Job $jobs; Receive-Job $jobs | Tee-Object -FilePath logs/S1.log
```

### Linux / macOS M4

```bash
mkdir -p logs
export OMP_NUM_THREADS=2
for K in mlp32 mlp64 mlp128 knn hgb; do
  for i in 0 1 2 3 4 5 6 7; do echo "$K $i"; done
done | xargs -P 6 -n 2 sh -c 'python3 src/sweep.py learner $0 $1' \
     2>&1 | tee logs/S1.log
```

Wall-clock with 6 workers: **S1 ≈ 25 min, S2 ≈ 20 min, S3 ≈ 7 min.**

MacBook M4 note: this project is pure sklearn/NumPy — none of the MPS
constraints from the PyTorch projects apply. `float64` is fine here.

---

## 4. Pass/fail criteria (locked, do not renegotiate)

| ID | Criterion |
|---|---|
| S1 | max/min of seed-averaged `R_eff` across the 5 learners ≤ **1.35** at every mass |
| S1b | each learner separately: \|slope − 1\| ≤ 0.20 |
| S2 | \|R_eff(80k)/R_eff(20k) − 1\| ≤ **0.25** at every mass |
| S2b | R_eff(5k) < R_eff(20k) at a majority of masses (signed) |
| S3 | 10-seed slope: \|slope − 1\| ≤ 0.15, per-seed R² ≥ 0.98 |
| S4 | ✅ passed: \|R_eff/R_eff^Bayes − 1\| ≤ 0.25 at every mass |
| S5 | ✅ passed: \|c(ε)/c_theory(ε) − 1\| ≤ 0.20 at ε = 0.10 and 0.30 |

`analyze_sweep.py` prints the verdicts. Any deviation from the locked protocol
goes in `AMENDMENTS.md` — **appended, never edited**.

---

## 5. Troubleshooting

- **A run seems stuck.** `mlp128` and `hgb` at small m are the slow ones
  (~3 min/run). Check `ls results_sweep/ | wc -l` is still growing.
- **Kill and resume.** Safe at any point; atomic writes mean no partial JSON.
  Re-issue the same command.
- **Re-running gives identical numbers.** Correct — checkpoints are skipped.
  To force a re-run, delete the specific `ckpt_SW_*.json`. Never delete the
  whole directory, and **never delete or overwrite a prior packaged zip.**
- **`InvalidParameterError: The 'loss' parameter of MLPRegressor ...`.** Fixed
  in this version (widths are now passed by keyword; recent scikit-learn makes
  `loss` the first positional parameter). If it reappears, you are running an
  older `src/sweep.py` — re-extract from the current zip. No checkpoints are
  affected: the exception fires before any write.
- **A figure still shows old numbers / `s1_learners_present` is short.** The
  analysis JSON is stale. Run `python src/inventory.py` to see what is actually
  on disk, then re-run the matching `analyze_*.py` before the figure script.
- **`[STALE] N checkpoint(s) are newer than ...`.** Working as intended: run
  the command it names.
- **`[WARN] S1 incomplete. coverage(masses/8) = {...}`.** Some learner has
  fewer than eight masses. The named learner/mass combinations still need to
  run; panel (b) of F5 is drawn only over fully covered masses and is labelled
  `[PARTIAL]` until every learner has every mass.
- **`analyze_sweep.py` reports `s1_complete: false`.** Expected until all five
  learners have all eight masses; partial results are still printed.
