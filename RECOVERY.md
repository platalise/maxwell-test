# RECOVERY — restoring production state after the 2026-08-08 packaging error

## What happened
Zips shipped before this one wrongly included the assistant's sandbox
`results/` and `results_sweep/` directories (112 files). Extracting such a zip
over a working directory overwrites same-named files. Consequences:

- `results/analysis_sweep.json` was replaced by a 3-seed pilot version
  (n_sweep 12 vs 120, s3_n_seeds 3 vs 10). **This is the file to distrust.**
- Checkpoints for **seeds 0-2 only** may have been replaced by sandbox copies.
  They were produced by identical code with identical seeds, so values are
  numerically near-identical, but they did not come from your machine.
- Seeds 3-9, and every mass/learner the sandbox never ran, are untouched.

Checkpoints are the source of truth; every `analysis*.json`, `macros.tex` and
figure is derived and can be rebuilt.

## Option A — fast (5 min). Rebuild all derived files.
```powershell
python .\src\inventory.py          # confirm checkpoint counts first
python .\src\analyze.py
python .\src\analyze_multi.py
python .\src\analyze_sweep.py
python .\src\gen_macros.py
python .\src\figures.py
python .\src\fig_multi.py
python .\src\fig_sweep.py
```
Expected after this: `n_sweep` 120+, `n_parent_ac` 80, `s3_n_seeds` 10,
`s1_learners_present` all five. If not, `inventory.py` shows what is missing.

Defensible: the mixed-provenance checkpoints are numerically equivalent.

## Option B — clean (~30 min wall-clock). Single-machine provenance.
Regenerate every seed 0-2 checkpoint locally so the released package comes
from one machine.

```powershell
Get-ChildItem results\ckpt_*_s0.json, results\ckpt_*_s1.json, results\ckpt_*_s2.json | Remove-Item
Get-ChildItem results_sweep\*_s0.json, results_sweep\*_s1.json, results_sweep\*_s2.json | Remove-Item
```
Then re-run the production commands in PRODUCTION_GUIDE.md sections 2 and the
parent/multi-source stages; skip-if-exists preserves seeds 3-9. Finish with
Option A's analysis block.

Recommended if the reproduction package is part of the submission.

## Prevention
Zips from this point contain **code, pre-registrations, documentation and the
manuscript only** — no `results/`, no `results_sweep/`, no `figures/`.
Extract them over the working directory freely; they cannot touch data.
