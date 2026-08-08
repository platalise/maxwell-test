"""What is on disk. Run this whenever a figure or verdict looks wrong."""
import glob, json, os
from collections import Counter

def show(title, pat, keyfn):
    c = Counter()
    for p in glob.glob(pat):
        try: c[keyfn(json.load(open(p)))] += 1
        except Exception: c["<unreadable>"] += 1
    print(f"\n{title}  ({sum(c.values())} files)")
    for k, n in sorted(c.items()): print(f"  {k:<28} {n:>4} runs")

show("Parent single-source", "results/ckpt_A*.json", lambda d: d["pair"])
show("Multi-source", "results/ckpt_M*.json", lambda d: d["pair"])
show("Sweep learners (n_train=20000)", "results_sweep/ckpt_SW_*.json",
     lambda d: f'{d["kind"]} n={d["n_train"]}')
show("Bayes bound", "results_sweep/ckpt_BAYES_*.json", lambda d: "bayes")
print()
for f in ("results/analysis.json", "results/analysis_multi.json",
          "results/analysis_sweep.json", "results/macros.tex"):
    print(f"  {f:<34} {'MISSING' if not os.path.exists(f) else 'ok'}")
