"""Driver. Usage:
  python run.py smoke                 # 2 m values, seed 0, quick sanity
  python run.py AB                    # baseline pair, all seeds
  python run.py AC <m_index> [m_idx2] # production for given m indices, all seeds
"""
import sys
import time

sys.path.insert(0, ".")
from core import M_GRID, SEEDS, run_one  # noqa: E402

OUT = "results"


def show(rec):
    r = rec["r_eff"]["0.20"]
    print(f"  {rec['pair']:>2} m={rec['m'] if rec['m'] else 0:7.4f} "
          f"seed={rec['seed']} R_eff={r if r else '>80 (censored)'} "
          f"med_err={rec['median_err_full']:.4f} "
          f"max_err={rec['max_err_full']:.4f} iters={rec['n_iter']}")


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    if mode == "smoke":
        show(run_one("AB", None, 0, OUT + "_smoke"))
        for m in (M_GRID[0], M_GRID[-1]):
            show(run_one("AC", float(m), 0, OUT + "_smoke"))
    elif mode == "AB":
        for s in SEEDS:
            show(run_one("AB", None, s, OUT))
    elif mode == "AD":
        for s in SEEDS:
            show(run_one("AD", None, s, OUT))
    elif mode == "AC":
        for idx in map(int, sys.argv[2:]):
            for s in SEEDS:
                show(run_one("AC", float(M_GRID[idx]), s, OUT))
    print(f"[done in {time.time() - t0:.1f}s]")
