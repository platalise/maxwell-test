"""Staleness guard: refuse to plot from an analysis JSON older than its inputs."""
import glob
import os


def require_fresh(analysis_json, ckpt_globs, regen_cmd):
    if not os.path.exists(analysis_json):
        raise SystemExit(f"[STALE] {analysis_json} missing.\n  Run: {regen_cmd}")
    a_mtime = os.path.getmtime(analysis_json)
    newer = [p for g in ckpt_globs for p in glob.glob(g)
             if os.path.getmtime(p) > a_mtime + 1.0]
    if newer:
        raise SystemExit(
            f"[STALE] {len(newer)} checkpoint(s) are newer than {analysis_json}.\n"
            f"  e.g. {os.path.basename(newer[0])}\n"
            f"  The figure would show outdated numbers. Run: {regen_cmd}")
