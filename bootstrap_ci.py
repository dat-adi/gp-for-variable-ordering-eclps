"""
bootstrap_ci.py — Paired bootstrap confidence intervals for evaluation results.

Reads eval_results_n{N}.json (written by evaluate.py) and computes 95%
bootstrap CIs for ratio, win%, and lose% for every method vs DSATUR.

Bootstrap is paired: graphs are the resampling unit, so (method_bt[i],
dsatur_bt[i]) pairs are drawn together.  This preserves instance-level
correlation and gives correct intervals for per-graph metrics like ratio.

Usage:
    python bootstrap_ci.py --n-vertices 100
    python bootstrap_ci.py data/scratch/eval_results_n100.json
    python bootstrap_ci.py data/scratch/eval_results_n100.json --B 20000
    python bootstrap_ci.py --n-vertices 30 50 100           # all three scales
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from evaluate import _mean_bt_ratio, _win_tie_lose
from src.config import Config


# ─── Bootstrap core ───────────────────────────────────────────────────────────


def _bootstrap_stat(
    method_bts: list[int],
    dsatur_bts: list[int],
    stat_fn,
    B: int,
    rng: random.Random,
) -> tuple[float, float, float]:
    """
    Paired bootstrap CI for a scalar statistic.
    stat_fn(method_bts, dsatur_bts) -> float.
    Returns (point_estimate, lower_95, upper_95).
    """
    n = len(method_bts)
    pairs = list(zip(method_bts, dsatur_bts))
    point = stat_fn(method_bts, dsatur_bts)

    boot_vals = []
    for _ in range(B):
        sample = [pairs[rng.randint(0, n - 1)] for _ in range(n)]
        m = [p[0] for p in sample]
        d = [p[1] for p in sample]
        v = stat_fn(m, d)
        if v == v and v != float("inf"):   # drop nan / inf
            boot_vals.append(v)

    if len(boot_vals) < B // 2:
        return point, float("nan"), float("nan")
    boot_vals.sort()
    lo = boot_vals[int(len(boot_vals) * 0.025)]
    hi = boot_vals[int(len(boot_vals) * 0.975)]
    return point, lo, hi


def _ratio_fn(m, d):
    return _mean_bt_ratio(m, d)

def _win_fn(m, d):
    return _win_tie_lose(m, d)[0]

def _lose_fn(m, d):
    return _win_tie_lose(m, d)[2]


# ─── Per-file analysis ────────────────────────────────────────────────────────


def run_bootstrap_ci(results_path: str, B: int, seed: int):
    with open(results_path) as f:
        data = json.load(f)

    n_vertices = data.get("n_vertices", "?")
    dsatur_bts = data["dsatur"]

    skip = {"dsatur", "first_fail", "n_vertices", "holdout_path", "n_holdout", "graph_type"}
    methods = [k for k in data if k not in skip and isinstance(data[k], list)]

    print(f"\n{'='*90}")
    print(f"Bootstrap CI  (n={n_vertices},  B={B},  95% intervals,  seed={seed})")
    print(f"Source: {results_path}")
    print(f"{'='*90}")

    rng = random.Random(seed)

    hdr = f"{'Method':<24} {'Ratio':^24} {'Win%':^22} {'Lose%':^22}"
    print(f"\n{hdr}")
    print("─" * 94)

    for name in methods:
        bts = data[name]
        r_pt, r_lo, r_hi  = _bootstrap_stat(bts, dsatur_bts, _ratio_fn, B, rng)
        w_pt, w_lo, w_hi  = _bootstrap_stat(bts, dsatur_bts, _win_fn,   B, rng)
        l_pt, l_lo, l_hi  = _bootstrap_stat(bts, dsatur_bts, _lose_fn,  B, rng)

        def fmt_r(pt, lo, hi):
            if lo != lo:
                return f"{pt:.3f}  [  n/a  ]"
            return f"{pt:.3f}  [{lo:.3f}, {hi:.3f}]"

        def fmt_p(pt, lo, hi):
            if lo != lo:
                return f"{pt:5.1f}  [  n/a  ]"
            return f"{pt:5.1f}  [{lo:5.1f}, {hi:5.1f}]"

        print(f"{name:<24}  {fmt_r(r_pt,r_lo,r_hi):<22}  "
              f"{fmt_p(w_pt,w_lo,w_hi):<20}  {fmt_p(l_pt,l_lo,l_hi):<20}")

    # Save CI results
    out = {}
    rng2 = random.Random(seed)
    for name in methods:
        bts = data[name]
        r = _bootstrap_stat(bts, dsatur_bts, _ratio_fn, B, rng2)
        w = _bootstrap_stat(bts, dsatur_bts, _win_fn,   B, rng2)
        l = _bootstrap_stat(bts, dsatur_bts, _lose_fn,  B, rng2)
        out[name] = {
            "ratio":  {"point": r[0], "ci_lo": r[1], "ci_hi": r[2]},
            "win_pct": {"point": w[0], "ci_lo": w[1], "ci_hi": w[2]},
            "lose_pct": {"point": l[0], "ci_lo": l[1], "ci_hi": l[2]},
        }

    ci_path = Path(results_path).with_suffix("").as_posix() + f"_bootstrap_ci.json"
    with open(ci_path, "w") as f:
        json.dump({"n_vertices": n_vertices, "B": B, "alpha": 0.05, "methods": out}, f, indent=2)
    print(f"\nCI data saved -> {ci_path}")


# ─── Entry point ──────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Paired bootstrap CIs for evaluation results"
    )
    parser.add_argument(
        "results", nargs="*",
        help="eval_results_n{N}.json file(s). If omitted, use --n-vertices.",
    )
    parser.add_argument("--n-vertices", type=int, nargs="+", metavar="N",
                        help="Load data/scratch/eval_results_n{N}.json automatically.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--B", type=int, default=10000,
                        help="Bootstrap resamples (default: 10000)")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for reproducible CIs (default: 0)")
    args = parser.parse_args()

    paths: list[str] = list(args.results)

    if args.n_vertices:
        cfg = Config.load(args.config)
        for n in args.n_vertices:
            p = Path(cfg.paths.scratch_dir) / f"eval_results_n{n}.json"
            if not p.exists():
                print(f"[WARN] {p} not found — run evaluate.py --n-vertices {n} first")
            else:
                paths.append(str(p))

    if not paths:
        parser.error("Provide at least one results file or --n-vertices N")

    for path in paths:
        run_bootstrap_ci(path, args.B, args.seed)
