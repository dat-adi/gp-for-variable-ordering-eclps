"""
run_exp21.py — Overnight validation run for Exp 21.

Executes in order:
  1. evaluate.py at n=30, 50, 100  (saves eval_results_n{N}.json)
  2. c-tuning (leakage-free) at n=30, 50, 100
  3. Cross-validation of adaptive_c5.0 + sat_resdeg_a0.50 at n=30, 50, 100
  4. Bootstrap CI at n=30, 50, 100

All output is logged to data/scratch/exp21_log.txt and mirrored to stdout.
Run with:
    python3 run_exp21.py
"""
from __future__ import annotations

import sys
import time
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from evaluate import main as eval_main
from cross_validate import cross_validate, tune_adaptive_c
from bootstrap_ci import run_bootstrap_ci

LOG_PATH = Path("data/scratch/exp21_log.txt")
CANDIDATE_CS   = [1.0, 2.0, 5.0]
ADAPTIVE_C_CV  = [5.0]
RESDEG_ALPHA_CV = [0.50]
CV_SEEDS       = [9999, 1111, 2222, 3333, 4444]
N_SCALES       = [30, 50, 100]
BOOTSTRAP_B    = 10_000
CONFIG         = "config.yaml"


# ─── Logging ──────────────────────────────────────────────────────────────────

class _Tee:
    """Write to both stdout and a log file."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w")
        self._stdout = sys.stdout

    def write(self, msg):
        self._stdout.write(msg)
        self._file.write(msg)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        self._file.close()


def _section(title: str):
    bar = "═" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def _elapsed(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s//3600:02d}h{(s%3600)//60:02d}m{s%60:02d}s"


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    tee = _Tee(LOG_PATH)
    sys.stdout = tee
    t_total = time.time()

    cfg = Config.load(CONFIG)
    scratch = Path(cfg.paths.scratch_dir)

    try:
        # ── Stage 1: evaluate.py at all scales ────────────────────────────────
        _section("Stage 1 — evaluate.py (n=30, 50, 100)")
        for n in N_SCALES:
            t0 = time.time()
            print(f"\n{'─'*60}\n  evaluate  n={n}\n{'─'*60}")
            eval_main(
                model_paths=[
                    "models/sat_deg_a0.50.json",
                    "models/sat_deg_a1.00.json",
                ],
                config_path=CONFIG,
                n_vertices=n,
                holdout_seed=None,
            )
            print(f"  [done in {_elapsed(t0)}]")

        # ── Stage 2: adaptive-α c-tuning ──────────────────────────────────────
        _section("Stage 2 — adaptive-α c-tuning (val seeds, test on 9999)")
        for n in N_SCALES:
            t0 = time.time()
            print(f"\n{'─'*60}\n  tune  n={n}\n{'─'*60}")
            tune_adaptive_c(CANDIDATE_CS, CONFIG, n)
            print(f"  [done in {_elapsed(t0)}]")

        # ── Stage 3: cross-validation ──────────────────────────────────────────
        _section("Stage 3 — cross-validation (5 seeds)")
        for n in N_SCALES:
            t0 = time.time()
            print(f"\n{'─'*60}\n  cross-validate  n={n}\n{'─'*60}")
            cross_validate(
                model_paths=[
                    "models/sat_deg_a0.50.json",
                    "models/sat_deg_a1.00.json",
                ],
                config_path=CONFIG,
                n_vertices=n,
                seeds=CV_SEEDS,
                adaptive_cs=ADAPTIVE_C_CV,
                resdeg_alphas=RESDEG_ALPHA_CV,
            )
            print(f"  [done in {_elapsed(t0)}]")

        # ── Stage 4: bootstrap CI ─────────────────────────────────────────────
        _section("Stage 4 — bootstrap CI (B=10,000 paired resamples)")
        for n in N_SCALES:
            p = scratch / f"eval_results_n{n}.json"
            if not p.exists():
                print(f"  [SKIP] {p} not found")
                continue
            t0 = time.time()
            print(f"\n{'─'*60}\n  bootstrap CI  n={n}\n{'─'*60}")
            run_bootstrap_ci(str(p), B=BOOTSTRAP_B, seed=0)
            print(f"  [done in {_elapsed(t0)}]")

    finally:
        total = _elapsed(t_total)
        print(f"\n{'═'*70}\n  All stages complete — total runtime {total}\n{'═'*70}")
        sys.stdout = tee._stdout
        tee.close()
        print(f"Log saved -> {LOG_PATH}")


if __name__ == "__main__":
    main()
