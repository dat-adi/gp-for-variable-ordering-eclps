#!/usr/bin/env bash
# run_option_c.sh — Evaluate adaptive_resdeg (Path C) across all scales.
#
# Stage 1: single-holdout evaluation at n=30, n=50, n=100 (seed=9999).
#           Includes adaptive_resdeg_c{1,2,5} alongside adaptive_c5.0 for direct comparison.
# Stage 2: cross-validation of the best c value across 5 seeds at each scale.
#
# Expected runtime: ~30–60 min depending on machine.
# Output lands in data/scratch/cv_n{30,50,100}.json and terminal stdout.
#
# Usage:
#   bash run_option_c.sh 2>&1 | tee run_option_c.log

set -euo pipefail

echo "========================================================"
echo " Path C: adaptive sat + (c/deg_range) * residual_deg"
echo " Started: $(date)"
echo "========================================================"

# ── Stage 1: single-holdout spot check ────────────────────────────────────────

echo ""
echo "=== Stage 1a: n=30 (seed=9999) ==="
python3 evaluate.py

echo ""
echo "=== Stage 1b: n=50 (seed=9999) ==="
python3 evaluate.py --n-vertices 50

echo ""
echo "=== Stage 1c: n=100 (seed=9999) ==="
python3 evaluate.py --n-vertices 100

# ── Stage 2: cross-validation (5 seeds: 9999,1111,2222,3333,4444) ─────────────

echo ""
echo "=== Stage 2a: cross-validate n=30 ==="
python3 cross_validate.py \
    --adaptive-c 5.0 \
    --adaptive-resdeg-c 1.0 2.0 5.0

echo ""
echo "=== Stage 2b: cross-validate n=50 ==="
python3 cross_validate.py \
    --n-vertices 50 \
    --adaptive-c 5.0 \
    --adaptive-resdeg-c 1.0 2.0 5.0

echo ""
echo "=== Stage 2c: cross-validate n=100 ==="
python3 cross_validate.py \
    --n-vertices 100 \
    --adaptive-c 5.0 \
    --adaptive-resdeg-c 1.0 2.0 5.0

echo ""
echo "========================================================"
echo " Done: $(date)"
echo "========================================================"
