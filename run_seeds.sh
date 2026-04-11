#!/usr/bin/env bash
# Step 1: 5-seed stability run.
# Runs train.py 5 times with seeds 1..5, each with a temporary config.
# Produces exp_NNN_rank{1,2,3}.json for each seed; prints the evaluate command at the end.
set -euo pipefail

SEEDS=(1 2 3 4 5)
MODEL_PATHS=()

for SEED in "${SEEDS[@]}"; do
    CFG="config_seed${SEED}.yaml"

    python3 - <<EOF
import yaml
with open('config.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['evolution']['seed'] = ${SEED}
with open('${CFG}', 'w') as f:
    yaml.dump(cfg, f)
EOF

    echo ""
    echo "=== Seed ${SEED} ==="
    python3 train.py --config "${CFG}"

    # collect the rank-1 model from the experiment that was just created
    LATEST_R1=$(ls -t models/*_rank1.json | head -1)
    MODEL_PATHS+=("${LATEST_R1}")

    rm -f "${CFG}"
done

echo ""
echo "=== All seeds done ==="
echo ""
echo "Best models:"
for P in "${MODEL_PATHS[@]}"; do
    echo "  ${P}"
done

echo ""
echo "Evaluate all rank-1 models together:"
echo "  python evaluate.py ${MODEL_PATHS[*]}"
