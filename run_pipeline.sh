#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME="neuralbandit-drift"

# Explicit order (comment out a line to skip a notebook)
NOTEBOOKS=(
    01_data_exploration
    02_contextual_bandit_environment
    03_neuralbandit1_stationary
    04_neuralbandit2_stationary
    05_neuralbandit3_original_stationary
    06_neuralbandit3_modified_stationary
    07_nonstationary
    08_neuralbandit1_adaptive
    09_neuralbandit2_adaptive
    10_neuralbandit3_adaptive
    11_baselines
    12_comparison
)

# Executed copies go to a temporary directory that is deleted on exit
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

total=${#NOTEBOOKS[@]}
i=0

for nb in "${NOTEBOOKS[@]}"; do
    i=$((i + 1))
    echo "[$i/$total] ▶ Running $nb"
    jupyter nbconvert --to notebook --execute "notebooks/$nb.ipynb" \
        --output "$nb.ipynb" --output-dir "$tmp" \
        --ExecutePreprocessor.kernel_name="$ENV_NAME" \
        --ExecutePreprocessor.timeout=-1
    echo "[$i/$total] ✔ Finished $nb"
done

echo "Pipeline complete."