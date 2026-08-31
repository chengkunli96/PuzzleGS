#!/bin/bash
# Ablation experiments for PuzzleGS V3 (default scene: dtu_scan114).
# Requires a trained our_uvmap checkpoint for the scene (see scripts/run_pipeline.sh).
# Usage: bash scripts/run_ablation_v3.sh [scene]
set -e
cd "$(dirname "$0")/.."

scene=${1:-dtu_scan114}

uv_dir=$(ls -d output/${scene}/our_uvmap/*/ | sort | tail -1)
uv_ckpt=${uv_dir}checkpoints/15000.pth
echo "Using UV checkpoint: ${uv_ckpt}"

for cfg in ablation_wo_residual_surfels ablation_wo_shading_texture \
           ablation_wo_alpha_texture ablation_wo_sh_residual ablation_wo_shading_reg; do
    echo "=== Ablation: ${cfg} ==="
    tmp_cfg=$(mktemp /tmp/${scene}_${cfg}.XXXX.yaml)
    sed -e "s#output/${scene}/our_uvmap/TIMESTAMP/checkpoints/15000.pth#${uv_ckpt}#g" \
        configs/${scene}/${cfg}.yaml > "${tmp_cfg}"
    python train.py "${tmp_cfg}" \
        --run_name ${cfg} \
        --workspace ./output/${scene}
done

echo "=== Ablation evaluation ==="
python eval_ablation_v3.py --scene ${scene} --output-root ./output --decomposed
