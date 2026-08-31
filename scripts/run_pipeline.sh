#!/bin/bash
# Full PuzzleGS pipeline for one DTU scene:
#   Stage 1: geometry (3DGS)  ->  Stage 2: UV parameterization  ->  Stage 3: PuzzleGS V3
# Usage: bash scripts/run_pipeline.sh dtu_scan114
set -e
cd "$(dirname "$0")/.."

scene=${1:?usage: bash scripts/run_pipeline.sh <scene, e.g. dtu_scan114>}

echo "=== Stage 1/3: geometry (gaussian3d_base) ==="
python train.py configs/${scene}/gaussian3d_base.yaml \
    --workspace ./output/${scene}

geo_dir=$(ls -d output/${scene}/gaussian3d_base/*/ | sort | tail -1)
geo_ckpt=${geo_dir}checkpoints/30000.pth
echo "geometry checkpoint: ${geo_ckpt}"

echo "=== extract point cloud for UV training ==="
python extract_pcd.py configs/${scene}/gaussian3d_base.yaml \
    --resume_from "${geo_ckpt}" \
    --save_path "${geo_dir}pcd.npy"

echo "=== Stage 2/3: UV parameterization (our_uvmap) ==="
# our_uvmap.yaml 中的 init_from / pcd_load_from 含 TIMESTAMP 占位符, 这里替换为实际路径
uv_cfg=$(mktemp /tmp/${scene}_our_uvmap.XXXX.yaml)
sed -e "s#output/${scene}/gaussian3d_base/TIMESTAMP#${geo_dir%/}#g" \
    configs/${scene}/our_uvmap.yaml > "${uv_cfg}"
python train.py "${uv_cfg}" \
    --run_name our_uvmap \
    --workspace ./output/${scene}

uv_dir=$(ls -d output/${scene}/our_uvmap/*/ | sort | tail -1)
uv_ckpt=${uv_dir}checkpoints/15000.pth
echo "UV checkpoint: ${uv_ckpt}"

echo "=== Stage 3/3: PuzzleGS V3 (our_gaussian3d_v3) ==="
v3_cfg=$(mktemp /tmp/${scene}_our_gaussian3d_v3.XXXX.yaml)
sed -e "s#output/${scene}/our_uvmap/TIMESTAMP/checkpoints/15000.pth#${uv_ckpt}#g" \
    configs/${scene}/our_gaussian3d_v3.yaml > "${v3_cfg}"
python train.py "${v3_cfg}" \
    --run_name our_gaussian3d_v3 \
    --workspace ./output/${scene}

echo "=== pipeline complete for ${scene} ==="
