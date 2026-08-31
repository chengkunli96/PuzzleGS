#!/bin/bash
# Texture-swap (retexture) test for trained PuzzleGS V3 models.
# Usage: bash scripts/run_retexture_v3.sh [scene ...]
set -e
cd "$(dirname "$0")/.."

extra_args=()
if [ "$#" -gt 0 ]; then
    extra_args=(--scenes "$@")
fi

python retexture_v3.py \
    --output-root ./output \
    --textures \
        ./assets/mytexture/chessboard.png \
        ./assets/mytexture/ice.png \
        ./assets/mytexture/marble.png \
        ./assets/mytexture/wood.png \
        ./assets/mytexture/red_brick.png \
        ./assets/mytexture/cloud.png \
    "${extra_args[@]}"
