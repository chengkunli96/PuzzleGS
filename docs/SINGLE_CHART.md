# Single-chart training by stage

Use this guide to run the paper's method one stage at a time with the [DTU scan55 presets](../configs/dtu_scan55). The [complete pipeline](../README.md#run-the-complete-pipeline) already performs these four stages and runs test inference.

Start from the repository root with a [prepared DTU scene](DATA.md) and a fresh output directory. Keep the scene and its coordinate system fixed across stages. If you already have a stage's outputs, set the paths below to those files and continue with the next stage.

```bash
scene=/path/to/dtu/scan55
out=output/scan55
cfg=configs/dtu_scan55

# 1. Train the 3DGS geometry.
python scripts/train.py "$cfg/geometry.yaml" --data-root "$scene" --output "$out/geometry"

# 2. Extract Gaussian centers and use farthest-point sampling above the limit.
python scripts/extract_points.py "$out/geometry/config.yaml" \
  --checkpoint "$out/geometry/checkpoints/30000.pth" \
  --output "$out/geometry/pcd.npy" --max-points 16384

# 3. Learn the forward and inverse UV maps.
python scripts/train.py "$cfg/uv_mapping.yaml" --data-root "$scene" --output "$out/uv" \
  --geometry-checkpoint "$out/geometry/checkpoints/30000.pth" \
  --points "$out/geometry/pcd.npy"

# 4. Freeze the UV maps and train the editable and residual layers.
python scripts/train.py "$cfg/single_chart.yaml" --data-root "$scene" --output "$out/puzzle" \
  --uv-checkpoint "$out/uv/checkpoints/15000.pth"
```

For scan 114, use the [scan114 presets](../configs/dtu_scan114). To run an [appearance ablation](../configs/ablations/dtu_scan114), substitute its YAML file for `single_chart.yaml` in step 4.

## Evaluate the layers separately

Use the saved configuration and a trusted checkpoint from the same run. The evaluator uses the dataset path stored in the configuration and may download VGG weights for LPIPS.

```bash
python src/evaluate.py "$out/puzzle/config.yaml" \
  --checkpoint "$out/puzzle/checkpoints/10000.pth" \
  --out-dir "$out/eval" --skip-train --decomposed
```

Inside `$out/eval/`, inspect `texture_map.png` for the editable atlas, `test/renders/` for held-out views and `metrics.json` for reconstruction scores. The decomposition also shows how shading and residuals contribute to the final image.

To change the appearance, follow [texture replacement and editing](../README.md#texture-replacement-and-editing) with the checkpoint from stage 4.
