# Four-chart Blender extension

Use the [shared pipeline](../README.md#run-the-complete-pipeline) with `--charts 4` and the [prepared Blender scene layout](DATA.md), including the 8,192-point initializer. Run each command from the repository root and choose a fresh output directory. The first command checks the entire pipeline with shorter schedules. The second uses the full training schedule.

```bash
python train_pipeline.py --charts 4 --smoke-test --data-root /path/to/chair --run output/chair-check --memory-gib 8
python train_pipeline.py --charts 4 --data-root /path/to/chair --run output/chair-full --memory-gib 8
```

| Stage | Short check | Full schedule |
| --- | ---: | ---: |
| Training / test views on chair | 8 / 3 at quarter size | 100 / 200 at original size |
| Vanilla 3DGS updates | 32 | 30,000 |
| FPS limit | 6,144 | 200,000 |
| UV mapping iterations | 600 | 40,000 |
| Freeze atlas after update | 10 | 4,000 |
| Begin residual training | 16 | 6,000 |
| Total PuzzleGS updates | 24 | 10,000 |

Both runs train the mapping from XYZ only. V3 initializes a 128×128 inverse grid and keeps samples within 0.025 scene units of the same Gaussian centers. It rejects degenerate or oversized surfels. It freezes the mapping, learns the 1024×1024 RGB atlas from the training images, then fits a residual layer. The packed 2×2 atlas uses 512×512 texels per chart.

Inspect `summary.json` for commands, timing, input indices, support counts and frozen parameter checks. The run saves effective configs and checkpoints under each stage. The full V3 schedule saves after updates 1000, 5999, 6000 and 10000. A fresh inference process renders the entire selected test split. In `inference/`, `atlas.png` shows the learned atlas and `preview-*.png` shows target, full V3 and pure Layer 0 from left to right. Metrics refer to full V3. The allocator limit applies to each PyTorch process. CUDA contexts and external libraries may allocate additional memory.

## Run individual stages

The commands below use the same full presets. Preserve the original scene coordinates. V3 verifies the SHA-256 digest of the exact XYZ file used to train the UV mapping.

```bash
scene=/path/to/chair
out=output/chair-stages

# 1. Train the 3DGS geometry.
python scripts/train.py configs/blender/geometry.yaml --data-root "$scene" --output "$out/geometry"

# 2. Extract Gaussian centers and use farthest-point sampling above 200,000 points.
python scripts/extract_points.py "$out/geometry/config.yaml" \
  --checkpoint "$out/geometry/checkpoints/30000.pth" \
  --output "$out/geometry/pcd.npy" --max-points 200000

# 3. Learn chart assignments and forward and inverse UV maps.
python scripts/train_mapping.py --points "$out/geometry/pcd.npy" --steps 40000 --output "$out/uv"

# 4. Freeze the UV maps and train the editable and residual layers.
python scripts/train.py configs/common/four_chart.yaml --data-root "$scene" --output "$out/puzzle" \
  --points "$out/geometry/pcd.npy" --uv-checkpoint "$out/uv/checkpoints/40000.pth"
```

## Resume appearance training

To resume V3 from a trusted post-update checkpoint, keep the original scene, effective config and seed, and select a new output directory. The saved iteration counts toward the configured total.

```bash
python scripts/train.py "$out/puzzle/config.yaml" --data-root "$scene" --output "$out/continued" \
  --resume "$out/puzzle/checkpoints/5999.pth" --memory-gib 8
```

The mapping checkpoints are inputs for V3 initialization. They contain network parameters, step and point digest. They do not contain optimizer state for continuing UV training.

## Render a trained Blender checkpoint

Use the effective YAML from the same run as the checkpoint. Only load trusted checkpoints. Historical files can contain pickled Python objects.

```bash
python infer.py --config /path/to/puzzle_v3.yaml --checkpoint /path/to/10000.pth \
  --data-root /path/to/chair --output output/chair-test \
  --layer0-views 0 50 100 150 --preview --memory-gib 8
```

The default is every camera in `transforms_test.json` in file order. Use `--views 0 50` for a subset and select Layer 0 indices within that subset. The output contains clamped float32 CHW RGB arrays in `full/` and optional `layer0/`, plus per-view and mean full-render metrics in `summary.json`. The pure atlas uses unit shading, zero SH and no residual layer.

Four-chart checkpoints require `PuzzleGaussian3D_MultiChart`, the `multichart` UV backend and the full V3 renderer. The 2×2 atlas and mapping weights come from the checkpoint. Inference uses the bundled UV networks. Older run configurations with a provider-prefixed `_multichart` backend remain supported.
