# PuzzleGS

**Learning Editable Texture Atlases from Object-Centric 3D Gaussian Splatting**

PuzzleGS turns a set of calibrated object photographs into Gaussian surfels with **one editable RGB texture atlas**. Replace the entire texture or paint a detail once in UV space, then render the result from new viewpoints without retraining.

[Installation](#installation) · [Run the complete pipeline](#run-the-complete-pipeline) · [Stage-by-stage training](#stage-by-stage-training) · [Inference](#inference-and-evaluation) · [Texture replacement and editing](#texture-replacement-and-editing)

## Method

The paper uses a **single UV chart**. Starting from a pretrained 3D Gaussian Splatting model, PuzzleGS learns a distortion-regularized mapping between the frozen geometry and a 2D square. The inverse mapping initializes surface-aligned Gaussians. During rendering, a local Jacobian approximation lets each pixel within a surfel sample a different atlas coordinate.

The editable surfels combine the shared atlas with local shading, alpha textures and view-dependent spherical harmonics (SH). A second layer of residual surfels recovers details that the atlas cannot represent well. This separation lets an edit change surface color while retaining learned shadows and highlights.

## Installation

Use Linux, Python 3.10, an NVIDIA GPU and a compatible CUDA toolkit. Follow the [installation guide](docs/INSTALL.md) to install PyTorch, PyTorch3D and the Python dependencies. From the repository root, build and verify the four native extensions.

```bash
./install.sh
```

## Run the complete pipeline

[Prepare a DTU or Blender scene](docs/DATA.md) and choose a new run directory outside the dataset. Both chart counts use [train_pipeline.py](train_pipeline.py). Run one command below or [train stage by stage](#stage-by-stage-training).

**Single chart · Paper method** — DTU scan55

```bash
python train_pipeline.py --charts 1 --data-root /path/to/dtu/scan55 --run output/scan55
```

**Four charts · Extension** — [Blender chair with the required initializer](docs/DATA.md#blender-four-chart-inputs)

```bash
python train_pipeline.py --charts 4 --layer1-color shared_atlas --data-root /path/to/chair --run output/chair
```

Choose how Layer 1 gets its color with `--layer1-color` or `model_cfg.layer1_color` in the PuzzleGS YAML. Both options work with either chart count.

- `local_rgb` (paper default) learns independent RGB patches for detail surfels.
- `shared_atlas` samples the frozen RGB atlas at each detail surfel’s own UV coordinates. Layer 0 stays fixed while Layer 1 learns geometry, opacity, scalar shading and SH coefficients.

The full pipeline trains all four stages and renders the test split. Open `inference/preview-000.png` in the run directory to compare the reference, full reconstruction and Layer 0 atlas-only render. You can now [edit the texture](#texture-replacement-and-editing).

For a quick check, add `--smoke-test` and use a separate directory. Use `--memory-gib` to adjust the default 8 GiB PyTorch allocator limit per training process.

## Stage-by-stage training

Choose a new run directory and set `charts=1` or `charts=4`. Both use the same four commands.

```bash
scene=/path/to/dtu/scan55
run=output/scan55
charts=1

# 1. Train the 3DGS geometry.
python train_pipeline.py --run "$run" --stage geometry --data-root "$scene" --charts "$charts"

# 2. Extract Gaussian centers.
python train_pipeline.py --run "$run" --stage extract

# 3. Learn the forward and inverse UV maps.
python train_pipeline.py --run "$run" --stage uv

# 4. Freeze the UV maps and train the editable and residual layers.
python train_pipeline.py --run "$run" --stage puzzle
```

Each stage reads the run settings and previous outputs from `$run`. Set optional flags such as `--layer1-color shared_atlas` or `--smoke-test` on the geometry command. For custom settings, see the underlying [single-chart](docs/SINGLE_CHART.md) and [four-chart](docs/BLENDER.md#run-individual-stages) commands.

## Inference and evaluation

After stage 4, render the held-out views. Skip this command if you ran the complete pipeline.

```bash
python train_pipeline.py --run "$run" --stage inference
```

See `$run/inference/summary.json` for per-view and mean PSNR and SSIM. For an existing checkpoint outside the pipeline, use [infer.py](infer.py) with the matching configuration and scene.

```bash
python infer.py --config output/scan55/puzzle/config.yaml \
  --checkpoint output/scan55/puzzle/checkpoints/10000.pth \
  --data-root /path/to/dtu/scan55 --output output/scan55/render \
  --layer0-views 0 1 2 --preview
```

This renders all test views and saves atlas-only comparisons for views 0, 1 and 2. See [layer evaluation](docs/SINGLE_CHART.md#evaluate-the-layers-separately) to inspect shading and residuals separately.

## Texture replacement and editing

The editor loads the final checkpoint from the run directory for either chart count. We provide a few [sample textures](src/assets/textures) for reference.

```bash
run=output/scan55  # Use output/chair for the four-chart example.
edits="$run/edits"
```

### Replace the texture

For `shared_atlas`, whole-texture replacement scales the SH coefficients of both layers to 10% to reduce color leakage. Reconstruction and local painting use the full SH coefficients.

```bash
# Checkerboard
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace src/assets/textures/chessboard.png --output "$edits/chessboard"

# Red brick
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace src/assets/textures/red_brick.png --output "$edits/red_brick"

# Your own texture (use an opaque RGB or RGBA PNG)
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace /path/to/texture.png --output "$edits/custom"
```

### Edit a local region

Export the learned atlas.

```bash
python train_pipeline.py --run "$run" --stage edit --export-only --output "$edits/source"
```

Edit `$edits/source/texture_map.png` and save it as `$edits/painted.png` without resizing. For four charts, preserve the 2 × 2 layout. Render the changed texture from three test views.

```bash
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --paint "$edits/painted.png" --output "$edits/local"
```

For a standalone checkpoint, replace `--run "$run"` with `--checkpoint /path/to/model.pth --config /path/to/config.yaml` in the edit commands.
