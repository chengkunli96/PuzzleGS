# PuzzleGS: Learning Editable Texture Atlases from Object-Centric 3D Gaussian Splatting

[Project page](https://chengkunli96.github.io/PuzzleGS/) · [Pretrained models](https://huggingface.co/chengkunli96/PuzzleGS) · [Installation](#installation) · [Training](#run-the-complete-pipeline) · [Texture editing](#texture-replacement-and-editing)

This repository contains the official implementation of **PuzzleGS**, a 3D Gaussian splatting representation for object-centric reconstruction and texture editing.

Given calibrated multi-view images, PuzzleGS learns a shared 2D albedo atlas over surface-aligned Gaussian surfels. By separating albedo from shading and view-dependent appearance, the representation supports texture replacement and local painting across novel views without retraining.

## Method

**Surface parameterization.** In the single-chart formulation, we learn a forward map $\phi$ from the reconstructed surface to a square UV domain and an inverse map from UV coordinates to 3D. We keep the initial 3DGS geometry fixed and optimize the maps using cycle consistency, surface coverage, distortion regularization, and normal alignment. We initialize surfel centers by mapping a regular UV grid back to 3D.

**Per-pixel texture sampling.** For a ray intersecting surfel $i$ at $\mathbf{p}$, the rasterizer approximates the UV coordinates by linearizing $\phi$ at the surfel center $\boldsymbol{\mu}_i$.

$$
\mathbf{u}_i(\mathbf{p}) \approx
\phi(\boldsymbol{\mu}_i) + \mathbf{J}_{\phi}(\boldsymbol{\mu}_i)(\mathbf{p} - \boldsymbol{\mu}_i).
$$

This approximation allows pixels within a single surfel footprint to sample distinct atlas locations without evaluating the mapping network at every pixel.

**Appearance decomposition.** The texture layer (Layer 0) combines the shared albedo atlas with per-surfel shading and view-dependent spherical harmonics (SH). Local alpha textures determine each surfel's spatial support. After fitting Layer 0, we freeze it and optimize a residual layer (Layer 1) to recover localized reconstruction errors.

A single chart can introduce seams, overlap, and distortion on surfaces with holes. The four-chart extension packs four local parameterizations into a single atlas in a 2 × 2 layout. Both parameterizations use the same rendering and editing interface.

## Experimental results

**Novel-view synthesis.** We evaluate the full representation on held-out views before editing. We average the scores over test views within each scene, then give each scene equal weight. All three evaluations use local RGB textures in the residual layer (`local_rgb`).

| Dataset | Scenes | Test views | Charts | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| DTU | 10 | 40 | 1 | 30.08 | 0.9099 | 0.1196 |
| BlendedMVS | 5 | 69 | 4 | 23.618 | 0.8677 | 0.1404 |
| NeRF Synthetic (Blender) | 5 | 1,000 | 4 | 33.189 | 0.9768 | 0.0183 |

DTU evaluation applies the ground-truth foreground mask and uses LPIPS-VGG. BlendedMVS and Blender use full images composited over black and LPIPS-Alex. LPIPS values are comparable within each dataset.

**UV mapping quality.** Across the ten DTU scenes, the single-chart model occupies 52.51% of the atlas on average. Of the occupied texels, 1.77% are covered by more than one mapped surface triangle. The [project page](https://chengkunli96.github.io/PuzzleGS/#evaluation) reports the full comparison, including conformal and area distortion.

## Installation

The implementation requires Linux, an NVIDIA GPU, PyTorch, PyTorch3D, and a compatible CUDA toolkit. The [installation guide](docs/INSTALL.md) describes the tested Python 3.10 environment. After installing the dependencies, build and verify the CUDA extensions from the repository root.

```bash
./install.sh
```

## Pretrained models

We release [19 scene-specific checkpoints](https://huggingface.co/chengkunli96/PuzzleGS) corresponding to the interactive gallery. Relative to the benchmark, the gallery omits DTU scan 65 and uses one chart for BlendedMVS Man and Blender Hotdog. DTU scan 83 and all Blender and BlendedMVS gallery models use `shared_atlas` for texture editing. The [model manifest](https://huggingface.co/chengkunli96/PuzzleGS/blob/main/manifest.json) records the chart count, residual color configuration, and checksums for each scene.

The Blender Chair example exports the learned RGB atlas without loading scene images or cameras.

```bash
python -m pip install huggingface_hub
model=checkpoints/blender/chair
hf download chengkunli96/PuzzleGS blender/chair/model.pth blender/chair/config.yaml \
  --local-dir checkpoints

python train_pipeline.py --stage edit --checkpoint "$model/model.pth" \
  --config "$model/config.yaml" --export-only --output output/chair-atlas
```

The exported file is `output/chair-atlas/texture_map.png`. Rendering requires the corresponding [scene images and cameras](docs/DATA.md) in the coordinate frame used for training.

## Run the complete pipeline

[Data preparation](docs/DATA.md) describes the supported camera formats and scene layouts. Each run requires a new directory outside the dataset. The pipeline runs the four training stages followed by held-out evaluation.

**Single chart (DTU scan 55).** The paper's formulation uses local RGB textures for the residual surfels.

```bash
python train_pipeline.py --charts 1 --layer1-color local_rgb \
  --data-root /path/to/dtu/scan55 --run output/scan55
```

**Four charts (Blender Chair).** The four-chart preset requires a [geometry initializer](docs/DATA.md#blender-four-chart-inputs) in the scene directory. The command below uses the gallery configuration. For the reconstruction setting in the table, set `--layer1-color local_rgb`.

```bash
python train_pipeline.py --charts 4 --layer1-color shared_atlas \
  --data-root /path/to/chair --run output/chair
```

The residual color source is independent of the chart count. Set it with `--layer1-color` or `model_cfg.layer1_color` in YAML.

| Configuration | Layer 1 appearance | Effect of atlas replacement |
|:--|:--|:--|
| `local_rgb` (default) | Each residual surfel learns a local RGB texture. | Residual surfels can retain the original color in regions with poor UV coverage. |
| `shared_atlas` | Residual surfels sample the frozen atlas at their own UV coordinates and learn their own geometry, opacity, shading, and SH coefficients. | Both layers sample the replacement texture. |

The `--smoke-test` option runs a reduced schedule for installation checks. The default PyTorch allocator limit is 8 GiB per training process and can be adjusted with `--memory-gib`.

### Stage-by-stage training

The geometry stage records the run configuration. Subsequent stages reuse these settings and the preceding checkpoints.

```bash
scene=/path/to/dtu/scan55
run=output/scan55-stages
charts=1
color=local_rgb

# 1. Reconstruct the initial 3DGS geometry.
python train_pipeline.py --run "$run" --stage geometry --data-root "$scene" \
  --charts "$charts" --layer1-color "$color"

# 2. Extract Gaussian centers.
python train_pipeline.py --run "$run" --stage extract

# 3. Learn the forward and inverse UV maps.
python train_pipeline.py --run "$run" --stage uv

# 4. Freeze the UV maps and fit the texture and residual layers.
python train_pipeline.py --run "$run" --stage puzzle
```

For the four-chart example, set `scene=/path/to/chair`, `run=output/chair-stages`, `charts=4`, and `color=shared_atlas`. The [single-chart](docs/SINGLE_CHART.md) and [four-chart](docs/BLENDER.md) guides document the underlying training commands and presets.

## Inference and evaluation

After stage 4, evaluate the trained representation on all held-out views. The complete pipeline already includes this step.

```bash
python train_pipeline.py --run "$run" --stage inference
```

For a downloaded checkpoint, supply the matching configuration and scene explicitly.

```bash
model=checkpoints/blender/chair
python infer.py --checkpoint "$model/model.pth" --config "$model/config.yaml" \
  --data-root /path/to/chair --output output/chair-eval \
  --layer0-views 0 1 2 --preview
```

Both inference commands write per-view and mean PSNR and SSIM for the full model to `summary.json` in the inference output directory. These scores use the rendered images directly, without the additional DTU foreground mask used in the table.

For the selected views, `preview-*.png` shows the reference image, the full reconstruction, and the atlas-only rendering from left to right. The atlas-only rendering excludes Layer 1, shading, and SH contributions. See [layer-wise evaluation](docs/SINGLE_CHART.md#evaluate-the-layers-separately) for the appearance decomposition and additional metrics.

## Texture replacement and editing

Both operations modify the RGB atlas while preserving the trained geometry. The examples use a completed pipeline run and render three held-out views. Each command writes to a new directory and leaves the checkpoint unchanged.

```bash
run=output/scan55
edits="$run/edits"
```

### Texture replacement

A checkerboard reveals local stretching and discontinuities. The [example textures](src/assets/textures) also include a red brick pattern. Custom textures must be opaque RGB or RGBA PNG files.

```bash
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace src/assets/textures/chessboard.png --output "$edits/chessboard"

python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace src/assets/textures/red_brick.png --output "$edits/red_brick"

python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace /path/to/texture.png --output "$edits/custom"
```

With `shared_atlas`, full replacement scales the SH contributions of both layers to 10% to reduce residual color from the original appearance. Reconstruction and local editing retain the full SH contributions.

### Local texture editing

Export the learned atlas and create a working copy.

```bash
python train_pipeline.py --run "$run" --stage edit --export-only --output "$edits/source"
cp "$edits/source/texture_map.png" "$edits/painted.png"
```

Paint the desired region in `painted.png` and save it as an RGB PNG at the original resolution. Preserve the 2 × 2 layout for four-chart models. The editor compares the painted image with the exported atlas and updates only the modified texels.

```bash
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --paint "$edits/painted.png" --output "$edits/local"
```

For a downloaded model, replace `--run "$run"` with `--checkpoint "$model/model.pth" --config "$model/config.yaml"`. Supply `--data-root /path/to/scene` when rendering and set `edits` to a separate output directory.
