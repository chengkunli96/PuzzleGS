# PuzzleGS: Learning Editable Texture Atlases from Object-Centric 3D Gaussian Splatting

> Given calibrated multi-view images, **PuzzleGS** learns a 3D Gaussian splatting representation with **one editable 2D texture atlas**.
> A single edit to the atlas changes the surface appearance across novel views without retraining.

Chengkun Li, Kai Chen, Shi Qiu, Jason Ying-Kuen Chan, Qi Dou<br>
*The Chinese University of Hong Kong*

[![Project Page](https://img.shields.io/badge/Project-Page-6C49DE.svg)](https://chengkunli96.github.io/PuzzleGS/)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-19%20Models-FFCC4D.svg)](https://huggingface.co/chengkunli96/PuzzleGS)
[![Texture Editing Demo](https://img.shields.io/badge/Demo-Texture%20Editing-228963.svg)](https://chengkunli96.github.io/PuzzleGS/#editing)

## 🌟 Highlights

- **Distortion-aware UV mapping.** The single-chart formulation learns a bidirectional map between the reconstructed surface and a square UV domain. The four-chart extension packs four local maps into one atlas.
- **Per-pixel texture sampling.** A custom CUDA rasterizer uses a local Jacobian to sample distinct texture coordinates within each Gaussian surfel.
- **Editable appearance.** Separating albedo from shading and view-dependent color enables texture replacement and local painting. A residual layer of surfels recovers fine details.

<details>
<summary>Method details and texture-coordinate approximation</summary>

We freeze the initial 3DGS geometry and optimize the forward and inverse maps using cycle consistency, surface coverage, distortion regularization, and normal alignment. Mapping a regular UV grid back to 3D initializes the surface-aligned surfels.

For a ray intersecting surfel $i$ at $\mathbf{p}$, we linearize the forward map $\phi$ at the surfel center $\boldsymbol{\mu}_i$ to approximate the texture coordinates.

```math
\mathbf{u}_i(\mathbf{p}) \approx
\phi(\boldsymbol{\mu}_i) + \mathbf{J}_{\phi}(\boldsymbol{\mu}_i)(\mathbf{p} - \boldsymbol{\mu}_i).
```

The texture layer (Layer 0) combines the shared albedo atlas with per-surfel shading and view-dependent spherical harmonics (SH). Local alpha textures control each surfel's spatial support. We then freeze Layer 0 and fit the residual layer (Layer 1).

A single chart can introduce seams or overlap on surfaces with holes. The four-chart extension uses a 2 × 2 layout and the same editing interface. Edits that cross chart boundaries may still exhibit discontinuities.

</details>

## 🚀 Quick Start

### Installation

Follow the [installation guide](docs/INSTALL.md) to set up Python 3.10, PyTorch, PyTorch3D, and CUDA on Linux with an NVIDIA GPU. From the repository root, build and verify the native extensions.

```bash
./install.sh
```

### Pretrained models

The [19 released checkpoints](https://huggingface.co/chengkunli96/PuzzleGS) correspond to the [interactive gallery](https://chengkunli96.github.io/PuzzleGS/#results). To inspect a learned atlas without downloading the dataset, use the Blender Chair model.

```bash
python -m pip install huggingface_hub
hf download chengkunli96/PuzzleGS blender/chair/model.pth blender/chair/config.yaml \
  --local-dir checkpoints

model=checkpoints/blender/chair
python train_pipeline.py --stage edit --checkpoint "$model/model.pth" \
  --config "$model/config.yaml" --export-only --output output/chair-atlas
```

The exported atlas is `output/chair-atlas/texture_map.png`. Rendering requires the corresponding [images and cameras](docs/DATA.md) in the training coordinate frame.

<details>
<summary>Render held-out views from a pretrained checkpoint</summary>

```bash
model=checkpoints/blender/chair
python infer.py --checkpoint "$model/model.pth" --config "$model/config.yaml" \
  --data-root /path/to/chair --output output/chair-eval \
  --layer0-views 0 1 2 --preview
```

This command evaluates the full model on all test views. For views 0, 1, and 2, each `preview-*.png` shows the reference, full reconstruction, and atlas-only rendering from left to right. The atlas-only rendering excludes shading, SH, and Layer 1.

</details>

<details>
<summary>Gallery checkpoints and benchmark settings</summary>

The paper evaluates 20 scenes with local RGB textures in the residual layer (Layer 1). The gallery omits DTU scan 65 and uses one chart for BlendedMVS Man and Blender Hotdog. DTU scan 83 and all Blender and BlendedMVS gallery models use `shared_atlas`. The [checkpoint manifest](https://huggingface.co/chengkunli96/PuzzleGS/blob/main/manifest.json) lists the chart count, color configuration, and checksums for each model.

</details>

## 📊 Experimental Results

We evaluate novel-view synthesis on held-out images before editing. Each scene contributes equally to its dataset average.

| Dataset | Scenes | Test views | Charts | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| DTU | 10 | 40 | 1 | 30.08 | 0.9099 | 0.1196 |
| BlendedMVS | 5 | 69 | 4 | 23.618 | 0.8677 | 0.1404 |
| NeRF Synthetic (Blender) | 5 | 1,000 | 4 | 33.189 | 0.9768 | 0.0183 |

Across the ten DTU scenes, the single-chart model uses **52.51% of the atlas** on average. Multiple surface triangles overlap on **1.77% of occupied texels**. See the [full comparison](https://chengkunli96.github.io/PuzzleGS/#evaluation) for reconstruction and UV distortion metrics.

<details>
<summary>Evaluation protocol</summary>

All rows use `local_rgb` for Layer 1. We average scores over test views within each scene before averaging across scenes. DTU uses ground-truth foreground masks and LPIPS-VGG. BlendedMVS and Blender use full images composited over black and LPIPS-Alex.

The inference scripts report per-view and mean PSNR and SSIM in `summary.json`. They score the rendered images directly, without the additional DTU foreground mask used in the table. See [layer-wise evaluation](docs/SINGLE_CHART.md#evaluate-the-layers-separately) for the appearance decomposition and additional metrics.

</details>

## 🛠️ Training

<details>
<summary>Repository layout and training presets</summary>

| Path | Purpose |
| --- | --- |
| [train_pipeline.py](train_pipeline.py) | Run the full pipeline or one stage at a time. |
| [infer.py](infer.py) and [edit_texture.py](edit_texture.py) | Render checkpoints and edit the atlas using [sample textures](assets/textures) or your own images. |
| [src/configs/](src/configs) | Training presets and [scan 114 ablations](src/configs/ablations/dtu_scan114). |
| [train.py](train.py), [extract_points.py](extract_points.py) and [train_mapping.py](train_mapping.py) | Individual training and point extraction commands for [single-chart](docs/SINGLE_CHART.md) and [four-chart](docs/BLENDER.md) runs. |
| [src/](src) | Models, datasets, losses, rendering and training code. |
| [extensions/](extensions) | CUDA rasterizers, KNN and bundled GLM headers. |
| [tests/](tests) | [CPU checks](docs/VALIDATION.md#cpu-checks) for presets, pipeline paths and checkpoint structure. |

For one chart, the pipeline uses the selected DTU preset (default `dtu_scan55`) and adjusts scene settings for Blender. For four charts, it combines the scene’s geometry preset with [the shared appearance preset](src/configs/common/four_chart.yaml). Each training stage saves its effective `config.yaml` in the run directory.

</details>

### Run the complete pipeline

[Prepare the scene](docs/DATA.md) and choose a new run directory outside the dataset. Both chart counts use `train_pipeline.py` for geometry reconstruction, point extraction, UV learning, appearance optimization, and test-view evaluation.

**Single chart · DTU scan 55**

```bash
python train_pipeline.py --charts 1 --layer1-color local_rgb \
  --data-root /path/to/dtu/scan55 --run output/scan55
```

**Four charts · Blender Chair**

The gallery configuration below requires the [Blender point cloud initializer](docs/DATA.md#blender-four-chart-inputs). For the benchmark configuration, set `--layer1-color local_rgb`.

```bash
python train_pipeline.py --charts 4 --layer1-color shared_atlas \
  --data-root /path/to/chair --run output/chair
```

<details>
<summary>Residual layer configuration</summary>

The chart count and the color source for Layer 1 are independent. Set the color source with `--layer1-color` or `model_cfg.layer1_color` in YAML.

| Configuration | Layer 1 color | Effect of texture replacement |
|:--|:--|:--|
| `local_rgb` (default) | Each residual surfel learns a local RGB texture. | Residual surfels can retain the original color. |
| `shared_atlas` | Residual surfels sample the frozen atlas at their own UV coordinates. | Both layers sample the replacement texture. |

In `shared_atlas` mode, Layer 1 learns its own geometry, opacity, shading, and SH coefficients while Layer 0 remains fixed.

</details>

<details>
<summary>Stage-by-stage training and evaluation</summary>

The geometry stage records the configuration. Subsequent stages reuse the same run directory and preceding checkpoints.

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

# Evaluate the final checkpoint on held-out views.
python train_pipeline.py --run "$run" --stage inference
```

For the four-chart example, set `scene=/path/to/chair`, `run=output/chair-stages`, `charts=4`, and `color=shared_atlas`. The [single-chart](docs/SINGLE_CHART.md) and [four-chart](docs/BLENDER.md) guides describe the underlying commands and presets.

For a short installation check, pass `--smoke-test` to the complete pipeline or the geometry stage. The default PyTorch allocator limit is 8 GiB per training process. Use `--memory-gib` to adjust it.

</details>

<a name="texture-replacement-and-editing"></a>

## 🎨 Texture Replacement and Editing

Both operations preserve the trained geometry and leave the checkpoint unchanged. The examples below render three test views from a completed run. Compare `original-*.png` and `edited-*.png` in each output directory.

```bash
run=output/scan55
edits="$run/edits"
```

**Texture replacement.** A checkerboard reveals stretching and seams. We provide [sample textures](assets/textures) for reference.

```bash
# Checkerboard
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace assets/textures/chessboard.png --output "$edits/chessboard"

# Red brick
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace assets/textures/red_brick.png --output "$edits/red_brick"

# Custom texture (opaque RGB or RGBA PNG)
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --replace /path/to/texture.png --output "$edits/custom"
```

**Local painting.** Export the atlas and edit a copy at the original resolution. Keep the 2 × 2 layout for four-chart models.

```bash
python train_pipeline.py --run "$run" --stage edit --export-only --output "$edits/source"
cp "$edits/source/texture_map.png" "$edits/painted.png"
```

Save `painted.png` as an RGB PNG. The editor updates only the modified texels.

```bash
python train_pipeline.py --run "$run" --stage edit --views 0 1 2 \
  --paint "$edits/painted.png" --output "$edits/local"
```

<details>
<summary>Editing pretrained checkpoints and controlling residual color</summary>

For a downloaded model, replace `--run "$run"` with `--checkpoint "$model/model.pth" --config "$model/config.yaml"`. Supply `--data-root /path/to/scene` when rendering and choose a new output directory for each edit.

With `shared_atlas`, texture replacement scales the SH contributions of both layers to 10% to reduce residual color from the original appearance. Reconstruction and local painting retain the full SH contributions.

</details>
