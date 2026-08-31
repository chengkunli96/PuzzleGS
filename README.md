# PuzzleGS: Learning Editable Texture Atlases from Object-Centric 3D Gaussian Splatting

Official implementation of **PuzzleGS**, an editable 3D Gaussian representation that organizes surface-aligned Gaussians as adaptive puzzle pieces in a shared canonical texture atlas. Texture replacement and painting modify only the global atlas, preserving geometry and the remaining appearance factors without retraining.

## Method Overview

PuzzleGS is trained in three stages:

1. **Geometry reconstruction** — Train a standard 3DGS (or 2DGS) model to obtain frozen surface geometry.
2. **Neural UV parameterization** — On the frozen geometry, learn a distortion-aware bidirectional mapping between 3D space and the atlas domain:
   - `UVNet`: `xyz -> uv` (with an optional `CuttingNet` for surfaces that require cuts)
   - `InvUVNet`: `uv -> xyz`

   Training combines cycle consistency, Chamfer distance, normal alignment, and an SVD-based distortion loss.
3. **PuzzleGS optimization** — Optimize surfels with a global 2D texture atlas. A customized CUDA rasterizer performs per-pixel atlas queries within each surfel footprint using a Jacobian-based texture-coordinate approximation.

Rendered color is factorized as:

```text
Texture surfel (Layer 0):
  color = shading_texture_sample * global_texture(uv + J * delta_xyz) + SH_residual

Residual surfel (Layer 1):
  color = per_surfel_rgb_texture_sample + SH_residual
```

Dual-layer training: Stage 0 trains Layer 0 texture surfels jointly with the global atlas; Stage 1 freezes Layer 0 and the atlas, then trains a residual surfel layer that recovers localized details poorly represented by a single atlas.

## Repository Structure

```text
.
├── train.py                      # Unified training entry (all three stages)
├── render_v3.py                  # Rendering / decomposition / metrics for PuzzleGS
├── eval_all_v3.py                # Batch evaluation over scenes
├── eval_ablation_v3.py           # Ablation evaluation
├── retexture_v3.py               # Global texture replacement test
├── extract_pcd.py                # Extract point cloud from geometry checkpoint (for UV stage)
├── make_chessboard.py            # Generate chessboard test textures
├── configs/<scene>/              # Per-scene configs (DTU)
│   ├── gaussian3d_base.yaml      #   Stage 1: 3DGS geometry
│   ├── gaussian2d_base.yaml      #   Stage 1 (alt.): 2DGS geometry
│   ├── our_uvmap.yaml            #   Stage 2: UV parameterization
│   ├── our_gaussian3d_v3.yaml    #   Stage 3: PuzzleGS
│   └── ablation_*.yaml           #   Ablations (dtu_scan114)
├── scripts/                      # Pipeline / ablation / retexture runners
├── models/
│   ├── gaussian3d.py             # 3DGS baseline
│   ├── gaussian2d.py             # 2DGS surfel baseline
│   ├── my_uv_map_gaussian3d.py   # UV parameterization stage
│   ├── puzzle_gs_v3.py           # PuzzleGS model
│   └── modules/my_uv_net.py      # UVNet / InvUVNet / CuttingNet / NormalMap
├── render/
│   ├── render.py                 # 3DGS renderer
│   ├── render_2dgs.py            # 2DGS renderer
│   └── puzzle_gs_v3_render.py    # PuzzleGS renderer
├── dataset/  losses/  utils/     # Data loading, losses, common utilities
└── submodules/
    ├── diff-puzzle-rasterization/   # PuzzleGS CUDA rasterizer
    ├── diff-gaussian-rasterization/ # 3DGS rasterizer
    ├── diff-surfel-rasterization/   # 2DGS rasterizer
    └── simple-knn/
```

## Installation

Linux + CUDA is required. Tested with PyTorch + CUDA 11.x.

```bash
pip install -r requirements.txt

# External CUDA/3D dependencies
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install "git+https://github.com/NVlabs/nvdiffrast"
pip install "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"

# Vendored CUDA rasterizers
pip install submodules/simple-knn
pip install submodules/diff-gaussian-rasterization
pip install submodules/diff-surfel-rasterization
pip install submodules/diff-puzzle-rasterization
```

## Data

The provided configs use the DTU dataset with the following layout:

```text
<repo_parent>/../data/dtu/scan114   # i.e. data_root_dir: ../../data/dtu/scan114
```

Adjust `dataset_cfg.data_root_dir` in `configs/<scene>/*.yaml` to your local data path if needed.

## Training

The full three-stage pipeline for one scene:

```bash
bash scripts/run_pipeline.sh dtu_scan114
```

Or run the stages manually:

### 1. Geometry

```bash
python train.py configs/dtu_scan114/gaussian3d_base.yaml --workspace ./output/dtu_scan114
```

Then extract the point cloud used by the UV stage:

```bash
python extract_pcd.py configs/dtu_scan114/gaussian3d_base.yaml \
  --resume_from output/dtu_scan114/gaussian3d_base/<timestamp>/checkpoints/30000.pth \
  --save_path   output/dtu_scan114/gaussian3d_base/<timestamp>/pcd.npy
```

### 2. UV parameterization

Set `model_cfg.init_from` and `model_cfg.pcd_load_from` in `configs/dtu_scan114/our_uvmap.yaml` (replace the `TIMESTAMP` placeholders with your run), then:

```bash
python train.py configs/dtu_scan114/our_uvmap.yaml --workspace ./output/dtu_scan114
```

### 3. PuzzleGS

Set `model_cfg.init_uv_map_from` in `configs/dtu_scan114/our_gaussian3d_v3.yaml` to the Stage-2 checkpoint, then:

```bash
python train.py configs/dtu_scan114/our_gaussian3d_v3.yaml --workspace ./output/dtu_scan114
```

Representative PuzzleGS config keys:

```yaml
model_cfg:
  init_mode: uv_grid           # initialize surfels from a UV grid via InvUVNet
  init_grid_resolution: 64
  stage_transition_iter: 6000  # Layer 0 -> Layer 1 transition
  texture_freeze_iter: 4000
  patch_size: 16
  tex_cfg: { resolution: 1024 }
  use_color_residual: True
  residual_sh_degree: 3
```

## Rendering & Evaluation

```bash
python render_v3.py configs/dtu_scan114/our_gaussian3d_v3.yaml \
  --checkpoint output/dtu_scan114/our_gaussian3d_v3/<timestamp>/checkpoints/10000.pth \
  --decomposed
```

Batch evaluation over scenes (auto-discovers the latest checkpoints under `output/`):

```bash
python eval_all_v3.py --scenes dtu_scan114 dtu_scan118 --decomposed
```

## Texture Replacement

```bash
bash scripts/run_retexture_v3.sh dtu_scan114
# or
python retexture_v3.py --scenes dtu_scan114 \
  --textures ./assets/mytexture/chessboard.png ./assets/mytexture/wood.png \
  --output-root ./output
```

The script saves the original atlas, swaps in each input texture, and renders the edited multi-view results.

## Ablations

Ablation configs for `dtu_scan114` (`ablation_wo_*.yaml`) cover residual surfels, shading texture, alpha texture, SH residual, and shading regularization:

```bash
bash scripts/run_ablation_v3.sh dtu_scan114
```

## Output Layout

```text
output/<scene>/<run_name>/<timestamp>/
├── checkpoints/    # model checkpoints
├── pcds/           # point cloud visualizations
├── config.yaml     # expanded config of the run
└── events.out.*    # TensorBoard logs
```

```bash
tensorboard --logdir ./output
```

## Acknowledgements

This codebase builds upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting), [Texture-GS](https://github.com/slothfulxtx/Texture-GS), [nvdiffrast](https://github.com/NVlabs/nvdiffrast), and [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn).

## License

MIT — see [LICENSE](LICENSE).
