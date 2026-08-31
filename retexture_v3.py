"""
PuzzleGS V3 纹理编辑能力测试脚本

对 10 个 DTU scene 的 PuzzleGS V3 模型，分别用多种纹理替换全局纹理，
渲染 train 和 test 视角的图像。

流程:
  1. 自动发现每个 scene 的最新 V3 实验和最高 iter checkpoint
  2. 加载模型 + checkpoint
  3. 保存原始纹理 → 替换为新纹理 (set_texture_map) → 渲染 → 恢复
  4. 对每种纹理执行步骤 3
  5. 保存渲染结果

Output structure:
    output/<scene>/our_gaussian3d_v3/<datetime>/retexture/<tex_name>/
    ├── train/
    │   └── renders/     # 渲染结果
    ├── test/
    │   └── renders/     # 渲染结果
    ├── original_texture.png    # 原始纹理图
    └── edited_texture.png      # 替换后的纹理图

Usage:
    # 默认使用 4 种纹理 (chessboard, ice, marble, wood)
    python retexture_v3.py

    # 指定纹理
    python retexture_v3.py --textures ./assets/mytexture/chessboard.png ./assets/mytexture/ice.png

    # 指定场景
    python retexture_v3.py --scenes dtu_scan55 dtu_scan114

    # 指定输出目录
    python retexture_v3.py --output-root ./output
"""
   
import os
import re
import json
import shutil
import argparse
from datetime import datetime
from functools import partial

import torch
import numpy as np
import cv2
from tqdm import tqdm

import yaml
from addict import Dict
from PIL import Image

# Project imports
from models import create_model, BaseModel
from dataset import create_dataset
from render import puzzle_gs_v3_render_all, puzzle_gs_v3_render_layer
from utils.logger import get_logger


# ==================== Default Config ====================

DEFAULT_SCENES = [
    'dtu_scan55',
    'dtu_scan65',
    'dtu_scan69',
    'dtu_scan83',
    'dtu_scan97',
    'dtu_scan106',
    'dtu_scan110',
    'dtu_scan114',
    'dtu_scan118',
    'dtu_scan122',
]

DEFAULT_TEXTURES = [
    './assets/mytexture/chessboard.png',
    './assets/mytexture/ice.png',
    './assets/mytexture/marble.png',
    './assets/mytexture/wood.png',
]

MODEL_NAME = 'our_gaussian3d_v3'
CONFIG_NAME = 'our_gaussian3d_v3'


# ==================== Image Utilities ====================


def save_image(tensor, path):
    """保存图像张量到文件: (3, H, W) 值域 [0, 1]"""
    if tensor.dim() == 3 and tensor.shape[0] == 3:
        arr = tensor.permute(1, 2, 0).detach().cpu().numpy()
    else:
        arr = tensor.detach().cpu().numpy()
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


# ==================== Auto-discovery ====================


def find_latest_experiment(output_root, scene, model_name=MODEL_NAME):
    """Find the latest experiment directory for a scene."""
    base_dir = os.path.join(output_root, scene, model_name)
    if not os.path.isdir(base_dir):
        return None
    date_pattern = re.compile(r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$')
    candidates = []
    for name in os.listdir(base_dir):
        full = os.path.join(base_dir, name)
        if os.path.isdir(full) and date_pattern.match(name):
            candidates.append((name, full))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def find_best_checkpoint(exp_dir):
    """Find the checkpoint with the highest iteration number."""
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    if not os.path.isdir(ckpt_dir):
        return None, None
    iter_pattern = re.compile(r'^(\d+)\.pth$')
    best_iter = -1
    best_path = None
    for name in os.listdir(ckpt_dir):
        m = iter_pattern.match(name)
        if m:
            iteration = int(m.group(1))
            if iteration > best_iter:
                best_iter = iteration
                best_path = os.path.join(ckpt_dir, name)
    if best_path is None:
        return None, None
    return best_path, best_iter


def find_config(scene, config_name=CONFIG_NAME, exp_dir=None):
    """Find config file for a scene."""
    if exp_dir is not None:
        run_config_path = os.path.join(exp_dir, 'config.yaml')
        if os.path.isfile(run_config_path):
            return run_config_path

    config_path = os.path.join('configs', scene, f'{config_name}.yaml')
    if os.path.isfile(config_path):
        return config_path
    return None


# ==================== Render ====================


def render_cameras(gaussians, cams, render_func, background, out_folder, log,
                   use_gt_background=False):
    """
    渲染所有相机并保存渲染结果（无 metric 计算）

    Args:
        gaussians: PuzzleGaussian3D_V3 模型
        cams: 相机列表
        render_func: partial render function
        background: 背景颜色 tensor
        out_folder: 输出文件夹
        log: logger
    """
    renders_dir = os.path.join(out_folder, 'renders')
    os.makedirs(renders_dir, exist_ok=True)

    for idx, viewpoint in enumerate(tqdm(cams, desc=f'Rendering to {out_folder}')):
        try:
            with torch.no_grad():
                render_pkg = render_func(
                    viewpoint_camera=viewpoint,
                    gaussians=gaussians,
                )
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
        except Exception as e:
            log.warning(f"Render failed for camera {idx}: {e}")
            continue

        # Apply alpha mask + background
        gt_alpha = viewpoint.alpha_mask.cuda() if viewpoint.alpha_mask is not None else None
        if gt_alpha is not None:
            mask = gt_alpha.expand_as(image)
            if use_gt_background:
                gt_image = torch.clamp(
                    getattr(viewpoint, 'gt_image_with_background', viewpoint.original_image).cuda(),
                    0.0, 1.0,
                )
                image = image * mask + gt_image * (1.0 - mask)
            else:
                image = image * mask + \
                        background[:, None, None].expand_as(image) * (1.0 - mask)

        img_name = viewpoint.image_name if hasattr(viewpoint, 'image_name') else f'{idx:05d}'
        save_image(image, os.path.join(renders_dir, f'{img_name}.png'))


def render_texture_layer_cameras(gaussians, cams, cfg, background, out_folder, log,
                                 use_gt_background=False):
    """Render only Stage-1 Layer 0 so UV distortion is not hidden by Layer 1."""
    os.makedirs(out_folder, exist_ok=True)
    for idx, viewpoint in enumerate(tqdm(cams, desc=f'Rendering Layer 0 to {out_folder}')):
        try:
            with torch.no_grad():
                image = puzzle_gs_v3_render_layer(
                    viewpoint_camera=viewpoint,
                    gaussians=gaussians,
                    cfg=cfg,
                    bg_color=background,
                    layer='tex',
                )
            if image is None:
                raise RuntimeError("Layer 0 rendering requires a Stage-1 checkpoint")
            image = torch.clamp(image, 0.0, 1.0)
        except Exception as e:
            log.warning(f"Layer 0 render failed for camera {idx}: {e}")
            continue

        gt_alpha = viewpoint.alpha_mask.cuda() if viewpoint.alpha_mask is not None else None
        if gt_alpha is not None:
            mask = gt_alpha.expand_as(image)
            if use_gt_background:
                gt_image = torch.clamp(
                    getattr(viewpoint, 'gt_image_with_background', viewpoint.original_image).cuda(),
                    0.0, 1.0,
                )
                image = image * mask + gt_image * (1.0 - mask)
            else:
                image = image * mask + background[:, None, None].expand_as(image) * (1 - mask)

        img_name = viewpoint.image_name if hasattr(viewpoint, 'image_name') else f'{idx:05d}'
        save_image(image, os.path.join(out_folder, f'{img_name}.png'))


# ==================== Load texture image ====================


def load_texture_image(texture_path, target_size):
    """
    加载纹理图像并调整大小

    Args:
        texture_path: 纹理图像路径
        target_size: (H, W) 目标尺寸

    Returns:
        texture_tensor: (3, H, W) float32 [0, 1] on CUDA
    """
    img = cv2.imread(texture_path)
    assert img is not None, f"Failed to read texture: {texture_path}"
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    H_target, W_target = target_size
    if img.shape[0] != H_target or img.shape[1] != W_target:
        img = cv2.resize(img, (W_target, H_target), interpolation=cv2.INTER_LINEAR)

    img = img.astype(np.float32) / 255.0
    # (H, W, 3) → (3, H, W)
    texture_tensor = torch.tensor(img, dtype=torch.float32, device="cuda").permute(2, 0, 1)
    return texture_tensor


# ==================== Retexture for one scene ====================


def retexture_one_scene(scene, cfg, ckpt_path, texture_paths, out_base_dir, log,
                        skip_train=False, render_layer0=False,
                        use_gt_background=False, output_suffix=''):
    """
    对单个 scene 进行多种纹理替换并渲染

    Args:
        scene: scene name
        cfg: 配置 (addict.Dict)
        ckpt_path: checkpoint 路径
        texture_paths: 纹理图像路径列表
        out_base_dir: 输出基础目录 (<exp_dir>/retexture/)
        log: logger
        skip_train: 跳过训练集渲染
    """
    # Create model and dataset
    gaussians: BaseModel = create_model(cfg.model_cfg, log, cfg.work_dir, cfg.get('debug', False))
    scene_data = create_dataset(cfg.dataset_cfg, log, cfg.work_dir, cfg.get('debug', False))

    # Initialize + load checkpoint
    gaussians.initialize(scene_data.scene_info.point_cloud, scene_data.cameras_extent)
    gaussians.setup_optim(cfg.optim_cfg)

    data = torch.load(ckpt_path, map_location='cuda')
    if isinstance(data, tuple):
        state_dict, iteration = data
    else:
        state_dict = data
        iteration = 0
    gaussians.load_state_dict(state_dict, cfg.optim_cfg)
    gaussians.eval()

    num_points = gaussians.get_num_points if hasattr(gaussians, 'get_num_points') else '?'
    stage = gaussians._stage if hasattr(gaussians, '_stage') else '?'
    n_layer0 = gaussians._n_layer0 if hasattr(gaussians, '_n_layer0') else '?'
    log.info(f"  Loaded checkpoint iter={iteration}, points={num_points}, stage={stage}, n_layer0={n_layer0}")

    # Get texture size
    tex_size = gaussians.global_texture_size
    log.info(f"  Texture size: {tex_size}x{tex_size}")

    # Prepare render function
    background = torch.tensor(cfg.dataset_cfg.background, dtype=torch.float32, device="cuda")
    render_func = partial(
        puzzle_gs_v3_render_all,
        cfg=cfg.render_cfg,
        bg_color=background,
        retain_grad=False,
        debug=False,
        render_rgb_only=False,
        render_rgb_shaded=False,
        render_shading_vis=False,
    )

    # Get cameras
    train_cams = scene_data.getTrainCameras()
    test_cams = scene_data.getTestCameras()

    # Save original texture
    original_texture = gaussians.get_texture_map()  # (3, H, W) [0, 1]

    # ==================== Process each texture ====================
    for tex_path in texture_paths:
        tex_name = os.path.splitext(os.path.basename(tex_path))[0]
        output_name = f'{tex_name}_gt_background' if use_gt_background else tex_name
        output_name += output_suffix
        out_dir = os.path.join(out_base_dir, output_name)
        os.makedirs(out_dir, exist_ok=True)

        log.info(f"\n  --- Texture: {tex_name} ---")

        # Save original texture map
        save_image(original_texture, os.path.join(out_dir, 'original_texture.png'))

        # Load and apply new texture
        new_texture = load_texture_image(tex_path, (tex_size, tex_size))  # (3, H, W) [0, 1]
        gaussians.set_texture_map(new_texture)  # converts to logit space internally
        log.info(f"  Applied texture: {tex_path}")

        # Save edited texture map (verify via get_texture_map)
        edited_texture = gaussians.get_texture_map()  # (3, H, W)
        save_image(edited_texture, os.path.join(out_dir, 'edited_texture.png'))

        # Copy texture source
        shutil.copy2(tex_path, os.path.join(out_dir, 'input_texture.png'))

        # Render train
        if not skip_train and len(train_cams) > 0:
            train_out = os.path.join(out_dir, 'train')
            log.info(f"  Rendering {len(train_cams)} train views...")
            render_cameras(
                gaussians, train_cams, render_func, background, train_out, log,
                use_gt_background=use_gt_background,
            )
            if render_layer0:
                render_texture_layer_cameras(
                    gaussians, train_cams, cfg.render_cfg, background,
                    os.path.join(train_out, 'layer0_tex'), log,
                    use_gt_background=use_gt_background,
                )

        # Render test
        if len(test_cams) > 0:
            test_out = os.path.join(out_dir, 'test')
            log.info(f"  Rendering {len(test_cams)} test views...")
            render_cameras(
                gaussians, test_cams, render_func, background, test_out, log,
                use_gt_background=use_gt_background,
            )
            if render_layer0:
                render_texture_layer_cameras(
                    gaussians, test_cams, cfg.render_cfg, background,
                    os.path.join(test_out, 'layer0_tex'), log,
                    use_gt_background=use_gt_background,
                )

        n_train = len(train_cams) if not skip_train else 0
        log.info(f"  Done [{tex_name}]: train={n_train}, test={len(test_cams)} views")

        # Restore original texture before next iteration
        gaussians.set_texture_map(original_texture.clone())

    log.info(f"  All {len(texture_paths)} textures processed for {scene}")


# ==================== Main ====================


def main():
    parser = argparse.ArgumentParser(
        description="PuzzleGS V3 retexture test: replace texture and render")
    parser.add_argument('--textures', nargs='+', default=None,
                        help='Paths to texture images (default: chessboard, ice, marble, wood)')
    parser.add_argument('--output-root', type=str, default='./output',
                        help='Root output directory')
    parser.add_argument('--model-name', type=str, default=MODEL_NAME,
                        help=f'Model name / run name (default: {MODEL_NAME})')
    parser.add_argument('--config-name', type=str, default=CONFIG_NAME,
                        help=f'Config filename stem (default: {CONFIG_NAME})')
    parser.add_argument('--scenes', nargs='+', default=None,
                        help='Scenes to test (default: all 10 DTU scenes)')
    parser.add_argument('--skip-train', action='store_true',
                        help='Skip train view rendering')
    parser.add_argument('--render-layer0', action='store_true',
                        help='Additionally render only texture Layer 0 for UV-distortion inspection')
    parser.add_argument('--gt-background', action='store_true',
                        help='composite mask exterior from the ground-truth RGB image')
    parser.add_argument('--output-suffix', type=str, default='',
                        help='optional suffix appended to each retexture output directory')
    args = parser.parse_args()

    scenes = args.scenes or DEFAULT_SCENES
    output_root = os.path.abspath(args.output_root)
    model_name = args.model_name
    config_name = args.config_name
    texture_paths = args.textures or DEFAULT_TEXTURES

    # Validate textures
    texture_paths = [os.path.abspath(p) for p in texture_paths]
    for tp in texture_paths:
        assert os.path.isfile(tp), f"Texture not found: {tp}"
    tex_names = [os.path.splitext(os.path.basename(p))[0] for p in texture_paths]

    # Logger
    timestamp = datetime.now().strftime(r'%Y-%m-%d_%H-%M-%S')
    log_path = os.path.join(output_root, f'retexture_v3_{timestamp}.log')
    os.makedirs(output_root, exist_ok=True)
    log = get_logger(name='RetextureV3', log_file=log_path)

    log.info("=" * 70)
    log.info("PuzzleGS V3 Retexture Test")
    log.info(f"  Textures: {tex_names}")
    log.info(f"  Scenes: {scenes}")
    log.info(f"  Model: {model_name}")
    log.info(f"  Config: {config_name}")
    log.info(f"  Skip train: {args.skip_train}")
    log.info(f"  Render Layer 0: {args.render_layer0}")
    log.info(f"  GT background: {args.gt_background}")
    log.info("=" * 70)

    # ==================== Discover experiments ====================
    tasks = []
    for scene in scenes:
        exp_dir = find_latest_experiment(output_root, scene, model_name)
        if exp_dir is None:
            log.warning(f"[{scene}] No experiment found at {output_root}/{scene}/{model_name}/")
            continue
        ckpt_path, iteration = find_best_checkpoint(exp_dir)
        if ckpt_path is None:
            log.warning(f"[{scene}] No checkpoint found in {exp_dir}")
            continue
        config_path = find_config(scene, config_name, exp_dir)
        if config_path is None:
            log.warning(f"[{scene}] Config not found: configs/{scene}/{config_name}.yaml")
            continue
        log.info(f"[{scene}] exp={os.path.basename(exp_dir)}, iter={iteration}")
        tasks.append({
            'scene': scene,
            'exp_dir': exp_dir,
            'ckpt_path': ckpt_path,
            'iteration': iteration,
            'config_path': config_path,
        })

    if not tasks:
        log.error("No valid scenes found. Exiting.")
        return

    log.info(f"\nFound {len(tasks)}/{len(scenes)} scenes ready.")
    log.info("=" * 70)

    # ==================== Run retexture ====================
    for task in tasks:
        scene = task['scene']
        log.info(f"\n{'='*60}")
        log.info(f"[{scene}] Retexturing (iter={task['iteration']})")
        log.info(f"{'='*60}")

        try:
            with open(task['config_path'], 'r') as f:
                cfg = yaml.load(f, Loader=yaml.FullLoader)
            cfg = Dict(cfg)

            # work_dir = experiment dir (where input.ply, cameras.json live)
            cfg.work_dir = task['exp_dir']
            cfg.debug = False

            # Output: <exp_dir>/retexture/<tex_name>/
            retex_base = os.path.join(task['exp_dir'], 'retexture')

            retexture_one_scene(
                scene=scene,
                cfg=cfg,
                ckpt_path=task['ckpt_path'],
                texture_paths=texture_paths,
                out_base_dir=retex_base,
                log=log,
                skip_train=args.skip_train,
                render_layer0=args.render_layer0,
                use_gt_background=args.gt_background,
                output_suffix=args.output_suffix,
            )

        except Exception as e:
            log.error(f"[{scene}] Failed: {e}")
            import traceback
            traceback.print_exc()

    log.info("\n" + "=" * 70)
    log.info("All retexture tests complete!")
    log.info(f"  Textures tested: {tex_names}")
    log.info(f"  Scenes tested: {len(tasks)}/{len(scenes)}")
    log.info(f"  Log: {log_path}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
