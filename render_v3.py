"""
Render script for PuzzleGS v3 (dual-layer texture + non-texture surfels).

This script:
- loads the dataset and scene using project's create_dataset
- instantiates the PuzzleGaussian3D_V3 model and loads a checkpoint
- uses puzzle_gs_v3_render_all for full + decomposed rendering
- uses puzzle_gs_v3_render_layer for per-layer rendering (stage 1)
- iterates over train and test cameras and writes rendered images to disk
- computes metrics: PSNR, SSIM, L1

Output structure:
    <checkpoint_dir>/renders/<iteration>/
    ├── train/
    │   ├── renders/       # Full render (shading × tex(uv) + SH)
    │   ├── gt/            # Ground truth
    │   ├── depth/         # Depth map (color-mapped)
    │   ├── alpha/         # Alpha
    │   ├── normal/        # Surface normal
    │   ├── rgb_only/      # Pure albedo (shading=1, SH=0)
    │   ├── rgb_shaded/    # Texture × shading (no SH)
    │   ├── shading/       # Strict grayscale Layer-0 shading
    │   ├── residual/      # Complete Layer 1 + Layer-0 SH
    │   ├── layer0_tex/    # Layer 0 texture surfels only (stage 1)
    │   ├── layer1_nt/     # Layer 1 non-texture surfels only (stage 1)
    │   ├── no_sh/         # Render with active_sh_degree=0
    ├── test/
    │   └── ...
    ├── texture_map.png    # Global texture map
    ├── metrics.json       # PSNR, SSIM, L1 metrics
    └── render.log         # Log

Usage:
    python render_v3.py configs/dtu_scan24/our_gaussian3d_v3.yaml \
        --checkpoint output/dtu_scan24/our_v3/checkpoints/10000.pth

    python render_v3.py configs/dtu_scan24/our_gaussian3d_v3.yaml \
        --checkpoint output/dtu_scan24/our_v3/checkpoints/10000.pth \
        --skip-train --decomposed --layer-render --no-sh
"""

import os
import time
import json
import argparse
import copy
from tqdm import tqdm
from functools import partial
from datetime import datetime

import torch
import cv2
import yaml
from addict import Dict
from PIL import Image
import numpy as np

# Project imports
from models import create_model, BaseModel
from dataset import create_dataset
from render import puzzle_gs_v3_render_all, puzzle_gs_v3_render_layer
from utils.logger import get_logger
from utils.metrics import psnr, ssim, lpips
from losses import l1_loss


# ==================== Image Utilities ====================


def normalize_depth_map(depth, mask=None):
    """将深度图归一化并转换为 JET 彩色图"""
    depth = depth.squeeze(0)
    if mask is not None:
        mask = mask.bool().squeeze(0)
    device = depth.device
    min_d = torch.min(depth[mask]) if mask is not None else torch.min(depth)
    max_d = torch.max(depth[mask]) if mask is not None else torch.max(depth)
    depth = (depth - min_d) / (max_d - min_d + 1e-8)
    depth = torch.clamp(depth, 0.0, 1.0)
    d_color = cv2.applyColorMap(
        cv2.convertScaleAbs(depth.detach().cpu().numpy() * 255, alpha=1),
        cv2.COLORMAP_JET
    )
    d_color = cv2.cvtColor(d_color, cv2.COLOR_BGR2RGB)
    d_color = torch.tensor(d_color, device=device)
    if mask is not None:
        d_color[~mask] = 0
    return (d_color.float() / 255).permute(2, 0, 1)


def visualize_normal(normal, alpha_mask=None):
    """
    将法向量可视化为彩色图

    法向量 (X, Y, Z) 映射到 RGB:
    - R = (-X + 1) / 2
    - G = (-Y + 1) / 2
    - B = (Z + 1) / 2
    """
    nx = normal[0:1]
    ny = normal[1:2]
    nz = normal[2:3]

    r = (-nx + 1.0) * 0.5
    g = (-ny + 1.0) * 0.5
    b = (nz + 1.0) * 0.5

    norm_vis = torch.cat([r, g, b], dim=0)
    norm_vis = torch.clamp(norm_vis, 0.0, 1.0)

    if alpha_mask is not None:
        if alpha_mask.dim() == 3 and alpha_mask.shape[0] == 1:
            mask = alpha_mask.expand_as(norm_vis)
        else:
            mask = alpha_mask
        norm_vis = norm_vis * mask

    return norm_vis


def apply_alpha_mask(image, alpha_mask, background=None):
    """Apply alpha mask and composite to the requested background."""
    if alpha_mask is None:
        return image
    if alpha_mask.dim() == 2:
        alpha_mask = alpha_mask.unsqueeze(0)
    elif alpha_mask.dim() == 3 and alpha_mask.shape[0] != 1:
        alpha_mask = alpha_mask.permute(2, 0, 1)
    alpha_mask = alpha_mask.expand_as(image)
    image = image * alpha_mask
    if background is None:
        return image
    bg = background.to(device=image.device, dtype=image.dtype).view(3, 1, 1)
    return image + bg * (1.0 - alpha_mask)


def save_image(tensor, path):
    """保存图像张量到文件: [3, H, W] 值域 [0, 1]"""
    if tensor.dim() == 3 and tensor.shape[0] == 3:
        arr = tensor.permute(1, 2, 0).detach().cpu().numpy()
    else:
        arr = tensor.detach().cpu().numpy()
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


# ==================== Render Functions ====================


def render_and_save_for_cameras(
    gaussians, cams, render_func, out_folder,
    decomposed=False, layer_render=False, no_sh_render=False,
    render_layer_func=None, render_cfg=None, bg_color=None,
    legacy_residual=False, use_gt_background=False,
):
    """
    渲染所有相机并保存结果

    Args:
        gaussians: PuzzleGaussian3D_V3 模型
        cams: 相机列表
        render_func: 渲染函数 (partial of puzzle_gs_v3_render_all)
        out_folder: 输出文件夹
        decomposed: 保存分解渲染（含纯 Layer-0 灰度 shading，以及 Layer-1 + Layer-0 SH residual）
        layer_render: 逐层渲染 (Layer 0 texture, Layer 1 non-texture)
        no_sh_render: 渲染 active_sh_degree=0 的结果
        render_layer_func: puzzle_gs_v3_render_layer (for layer_render)
        render_cfg: cfg.render_cfg (for layer_render)
        bg_color: background color tensor (for layer_render)

    Returns:
        metrics: dict with PSNR, SSIM, L1 etc.
    """
    # 创建子文件夹
    renders_dir = os.path.join(out_folder, 'renders')
    gt_dir = os.path.join(out_folder, 'gt')
    depth_dir = os.path.join(out_folder, 'depth')
    alpha_dir = os.path.join(out_folder, 'alpha')
    normal_dir = os.path.join(out_folder, 'normal')
    dirs_to_create = [renders_dir, gt_dir, depth_dir, alpha_dir, normal_dir]

    if decomposed:
        rgb_only_dir = os.path.join(out_folder, 'rgb_only')
        rgb_shaded_dir = os.path.join(out_folder, 'rgb_shaded')
        shading_dir = os.path.join(out_folder, 'shading')
        residual_dir = os.path.join(out_folder, 'residual')
        dirs_to_create.extend([rgb_only_dir, rgb_shaded_dir, shading_dir, residual_dir])

    if layer_render:
        layer0_dir = os.path.join(out_folder, 'layer0_tex')
        layer1_dir = os.path.join(out_folder, 'layer1_nt')
        dirs_to_create.extend([layer0_dir, layer1_dir])

    if no_sh_render:
        no_sh_dir = os.path.join(out_folder, 'no_sh')
        dirs_to_create.append(no_sh_dir)

    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)

    timings = []
    l1_total = 0.0
    psnr_total = 0.0
    ssim_total = 0.0
    lpips_total = 0.0

    # No-SH metrics
    l1_no_sh_total = 0.0
    psnr_no_sh_total = 0.0
    ssim_no_sh_total = 0.0
    lpips_no_sh_total = 0.0

    # Decomposed metrics
    shading_contribution = 0.0
    residual_contribution = 0.0

    for idx, viewpoint in enumerate(tqdm(cams, desc=f'Rendering to {out_folder}')):

        try:
            with torch.no_grad():
                torch.cuda.synchronize()
                t0 = time.time()
                render_pkg = render_func(
                    viewpoint_camera=viewpoint,
                    gaussians=gaussians,
                )
                torch.cuda.synchronize()
                timings.append(time.time() - t0)

            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            raw_depth = render_pkg["depth"]
            alpha = torch.clamp(render_pkg["alpha"], 0.0, 1.0)
            norm = render_pkg["rend_normal"]

            # Decomposed outputs
            if decomposed:
                rgb_only = torch.clamp(render_pkg["rgb_only"], 0.0, 1.0)
                rgb_shaded = torch.clamp(render_pkg["rgb_shaded"], 0.0, 1.0)
                shading_vis = torch.clamp(render_pkg["shading_vis"], 0.0, 1.0)
                residual_vis = torch.clamp(render_pkg["residual_vis"], 0.0, 1.0)

        except Exception as e:
            print(f"Render failed for camera {idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Ground truth
        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
        gt_image_with_background = torch.clamp(
            getattr(viewpoint, 'gt_image_with_background', viewpoint.original_image).to("cuda"),
            0.0, 1.0,
        )
        gt_alpha = viewpoint.alpha_mask.to("cuda") if viewpoint.alpha_mask is not None else None

        # Apply alpha mask
        if gt_alpha is not None:
            if use_gt_background:
                mask = gt_alpha.expand_as(image)
                image_masked = image * mask + gt_image_with_background * (1.0 - mask)
                gt_image_masked = gt_image_with_background
            else:
                image_masked = apply_alpha_mask(image, gt_alpha, bg_color)
                gt_image_masked = apply_alpha_mask(gt_image, gt_alpha, bg_color)
        else:
            image_masked = image
            gt_image_masked = gt_image

        # Compute metrics (full render)
        l1_val = l1_loss(image_masked, gt_image_masked).mean().item()
        psnr_val = psnr(image_masked, gt_image_masked).mean().item()
        ssim_val = ssim(image_masked, gt_image_masked)
        lpips_val = lpips(image_masked, gt_image_masked)

        l1_total += l1_val
        psnr_total += psnr_val
        ssim_total += ssim_val
        lpips_total += lpips_val

        # Decomposed metrics
        if decomposed:
            shading_diff = (rgb_only - rgb_shaded).abs().mean().item()
            shading_contribution += shading_diff
            if legacy_residual:
                residual_mag = (residual_vis - 0.5).abs().mean().item() * 2
            else:
                # Semantic residual is a directly rendered positive RGB component.
                if gt_alpha is not None:
                    residual_mask = gt_alpha.expand_as(residual_vis)
                    residual_mag = (
                        (residual_vis * residual_mask).sum()
                        / residual_mask.sum().clamp_min(1e-8)
                    ).item()
                else:
                    residual_mag = residual_vis.mean().item()
            residual_contribution += residual_mag

        # File name
        img_name = viewpoint.image_name if hasattr(viewpoint, 'image_name') else f'{idx:05d}'

        # Save renders
        save_image(image_masked, os.path.join(renders_dir, f'{img_name}.png'))
        save_image(gt_image_masked, os.path.join(gt_dir, f'{img_name}.png'))

        # Save depth (color-mapped)
        depth_colored = normalize_depth_map(raw_depth)
        save_image(depth_colored, os.path.join(depth_dir, f'{img_name}.png'))

        # Save alpha
        alpha_3ch = alpha.repeat(3, 1, 1) if alpha.dim() == 3 and alpha.shape[0] == 1 else alpha
        save_image(alpha_3ch, os.path.join(alpha_dir, f'{img_name}.png'))

        # Save normal
        norm_vis = visualize_normal(norm)
        save_image(norm_vis, os.path.join(normal_dir, f'{img_name}.png'))

        # Save decomposed outputs
        if decomposed:
            save_image(rgb_only, os.path.join(rgb_only_dir, f'{img_name}.png'))
            save_image(rgb_shaded, os.path.join(rgb_shaded_dir, f'{img_name}.png'))
            save_image(shading_vis, os.path.join(shading_dir, f'{img_name}.png'))
            save_image(residual_vis, os.path.join(residual_dir, f'{img_name}.png'))
            if legacy_residual:
                residual_abs = torch.abs(residual_vis - 0.5) * 2.0
                residual_abs = torch.clamp(residual_abs, 0.0, 1.0)
                save_image(residual_abs, os.path.join(residual_dir, f'{img_name}_abs.png'))

        # Layer-separated rendering (stage 1 only)
        if layer_render and render_layer_func is not None:
            try:
                with torch.no_grad():
                    layer0_img = render_layer_func(
                        viewpoint_camera=viewpoint,
                        gaussians=gaussians,
                        cfg=render_cfg,
                        bg_color=bg_color,
                        layer='tex',
                    )
                    layer1_img = render_layer_func(
                        viewpoint_camera=viewpoint,
                        gaussians=gaussians,
                        cfg=render_cfg,
                        bg_color=bg_color,
                        layer='nt',
                    )
                if layer0_img is not None:
                    layer0_img = torch.clamp(layer0_img, 0.0, 1.0)
                    if gt_alpha is not None and use_gt_background:
                        mask = gt_alpha.expand_as(layer0_img)
                        layer0_img = layer0_img * mask + gt_image_with_background * (1.0 - mask)
                    save_image(layer0_img,
                               os.path.join(layer0_dir, f'{img_name}.png'))
                if layer1_img is not None:
                    layer1_img = torch.clamp(layer1_img, 0.0, 1.0)
                    if gt_alpha is not None and use_gt_background:
                        mask = gt_alpha.expand_as(layer1_img)
                        layer1_img = layer1_img * mask + gt_image_with_background * (1.0 - mask)
                    save_image(layer1_img,
                               os.path.join(layer1_dir, f'{img_name}.png'))
            except Exception as e:
                if idx == 0:
                    print(f"Layer render failed: {e}")

        # No-SH rendering
        if no_sh_render:
            try:
                saved_sh_degree = gaussians.active_sh_degree
                gaussians.active_sh_degree = 0
                with torch.no_grad():
                    no_sh_pkg = render_func(
                        viewpoint_camera=viewpoint,
                        gaussians=gaussians,
                    )
                gaussians.active_sh_degree = saved_sh_degree

                no_sh_image = torch.clamp(no_sh_pkg["render"], 0.0, 1.0)
                if gt_alpha is not None:
                    if use_gt_background:
                        mask = gt_alpha.expand_as(no_sh_image)
                        no_sh_image_masked = no_sh_image * mask + gt_image_with_background * (1.0 - mask)
                    else:
                        no_sh_image_masked = apply_alpha_mask(no_sh_image, gt_alpha, bg_color)
                else:
                    no_sh_image_masked = no_sh_image

                save_image(no_sh_image_masked, os.path.join(no_sh_dir, f'{img_name}.png'))

                # No-SH metrics
                l1_no_sh_total += l1_loss(no_sh_image_masked, gt_image_masked).mean().item()
                psnr_no_sh_total += psnr(no_sh_image_masked, gt_image_masked).mean().item()
                ssim_no_sh_total += ssim(no_sh_image_masked, gt_image_masked)
                lpips_no_sh_total += lpips(no_sh_image_masked, gt_image_masked)

            except Exception as e:
                if idx == 0:
                    print(f"No-SH render failed: {e}")

    num_cams = max(len(cams), 1)
    metrics = {
        'l1': l1_total / num_cams,
        'psnr': psnr_total / num_cams,
        'ssim': ssim_total / num_cams,
        'lpips': lpips_total / num_cams,
        'avg_render_time': float(np.mean(timings)) if timings else 0,
        'num_views': len(cams),
    }

    if decomposed:
        metrics['shading_contribution'] = shading_contribution / num_cams
        metrics['residual_contribution'] = residual_contribution / num_cams

    if no_sh_render:
        metrics['l1_no_sh'] = l1_no_sh_total / num_cams
        metrics['psnr_no_sh'] = psnr_no_sh_total / num_cams
        metrics['ssim_no_sh'] = ssim_no_sh_total / num_cams
        metrics['lpips_no_sh'] = lpips_no_sh_total / num_cams

    return metrics


# ==================== FPS Benchmark ====================


def benchmark_fps(gaussians, cams, render_func, total_runs=105, keep_runs=100, log=None):
    """
    纯渲染 FPS 基准测试。

    渲染 total_runs 次，去掉最慢的 (total_runs - keep_runs) 次，
    对剩下的 keep_runs 次取平均计算 FPS。

    Args:
        gaussians: 模型
        cams: 相机列表（循环使用）
        render_func: partial render function
        total_runs: 总渲染次数（默认 105）
        keep_runs: 保留的渲染次数（默认 100）
        log: logger

    Returns:
        dict: {'fps': float, 'avg_render_time': float, 'total_runs': int, 'keep_runs': int}
    """
    if log:
        log.info(f"FPS benchmark: rendering {total_runs} frames, keeping fastest {keep_runs}...")

    num_cams = len(cams)
    if num_cams == 0:
        return {'fps': 0.0, 'avg_render_time': 0.0, 'total_runs': 0, 'keep_runs': 0}

    render_times = []

    # Warmup: 1 render to ensure CUDA kernels are compiled/cached
    with torch.no_grad():
        _ = render_func(viewpoint_camera=cams[0], gaussians=gaussians)
    torch.cuda.synchronize()

    for i in range(total_runs):
        cam = cams[i % num_cams]
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            _ = render_func(viewpoint_camera=cam, gaussians=gaussians)
        torch.cuda.synchronize()
        render_times.append(time.time() - t0)

    # Sort and drop the slowest (total_runs - keep_runs)
    render_times.sort()
    kept = render_times[:keep_runs]
    avg_time = float(np.mean(kept))
    fps = 1.0 / avg_time if avg_time > 0 else 0.0

    dropped = total_runs - keep_runs
    if log:
        log.info(f"FPS benchmark result: {fps:.1f} FPS (avg {avg_time*1000:.2f} ms/frame, "
                 f"dropped {dropped} slowest, max kept={kept[-1]*1000:.2f} ms, "
                 f"max dropped={render_times[-1]*1000:.2f} ms)")

    return {
        'fps': fps,
        'avg_render_time': avg_time,
        'total_runs': total_runs,
        'keep_runs': keep_runs,
    }


# ==================== Main Render Pipeline ====================


def render_all(cfg, checkpoint_path, out_dir, skip_train=False, skip_test=False,
               decomposed=False, layer_render=False, no_sh_render=False,
               legacy_residual=False, use_gt_background=False, log=None):
    """
    主渲染函数

    Args:
        cfg: 配置
        checkpoint_path: checkpoint 路径
        out_dir: 输出目录
        skip_train: 跳过训练集渲染
        skip_test: 跳过测试集渲染
        decomposed: 分解渲染 (rgb_only, rgb_shaded, shading, residual)
        layer_render: 逐层渲染 (stage 1)
        no_sh_render: 不使用 SH 的渲染
        log: logger
    """
    if log is None:
        log = get_logger(name='PuzzleGS_V3_Render')

    # Create model and dataset
    gaussians: BaseModel = create_model(cfg.model_cfg, log, cfg.work_dir, cfg.get('debug', False))
    scene = create_dataset(cfg.dataset_cfg, log, cfg.work_dir, cfg.get('debug', False))

    # Initialize model
    gaussians.initialize(scene.scene_info.point_cloud, scene.cameras_extent)
    gaussians.setup_optim(cfg.optim_cfg)

    # Load checkpoint
    if checkpoint_path and os.path.isfile(checkpoint_path):
        log.info(f"Loading checkpoint: {checkpoint_path}")
        data = torch.load(checkpoint_path, map_location='cuda')
        if isinstance(data, tuple):
            state_dict, iteration = data
        else:
            state_dict = data
            iteration = 0
        gaussians.load_state_dict(state_dict, cfg.optim_cfg)
        log.info(f"Loaded checkpoint from iteration {iteration}")
    else:
        log.warning(f"Checkpoint not found: {checkpoint_path}, using initialized model")
        iteration = 0

    # Set to eval mode
    gaussians.eval()

    # Report model info
    num_points = gaussians.get_num_points if hasattr(gaussians, 'get_num_points') else '?'
    stage = gaussians._stage if hasattr(gaussians, '_stage') else '?'
    n_layer0 = gaussians._n_layer0 if hasattr(gaussians, '_n_layer0') else '?'
    log.info(f"Model: num_points={num_points}, stage={stage}, n_layer0={n_layer0}")
    if hasattr(gaussians, 'active_sh_degree'):
        log.info(f"SH degree: active={gaussians.active_sh_degree}, max={gaussians.max_sh_degree}")
    if hasattr(gaussians, 'use_color_residual'):
        log.info(f"Color residual (SH): {gaussians.use_color_residual}")

    # Prepare render function
    render_background_cfg = cfg.dataset_cfg.get('render_background', cfg.dataset_cfg.background)
    background = torch.tensor(render_background_cfg, dtype=torch.float32, device="cuda")
    log.info(f"Render background: {render_background_cfg}")
    render_func = partial(
        puzzle_gs_v3_render_all,
        cfg=cfg.render_cfg,
        bg_color=background,
        retain_grad=False,
        debug=False,
        render_rgb_only=decomposed,
        render_rgb_shaded=decomposed,
        render_shading_vis=decomposed,
        residual_mode='legacy' if legacy_residual else 'semantic',
    )

    # Layer render requires stage 1
    can_layer_render = layer_render and hasattr(gaussians, '_stage') and gaussians._stage == 1
    if layer_render and not can_layer_render:
        log.warning("Layer render requested but model is not in stage 1 (or no _stage attr). Skipping layer render.")

    os.makedirs(out_dir, exist_ok=True)
    all_metrics = {}

    # ==================== FPS Benchmark ====================
    # Use test cameras for benchmark (if available), otherwise train cameras
    bench_cams = scene.getTestCameras()
    if len(bench_cams) == 0:
        bench_cams = scene.getTrainCameras()

    # Build a simple render func for benchmarking (no decomposed, minimal overhead)
    bench_render_func = partial(
        puzzle_gs_v3_render_all,
        cfg=cfg.render_cfg,
        bg_color=background,
        retain_grad=False,
        debug=False,
        render_rgb_only=False,
        render_rgb_shaded=False,
        render_shading_vis=False,
    )
    fps_result = benchmark_fps(gaussians, bench_cams, bench_render_func, log=log)
    all_metrics['fps_benchmark'] = fps_result

    # Render train set
    if not skip_train:
        train_cams = scene.getTrainCameras()
        train_out = os.path.join(out_dir, 'train')
        log.info(f"Rendering {len(train_cams)} train cameras to {train_out}")
        if decomposed:
            log.info("  Decomposed rendering: ENABLED")
        if can_layer_render:
            log.info("  Layer-separated rendering: ENABLED (stage 1)")
        if no_sh_render:
            log.info("  No-SH rendering: ENABLED")

        train_metrics = render_and_save_for_cameras(
            gaussians, train_cams, render_func, train_out,
            decomposed=decomposed,
            layer_render=can_layer_render,
            no_sh_render=no_sh_render,
            render_layer_func=puzzle_gs_v3_render_layer if can_layer_render else None,
            render_cfg=cfg.render_cfg if can_layer_render else None,
            bg_color=background,
            legacy_residual=legacy_residual,
            use_gt_background=use_gt_background,
        )

        _log_metrics(log, "Train", train_metrics, decomposed, no_sh_render)
        all_metrics['train'] = train_metrics

    # Render test set
    if not skip_test:
        test_cams = scene.getTestCameras()
        if len(test_cams) > 0:
            test_out = os.path.join(out_dir, 'test')
            log.info(f"Rendering {len(test_cams)} test cameras to {test_out}")

            test_metrics = render_and_save_for_cameras(
                gaussians, test_cams, render_func, test_out,
                decomposed=decomposed,
                layer_render=can_layer_render,
                no_sh_render=no_sh_render,
                render_layer_func=puzzle_gs_v3_render_layer if can_layer_render else None,
                render_cfg=cfg.render_cfg if can_layer_render else None,
                bg_color=background,
                legacy_residual=legacy_residual,
                use_gt_background=use_gt_background,
            )

            _log_metrics(log, "Test", test_metrics, decomposed, no_sh_render)
            all_metrics['test'] = test_metrics
        else:
            log.info("No test cameras found, skipping test set")

    # Save texture map
    if hasattr(gaussians, 'get_texture_map'):
        try:
            texture_map = gaussians.get_texture_map()
            save_image(texture_map, os.path.join(out_dir, 'texture_map.png'))
            log.info(f"Saved texture map to {os.path.join(out_dir, 'texture_map.png')}")
        except Exception as e:
            log.warning(f"Failed to save texture map: {e}")

    # Save metrics
    metrics_path = os.path.join(out_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    log.info(f"Saved metrics to {metrics_path}")

    # Print summary table
    _print_summary(log, all_metrics)

    return all_metrics


def _log_metrics(log, split_name, metrics, decomposed, no_sh_render):
    """Log metrics for a split."""
    msg = (f"{split_name}: PSNR={metrics['psnr']:.2f}, "
           f"SSIM={metrics['ssim']:.4f}, L1={metrics['l1']:.4f}, "
           f"LPIPS={metrics['lpips']:.4f}")
    log.info(msg)

    if decomposed:
        log.info(f"  Shading contribution: {metrics['shading_contribution']:.4f}")
        log.info(f"  Residual contribution: {metrics['residual_contribution']:.4f}")

    if no_sh_render and 'psnr_no_sh' in metrics:
        log.info(f"  No-SH: PSNR={metrics['psnr_no_sh']:.2f}, "
                 f"SSIM={metrics['ssim_no_sh']:.4f}, L1={metrics['l1_no_sh']:.4f}, "
                 f"LPIPS={metrics['lpips_no_sh']:.4f}")
        psnr_drop = metrics['psnr'] - metrics['psnr_no_sh']
        log.info(f"  SH PSNR boost: +{psnr_drop:.2f} dB")


def _print_summary(log, all_metrics):
    """Print a final summary table."""
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("-" * 60)

    # FPS benchmark (global, not per-split)
    fps_bench = all_metrics.get('fps_benchmark', {})
    if fps_bench:
        log.info(f"FPS (benchmark): {fps_bench.get('fps', 0):.1f}  "
                 f"(avg {fps_bench.get('avg_render_time', 0)*1000:.2f} ms/frame, "
                 f"{fps_bench.get('keep_runs', 0)}/{fps_bench.get('total_runs', 0)} runs kept)")
        log.info("-" * 60)

    header = f"{'Split':<8} {'PSNR':>8} {'SSIM':>8} {'L1':>8} {'LPIPS':>8}"
    has_no_sh = any('psnr_no_sh' in m for m in all_metrics.values() if isinstance(m, dict) and 'psnr' in m)
    if has_no_sh:
        header += f" {'PSNR_noSH':>10} {'SSIM_noSH':>10}"
    log.info(header)
    log.info("-" * 60)

    for split_name, m in all_metrics.items():
        if not isinstance(m, dict) or 'psnr' not in m:
            continue
        line = f"{split_name:<8} {m['psnr']:>8.2f} {m['ssim']:>8.4f} {m['l1']:>8.4f} {m['lpips']:>8.4f}"
        if has_no_sh and 'psnr_no_sh' in m:
            line += f" {m['psnr_no_sh']:>10.2f} {m['ssim_no_sh']:>10.4f}"
        log.info(line)

    log.info("=" * 60)


# ==================== CLI ====================


def parse_args():
    parser = argparse.ArgumentParser(description="PuzzleGS v3 Rendering & Evaluation Script")
    parser.add_argument('config', help='path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='path to checkpoint file')
    parser.add_argument('--out-dir', type=str, default=None, help='output directory (default: auto)')
    parser.add_argument('--skip-train', action='store_true', help='skip training set rendering')
    parser.add_argument('--skip-test', action='store_true', help='skip test set rendering')
    parser.add_argument('--decomposed', action='store_true',
                        help='decomposed rendering: RGB-only, RGB-shaded, Layer-0 shading, Layer-1 + Layer-0 SH residual')
    parser.add_argument('--layer-render', action='store_true',
                        help='render each layer separately (stage 1 only: Layer0-tex, Layer1-nt)')
    parser.add_argument('--no-sh', action='store_true',
                        help='additionally render with active_sh_degree=0 to measure SH contribution')
    parser.add_argument('--white-background', action='store_true',
                        help='render and alpha-composite all outputs on a pure white background')
    parser.add_argument('--gt-background', action='store_true',
                        help='composite mask exterior from the ground-truth RGB image')
    parser.add_argument('--legacy-residual', action='store_true',
                        help='use signed Full-RGB_shaded residual and also save its absolute magnitude')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg = Dict(cfg)
    if args.white_background:
        cfg.dataset_cfg.background = [1.0, 1.0, 1.0]
        cfg.dataset_cfg.render_background = [1.0, 1.0, 1.0]

    # Extract iteration name from checkpoint path
    ckpt_filename = os.path.basename(args.checkpoint)
    iteration_name = os.path.splitext(ckpt_filename)[0]

    # Output directory
    ckpt_dir = os.path.dirname(args.checkpoint)
    exp_dir = os.path.dirname(ckpt_dir)  # experiment dir (where input.ply lives)
    if args.out_dir:
        out_dir = args.out_dir
    else:
        out_dir = os.path.join(exp_dir, 'renders', iteration_name)

    # work_dir must be experiment dir (where input.ply, cameras.json etc. live)
    cfg.work_dir = exp_dir
    cfg.debug = False

    # Create logger
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger(name='PuzzleGS_V3_Render',
                     log_file=os.path.join(out_dir, 'render.log'))
    log.info(f"Config: {args.config}")
    log.info(f"Checkpoint: {args.checkpoint}")
    log.info(f"Iteration: {iteration_name}")
    log.info(f"Output: {out_dir}")
    if args.decomposed:
        log.info("Decomposed rendering: ENABLED")
    if args.layer_render:
        log.info("Layer-separated rendering: REQUESTED")
    if args.no_sh:
        log.info("No-SH rendering: ENABLED")
    if args.white_background:
        log.info("Background: WHITE")
    if args.gt_background:
        log.info("Background: ground-truth RGB outside the object mask")
    if args.legacy_residual:
        log.info("Residual mode: LEGACY SIGNED + ABS")

    # Run render
    render_all(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        out_dir=out_dir,
        skip_train=args.skip_train,
        skip_test=args.skip_test,
        decomposed=args.decomposed,
        layer_render=args.layer_render,
        no_sh_render=args.no_sh,
        legacy_residual=args.legacy_residual,
        use_gt_background=args.gt_background,
        log=log,
    )

    log.info("Rendering complete!")
