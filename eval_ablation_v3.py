"""
Ablation evaluation script for PuzzleGS v3 on DTU scan114.

Discovers ablation experiment directories and the full model,
runs evaluation on test set, and outputs a summary table matching the ablation table.

Ablation experiments:
  1. w/o Residual Surfels   → ablation_wo_residual_surfels
  2. w/o Shading Texture    → ablation_wo_shading_texture
  3. w/o Alpha Texture      → ablation_wo_alpha_texture
  4. w/o SH Residual        → ablation_wo_sh_residual
  5. w/o Shading Reg.       → ablation_wo_shading_reg
  6. Full Model             → our_gaussian3d_v3

Directory convention:
    output/dtu_scan114/<config_name>/<datetime>/checkpoints/<iter>.pth

Usage:
    python eval_ablation_v3.py
    python eval_ablation_v3.py --scene dtu_scan114
    python eval_ablation_v3.py --skip-existing    # skip if metrics.json already exists
"""

import os
import re
import json
import argparse
from datetime import datetime
from collections import OrderedDict

import torch
import yaml
from addict import Dict

from render_v3 import render_all
from utils.logger import get_logger


# ==================== Ablation definitions ====================

ABLATION_CONFIGS = OrderedDict([
    ('ablation_wo_residual_surfels', 'w/o Residual Surfels'),
    ('ablation_wo_shading_texture',  'w/o Shading Texture'),
    ('ablation_wo_alpha_texture',    'w/o Alpha Texture'),
    ('ablation_wo_sh_residual',      'w/o SH Residual'),
    ('ablation_wo_shading_reg',      'w/o Shading Reg.'),
    ('our_gaussian3d_v3',            'Full Model'),
])


# ==================== Auto-discovery ====================


def find_latest_experiment(output_root, scene, config_name):
    """Find the latest experiment directory for a given config."""
    base_dir = os.path.join(output_root, scene, config_name)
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


def find_config(scene, config_name):
    """Find config file for an ablation."""
    config_path = os.path.join('configs', scene, f'{config_name}.yaml')
    if os.path.isfile(config_path):
        return config_path
    return None


# ==================== Main ====================


def main():
    parser = argparse.ArgumentParser(description="Ablation evaluation for PuzzleGS v3")
    parser.add_argument('--output-root', type=str, default='./output',
                        help='Root output directory (default: ./output)')
    parser.add_argument('--scene', type=str, default='dtu_scan114',
                        help='Scene to evaluate (default: dtu_scan114)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip evaluation if metrics.json already exists')
    parser.add_argument('--decomposed', action='store_true',
                        help='Enable decomposed rendering')
    parser.add_argument('--no-sh', action='store_true',
                        help='Enable no-SH rendering')
    args = parser.parse_args()

    scene = args.scene
    output_root = os.path.abspath(args.output_root)

    # Create summary log
    timestamp = datetime.now().strftime(r'%Y-%m-%d_%H-%M-%S')
    log_name = f'eval_ablation_v3_{timestamp}'
    log_path = os.path.join(output_root, f'{log_name}.log')
    json_path = os.path.join(output_root, f'{log_name}.json')

    os.makedirs(output_root, exist_ok=True)
    log = get_logger(name='EvalAblation_V3', log_file=log_path)

    log.info(f"PuzzleGS V3 Ablation Evaluation")
    log.info(f"Scene: {scene}")
    log.info(f"Output root: {output_root}")
    log.info(f"Timestamp: {timestamp}")
    log.info("=" * 80)

    # ==================== Discover experiments ====================
    eval_tasks = []
    for config_name, display_name in ABLATION_CONFIGS.items():
        exp_dir = find_latest_experiment(output_root, scene, config_name)
        if exp_dir is None:
            log.warning(f"[{display_name}] No experiment found at {output_root}/{scene}/{config_name}/")
            continue

        ckpt_path, iteration = find_best_checkpoint(exp_dir)
        if ckpt_path is None:
            log.warning(f"[{display_name}] No checkpoint found in {exp_dir}/checkpoints/")
            continue

        config_path = find_config(scene, config_name)
        if config_path is None:
            log.warning(f"[{display_name}] Config not found: configs/{scene}/{config_name}.yaml")
            continue

        log.info(f"[{display_name}] exp={os.path.basename(exp_dir)}, iter={iteration}")
        eval_tasks.append({
            'config_name': config_name,
            'display_name': display_name,
            'exp_dir': exp_dir,
            'ckpt_path': ckpt_path,
            'iteration': iteration,
            'config_path': config_path,
        })

    if not eval_tasks:
        log.error("No valid ablation experiments found. Exiting.")
        return

    log.info(f"\nFound {len(eval_tasks)}/{len(ABLATION_CONFIGS)} ablation experiments.")
    log.info("=" * 80)

    # ==================== Run evaluation ====================
    all_results = OrderedDict()

    for task in eval_tasks:
        config_name = task['config_name']
        display_name = task['display_name']
        log.info(f"\n{'='*60}")
        log.info(f"Evaluating: {display_name} (config={config_name}, iter={task['iteration']})")
        log.info(f"{'='*60}")

        # Check if metrics already exist
        render_out = os.path.join(task['exp_dir'], 'renders', str(task['iteration']))
        existing_metrics_path = os.path.join(render_out, 'metrics.json')
        if args.skip_existing and os.path.isfile(existing_metrics_path):
            log.info(f"  -> Found existing metrics at {existing_metrics_path}, loading...")
            try:
                with open(existing_metrics_path, 'r') as f:
                    metrics = json.load(f)
                all_results[config_name] = {
                    'display_name': display_name,
                    'exp_dir': task['exp_dir'],
                    'checkpoint': task['ckpt_path'],
                    'iteration': task['iteration'],
                    'metrics': metrics,
                }
                log.info(f"  -> Loaded existing metrics (skipped re-evaluation)")
                continue
            except Exception as e:
                log.warning(f"  -> Failed to load existing metrics: {e}, re-evaluating...")

        try:
            # Load config
            with open(task['config_path'], 'r') as f:
                cfg = yaml.load(f, Loader=yaml.FullLoader)
            cfg = Dict(cfg)

            cfg.work_dir = task['exp_dir']
            cfg.debug = False

            # Run render
            metrics = render_all(
                cfg=cfg,
                checkpoint_path=task['ckpt_path'],
                out_dir=render_out,
                skip_train=True,
                skip_test=False,
                decomposed=args.decomposed,
                layer_render=False,
                no_sh_render=args.no_sh,
                log=log,
            )

            all_results[config_name] = {
                'display_name': display_name,
                'exp_dir': task['exp_dir'],
                'checkpoint': task['ckpt_path'],
                'iteration': task['iteration'],
                'metrics': metrics,
            }

        except Exception as e:
            log.error(f"[{display_name}] Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            all_results[config_name] = {
                'display_name': display_name,
                'error': str(e),
            }

    # ==================== Print ablation table ====================
    log.info("\n" + "=" * 100)
    log.info("ABLATION STUDY RESULTS")
    log.info(f"Scene: {scene}")
    log.info("=" * 100)

    header = f"{'Configuration':<28} {'PSNR↑':>8} {'SSIM↑':>8} {'L1↓':>8} {'LPIPS↓':>8} {'FPS':>6}"
    log.info(header)
    log.info("-" * 100)

    # For LaTeX table output
    latex_lines = []

    for config_name, display_name in ABLATION_CONFIGS.items():
        if config_name not in all_results:
            log.info(f"{display_name:<28} {'MISSING':>8}")
            continue

        result = all_results[config_name]
        if 'error' in result:
            log.info(f"{display_name:<28} {'ERROR':>8}  {result['error']}")
            continue

        m = result['metrics']
        test_m = m.get('test', m.get('train', None))
        if test_m is None:
            log.info(f"{display_name:<28} {'NO DATA':>8}")
            continue

        p = test_m['psnr']
        s = test_m['ssim']
        l1 = test_m.get('l1', 0.0)
        lp = test_m.get('lpips', 0.0)
        fps_bench = m.get('fps_benchmark', {})
        fps = fps_bench.get('fps', 0.0) if fps_bench else 0.0

        log.info(f"{display_name:<28} {p:>8.2f} {s:>8.4f} {l1:>8.4f} {lp:>8.4f} {fps:>6.1f}")

        # LaTeX format
        latex_lines.append(f"  {display_name} & {p:.2f} & {s:.4f} & {l1:.4f} & {lp:.4f} \\\\")

    log.info("=" * 100)

    # Print LaTeX table
    log.info("\nLaTeX table:")
    log.info("\\begin{tabular}{lcccc}")
    log.info("  \\toprule")
    log.info("  Configuration & PSNR$\\uparrow$ & SSIM$\\uparrow$ & L1$\\downarrow$ & LPIPS$\\downarrow$ \\\\")
    log.info("  \\midrule")
    for line in latex_lines:
        log.info(line)
    log.info("  \\bottomrule")
    log.info("\\end{tabular}")

    # ==================== Save JSON ====================
    json_data = {
        'scene': scene,
        'timestamp': timestamp,
        'ablation_configs': list(ABLATION_CONFIGS.keys()),
        'results': {},
        'summary': {},
    }

    for config_name, result in all_results.items():
        if 'error' in result:
            json_data['results'][config_name] = {
                'display_name': result['display_name'],
                'error': result['error'],
            }
        else:
            json_data['results'][config_name] = {
                'display_name': result['display_name'],
                'iteration': result['iteration'],
                'exp_dir': result['exp_dir'],
                'metrics': result['metrics'],
            }

    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    log.info(f"\nResults saved to:")
    log.info(f"  Log:  {log_path}")
    log.info(f"  JSON: {json_path}")
    log.info("Done!")


if __name__ == "__main__":
    main()
