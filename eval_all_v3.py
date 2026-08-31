"""
Batch evaluation script for PuzzleGS v3 across multiple DTU scenes.

Automatically discovers the latest experiment and best checkpoint for each scene,
runs evaluation on test set, and outputs a summary table with all metrics.

Output:
    output/eval_v3_<timestamp>.log   — Summary with per-scene PSNR, SSIM, L1, LPIPS, FPS
    output/eval_v3_<timestamp>.json  — Machine-readable results

Directory convention:
    output/<scene>/our_gaussian3d_v3/<datetime>/checkpoints/<iter>.pth

Usage:
    python eval_all_v3.py
    python eval_all_v3.py --model-name our_gaussian3d_v3
    python eval_all_v3.py --scenes dtu_scan55 dtu_scan65
    python eval_all_v3.py --decomposed --no-sh
"""

import os
import re
import sys
import json
import argparse
from datetime import datetime

import torch
import yaml
from addict import Dict

from render_v3 import render_all
from utils.logger import get_logger


# ==================== Default scenes ====================

DEFAULT_SCENES = [
    'dtu_scan24',
    'dtu_scan37',
    'dtu_scan40',
    'dtu_scan63',
    'dtu_scan105'

    # 'dtu_scan55',
    # 'dtu_scan65',
    # 'dtu_scan69',
    # 'dtu_scan83',
    # 'dtu_scan97',
    # 'dtu_scan106',
    # 'dtu_scan110',
    # 'dtu_scan114',
    # 'dtu_scan118',
    # 'dtu_scan122',
]


# ==================== Auto-discovery ====================


def find_latest_experiment(output_root, scene, model_name):
    """
    Find the latest experiment directory for a scene.

    Searches output_root/<scene>/<model_name>/ for the most recent datetime folder.

    Returns:
        exp_dir: absolute path to the latest experiment directory, or None
    """
    base_dir = os.path.join(output_root, scene, model_name)
    if not os.path.isdir(base_dir):
        return None

    # List subdirectories that look like datetime stamps: YYYY-MM-DD_HH-MM-SS
    date_pattern = re.compile(r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$')
    candidates = []
    for name in os.listdir(base_dir):
        full = os.path.join(base_dir, name)
        if os.path.isdir(full) and date_pattern.match(name):
            candidates.append((name, full))

    if not candidates:
        return None

    # Sort by datetime string (lexicographic == chronological for this format)
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def find_best_checkpoint(exp_dir):
    """
    Find the checkpoint with the highest iteration number in exp_dir/checkpoints/.

    Returns:
        (ckpt_path, iteration): or (None, None)
    """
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


def find_config(scene, model_name):
    """Find config file for a scene."""
    config_path = os.path.join('configs', scene, f'{model_name}.yaml')
    if os.path.isfile(config_path):
        return config_path
    return None


# ==================== Main ====================


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation for PuzzleGS v3")
    parser.add_argument('--output-root', type=str, default='./output',
                        help='Root output directory (default: ./output)')
    parser.add_argument('--model-name', type=str, default='our_gaussian3d_v3',
                        help='Model name / run name (default: our_gaussian3d_v3)')
    parser.add_argument('--scenes', nargs='+', default=None,
                        help='Scenes to evaluate (default: all 10 DTU scenes)')
    parser.add_argument('--skip-train', action='store_true', default=True,
                        help='Skip training set rendering (default: True)')
    parser.add_argument('--no-skip-train', action='store_true',
                        help='Also render training set')
    parser.add_argument('--decomposed', action='store_true',
                        help='Enable decomposed rendering')
    parser.add_argument('--layer-render', action='store_true',
                        help='Enable layer-separated rendering')
    parser.add_argument('--no-sh', action='store_true',
                        help='Enable no-SH rendering')
    args = parser.parse_args()

    if args.no_skip_train:
        args.skip_train = False

    scenes = args.scenes or DEFAULT_SCENES
    model_name = args.model_name
    output_root = os.path.abspath(args.output_root)

    # Create summary log
    timestamp = datetime.now().strftime(r'%Y-%m-%d_%H-%M-%S')
    log_name = f'eval_v3_{timestamp}'
    log_path = os.path.join(output_root, f'{log_name}.log')
    json_path = os.path.join(output_root, f'{log_name}.json')

    os.makedirs(output_root, exist_ok=True)
    log = get_logger(name='EvalAll_V3', log_file=log_path)

    log.info(f"PuzzleGS V3 Batch Evaluation")
    log.info(f"Model: {model_name}")
    log.info(f"Scenes: {scenes}")
    log.info(f"Output root: {output_root}")
    log.info(f"Timestamp: {timestamp}")
    log.info("=" * 80)

    # ==================== Discover checkpoints ====================
    eval_tasks = []
    for scene in scenes:
        exp_dir = find_latest_experiment(output_root, scene, model_name)
        if exp_dir is None:
            log.warning(f"[{scene}] No experiment found at {output_root}/{scene}/{model_name}/")
            continue

        ckpt_path, iteration = find_best_checkpoint(exp_dir)
        if ckpt_path is None:
            log.warning(f"[{scene}] No checkpoint found in {exp_dir}/checkpoints/")
            continue

        config_path = find_config(scene, model_name)
        if config_path is None:
            log.warning(f"[{scene}] Config not found: configs/{scene}/{model_name}.yaml")
            continue

        log.info(f"[{scene}] exp={os.path.basename(exp_dir)}, iter={iteration}, ckpt={ckpt_path}")
        eval_tasks.append({
            'scene': scene,
            'exp_dir': exp_dir,
            'ckpt_path': ckpt_path,
            'iteration': iteration,
            'config_path': config_path,
        })

    if not eval_tasks:
        log.error("No valid scenes found for evaluation. Exiting.")
        return

    log.info(f"\nFound {len(eval_tasks)}/{len(scenes)} scenes ready for evaluation.")
    log.info("=" * 80)

    # ==================== Run evaluation ====================
    all_results = {}

    for task in eval_tasks:
        scene = task['scene']
        log.info(f"\n{'='*60}")
        log.info(f"Evaluating: {scene} (iter {task['iteration']})")
        log.info(f"{'='*60}")

        try:
            # Load config
            with open(task['config_path'], 'r') as f:
                cfg = yaml.load(f, Loader=yaml.FullLoader)
            cfg = Dict(cfg)

            # work_dir must be the experiment dir (where input.ply, cameras.json etc. live)
            render_out = os.path.join(task['exp_dir'], 'renders', str(task['iteration']))
            cfg.work_dir = task['exp_dir']
            cfg.debug = False

            # Run render
            metrics = render_all(
                cfg=cfg,
                checkpoint_path=task['ckpt_path'],
                out_dir=render_out,
                skip_train=args.skip_train,
                skip_test=False,
                decomposed=args.decomposed,
                layer_render=args.layer_render,
                no_sh_render=args.no_sh,
                log=log,
            )

            all_results[scene] = {
                'exp_dir': task['exp_dir'],
                'checkpoint': task['ckpt_path'],
                'iteration': task['iteration'],
                'metrics': metrics,
            }

        except Exception as e:
            log.error(f"[{scene}] Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            all_results[scene] = {'error': str(e)}

    # ==================== Print summary table ====================
    log.info("\n" + "=" * 100)
    log.info("BATCH EVALUATION SUMMARY")
    log.info("=" * 100)

    # Header
    header = f"{'Scene':<16} {'PSNR':>8} {'SSIM':>8} {'L1':>8} {'LPIPS':>8} {'FPS':>6} {'Iter':>6}"
    log.info(header)
    log.info("-" * 100)

    # Accumulators for average
    valid_count = 0
    sum_psnr = 0.0
    sum_ssim = 0.0
    sum_l1 = 0.0
    sum_lpips = 0.0
    sum_fps = 0.0

    for scene in scenes:
        if scene not in all_results:
            log.info(f"{scene:<16} {'SKIPPED':>8}")
            continue

        result = all_results[scene]
        if 'error' in result:
            log.info(f"{scene:<16} {'ERROR':>8}  {result['error']}")
            continue

        m = result['metrics']
        # Use test metrics if available, otherwise train
        split_metrics = m.get('test', m.get('train', None))
        if split_metrics is None:
            log.info(f"{scene:<16} {'NO DATA':>8}")
            continue

        p = split_metrics['psnr']
        s = split_metrics['ssim']
        l = split_metrics['l1']
        lp = split_metrics.get('lpips', 0.0)
        fps_bench = m.get('fps_benchmark', {})
        fps = fps_bench.get('fps', 0.0) if fps_bench else 0.0
        it = result['iteration']

        log.info(f"{scene:<16} {p:>8.2f} {s:>8.4f} {l:>8.4f} {lp:>8.4f} {fps:>6.1f} {it:>6d}")

        valid_count += 1
        sum_psnr += p
        sum_ssim += s
        sum_l1 += l
        sum_lpips += lp
        sum_fps += fps

    log.info("-" * 100)

    if valid_count > 0:
        log.info(f"{'AVERAGE':<16} {sum_psnr/valid_count:>8.2f} {sum_ssim/valid_count:>8.4f} "
                 f"{sum_l1/valid_count:>8.4f} {sum_lpips/valid_count:>8.4f} "
                 f"{sum_fps/valid_count:>6.1f}   ({valid_count} scenes)")

    log.info("=" * 100)

    # ==================== Save JSON ====================
    # Convert for JSON serialization
    json_data = {
        'model_name': model_name,
        'timestamp': timestamp,
        'scenes': scenes,
        'results': {},
        'summary': {},
    }

    for scene, result in all_results.items():
        if 'error' in result:
            json_data['results'][scene] = {'error': result['error']}
        else:
            json_data['results'][scene] = {
                'iteration': result['iteration'],
                'exp_dir': result['exp_dir'],
                'metrics': result['metrics'],
            }

    if valid_count > 0:
        json_data['summary'] = {
            'num_scenes': valid_count,
            'avg_psnr': sum_psnr / valid_count,
            'avg_ssim': sum_ssim / valid_count,
            'avg_l1': sum_l1 / valid_count,
            'avg_lpips': sum_lpips / valid_count,
            'avg_fps': sum_fps / valid_count,
        }

    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    log.info(f"\nResults saved to:")
    log.info(f"  Log:  {log_path}")
    log.info(f"  JSON: {json_path}")
    log.info("Done!")


if __name__ == "__main__":
    main()
