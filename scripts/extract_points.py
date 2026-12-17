"""Extract Gaussian centers, using FPS only when above the requested limit."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New .npy output; also writes .ply')
    parser.add_argument('--max-points', type=int, default=16384)
    parser.add_argument('--memory-gib', type=float, help='Maximum PyTorch allocator size in GiB')
    args = parser.parse_args()
    if args.max_points <= 0:
        parser.error('--max-points must be positive')
    config = args.config.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    if output.suffix != '.npy' or output.exists() or output.with_suffix('.ply').exists():
        parser.error('--output must be a new .npy path with no existing matching .ply')
    import yaml
    from addict import Dict
    cfg = Dict(yaml.safe_load(config.read_text()))
    cfg.work_dir = str(output.parent)
    cfg.resume_from = str(checkpoint)
    cfg.save_path = str(output)
    cfg.num_points = args.max_points
    cfg.debug = True
    source = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(source))
    os.chdir(source)
    from utils.device import limit_allocator
    limit_allocator(args.memory_gib)
    from extract_pcd import extract
    from utils.logger import get_logger
    output.parent.mkdir(parents=True, exist_ok=True)
    extract(cfg, get_logger(name='PuzzleGS-extract', log_file=None))


if __name__ == '__main__':
    main()
