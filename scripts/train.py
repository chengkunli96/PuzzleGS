"""Train a PuzzleGS pipeline stage using explicit input and output paths."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New, unique output directory')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--geometry-checkpoint', type=Path)
    parser.add_argument('--points', type=Path)
    parser.add_argument('--uv-checkpoint', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--memory-gib', type=float, help='Maximum PyTorch allocator size in GiB')
    args = parser.parse_args()
    import yaml
    from addict import Dict

    config = args.config.resolve(strict=True)
    output = args.output.resolve()
    data = args.data_root.resolve(strict=True)
    if not data.is_dir():
        parser.error('--data-root must be a directory')
    if output.exists():
        parser.error('--output already exists; use a new directory to preserve previous results')
    cfg = Dict(yaml.safe_load(config.read_text()))
    cfg.dataset_cfg.data_root_dir = str(data)
    cfg.seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    multichart = cfg.model_cfg.type == "PuzzleGaussian3D_MultiChart"
    if multichart and not args.resume and not (args.points and args.uv_checkpoint):
        parser.error("Four-chart initialization requires --points and --uv-checkpoint")
    for flag, key in [('geometry_checkpoint', 'init_from'), ('points', 'pcd_load_from'),
                      ('uv_checkpoint', 'init_uv_map_from')]:
        value = getattr(args, flag)
        if value is not None:
            cfg.model_cfg[key] = str(value.resolve(strict=True))
    for key in ['init_from', 'init_from_2dgs', 'pcd_load_from', 'init_uv_map_from']:
        value = cfg.model_cfg.get(key)
        if value and not (multichart and args.resume):
            if 'TIMESTAMP' in str(value):
                parser.error(f'Unresolved {key}; supply the corresponding checkpoint/points argument')
            cfg.model_cfg[key] = str(Path(value).resolve(strict=True))
    cfg.work_dir = str(output)
    cfg.resume_from = str(args.resume.resolve(strict=True)) if args.resume else None
    cfg.debug = False
    cfg.detect_anomaly = False
    source = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(source))
    # Model assets remain relative to the bundled source directory.
    os.chdir(source)
    from utils.device import limit_allocator
    limit_allocator(args.memory_gib)
    import trainer
    from torch.utils.tensorboard import SummaryWriter
    from utils.logger import get_logger

    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    (output/'run.json').write_text(json.dumps({'config':str(config), 'data_root':str(data),
        'seed':cfg.seed, 'source':str(source), 'resume':cfg.resume_from}, indent=2))
    trainer.set_random_seed(cfg.seed)
    logger = get_logger(name='PuzzleGS', log_file=str(output/'training.log'))
    writer = SummaryWriter(str(output))
    try:
        stats = trainer.train(cfg, logger, writer)
        (output / 'training.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    finally:
        writer.close()


if __name__ == '__main__':
    main()
