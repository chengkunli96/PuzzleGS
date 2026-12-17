"""Train a four-chart UV mapping on canonical Gaussian centers without RGB fitting."""
import argparse
import hashlib
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True, help="Float32 (N, 3) .npy from scripts/extract_points.py")
    parser.add_argument("--output", type=Path, required=True, help="New mapping directory")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--memory-gib", type=float, help="PyTorch allocator limit in GiB")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from utils.device import limit_allocator
    limit_allocator(args.memory_gib)
    from models.multichart_mapping import train_mapping
    from trainer import set_random_seed

    data = np.load(args.points, allow_pickle=False)
    if (not isinstance(data, np.ndarray) or data.dtype != np.float32 or data.ndim != 2
            or data.shape[1] != 3 or not len(data) or not np.isfinite(data).all()):
        parser.error("--points must contain finite non-empty float32 XYZ coordinates")
    digest = hashlib.sha256(args.points.read_bytes()).hexdigest()
    set_random_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "checkpoints").mkdir()
    train_mapping(torch.from_numpy(data).cuda(), args.output, args.steps, args.seed, digest)


if __name__ == "__main__":
    main()
