"""Export Gaussian centers for UV training."""

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from pytorch3d.ops import sample_farthest_points
import torch

from models import create_model


@torch.no_grad()
def extract(cfg, log):
    state, iteration = torch.load(cfg.resume_from, map_location="cuda", weights_only=True)
    gaussians = create_model(cfg.model_cfg, log, cfg.work_dir, cfg.debug)
    gaussians.load_state_dict(state, cfg.optim_cfg)
    xyz = gaussians.get_xyz.detach()
    count = len(xyz)
    if gaussians.get_scaling.shape != (count, 3) or not torch.isfinite(xyz).all():
        raise ValueError("Expected finite Vanilla 3DGS centers with three scale components")
    if count > cfg.num_points:
        sampled, indices = sample_farthest_points(xyz[None], K=cfg.num_points, random_start_point=False)
        if indices.unique().numel() != cfg.num_points or not torch.equal(xyz[indices[0]], sampled[0]):
            raise ValueError("FPS must preserve distinct source rows")
        xyz = sampled[0]
    xyz = xyz.cpu().numpy()
    if not count or xyz.shape != (min(count, cfg.num_points), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid Gaussian centers")
    np.save(cfg.save_path, xyz)
    vertices = np.empty(len(xyz), dtype=[(key, "f4") for key in "xyz"])
    for index, key in enumerate("xyz"):
        vertices[key] = xyz[:, index]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(Path(cfg.save_path).with_suffix(".ply")))
    log.info("Exported %d of %d centers at step %d", len(xyz), count, iteration)
