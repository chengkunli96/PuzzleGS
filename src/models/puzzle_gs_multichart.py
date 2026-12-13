"""PuzzleGS V3 with a frozen UV mapping over a packed 2×2 atlas."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .inference import check_keys
from .puzzle_gs_v3 import PuzzleGaussian3D_V3


class PuzzleGaussian3D_MultiChart(PuzzleGaussian3D_V3):
    multichart = True

    def __init__(self, cfg, *args, **kwargs):
        # Older run configurations prefix the backend with its provider name.
        backend = cfg.get("uv_backend")
        if not isinstance(backend, str) or backend.rsplit("_", 1)[-1] != "multichart":
            raise ValueError("MultiChart requires uv_backend=multichart")
        if cfg.get("normalize_uv_for_texture") or cfg.get("use_uv_anchor") or cfg.get("uv_support_mask"):
            raise ValueError("MultiChart uses packed UVs with inverse-surface support")
        super().__init__(cfg, *args, **kwargs)

    def _load_and_freeze_uv_networks(self):
        if self.cfg.get("init_mode") != "uv_grid":
            raise ValueError("MultiChart initialization requires init_mode=uv_grid")
        grid = self.cfg.get("init_grid_resolution", 100)
        if not isinstance(grid, int) or grid < 2 or grid % 2:
            raise ValueError("Use a positive even grid resolution for a 2×2 atlas")
        mapping = torch.load(self.cfg.init_uv_map_from, map_location="cpu", weights_only=True)
        self.mapping_step = mapping["step"]
        self.points_sha256 = mapping["points_sha256"]
        if not isinstance(self.mapping_step, int) or self.mapping_step < 1:
            raise ValueError("Expected a trained UV mapping")
        self.uv_net.load_state_dict(mapping["net_state"], strict=True)
        self.uv_net.eval().requires_grad_(False)
        self.geo_emb.requires_grad_(False)
        self.log.info("Froze four-chart UV mapping at step %d", self.mapping_step)

    @torch.no_grad()
    def _sample_uv_support(self, raw_uv, xyz):
        """Reject inverse-map samples away from the centers used to train the UV mapping."""
        from scipy.spatial import cKDTree

        data = Path(self.cfg.pcd_load_from).read_bytes()
        if sha256(data).hexdigest() != self.points_sha256:
            raise ValueError("Point cloud does not match the UV training input")
        points = np.load(BytesIO(data), allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Expected a non-empty finite Nx3 point array")
        threshold = float(self.cfg.get("init_surface_distance", 0.025))
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("init_surface_distance must be finite and positive")
        distance, _ = cKDTree(points).query(xyz.cpu().numpy(), workers=2)
        valid = torch.as_tensor(distance <= threshold, device=raw_uv.device)
        tile = (raw_uv[valid] >= 0).long()
        counts = torch.bincount(tile[:, 0] + 2 * tile[:, 1], minlength=4).tolist()
        audit = {
            "mapping_step": self.mapping_step,
            "points_sha256": self.points_sha256,
            "points": len(points),
            "grid_total": len(valid),
            "support_retained": sum(counts),
            "support_per_chart": counts,
            "distance_threshold": threshold,
            "distance_median": float(np.median(distance)),
            "distance_p95": float(np.quantile(distance, 0.95)),
        }
        (Path(self.work_dir) / "initialization-audit.json").write_text(json.dumps(audit, indent=2))
        self.log.info("Inverse support per chart at distance <= %g is %s", threshold, counts)
        return valid

    def _inverse_uv(self, uv):
        return self.uv_net.inverse(uv)

    @torch.no_grad()
    def _compute_uv_from_xyz(self, xyz):
        return torch.cat([self.uv_net(part) for part in xyz.detach().split(4096)])

    @torch.no_grad()
    def _compute_uv_jacobian(self, xyz, eps=1e-4):
        return torch.cat([self.uv_net.jacobian(part, eps) for part in xyz.detach().split(4096)])

    def state_dict(self):
        state = super().state_dict()
        state["atlas_layout"] = dict(charts=4, rows=2, columns=2, resolution=self.global_texture_size)
        return state

    def load_state_dict(self, state_dict, optim_cfg=None):
        if optim_cfg is not None:
            check_keys(state_dict, self, state_dict.get("training_iteration", 0))
        super().load_state_dict(state_dict, optim_cfg)
        self.uv_net.eval().requires_grad_(False)
