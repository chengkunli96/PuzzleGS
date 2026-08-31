"""FAM-style networks used only by the Stage-1 V2 model.

These modules preserve the interfaces expected by PuzzleGS while restoring
the residual Cut/Deform/Wrap structure of Flatten Anything.  The configurable
width makes it possible to use the paper's 512 channels or a lighter ablation.
"""

import math

import torch
from torch import nn


def _cfg(cfg, name, default):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        value = cfg.get(name, None)
    else:
        value = getattr(cfg, name, None)
    return default if value is None else value


def _mlp(channels, negative_slope=0.01, zero_last=False):
    layers = []
    for index, (input_dim, output_dim) in enumerate(zip(channels[:-1], channels[1:])):
        linear = nn.Linear(input_dim, output_dim)
        if zero_last and index == len(channels) - 2:
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        layers.append(linear)
        if index != len(channels) - 2:
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
    return nn.Sequential(*layers)


class ResidualCutNetV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(_cfg(cfg, "width", 512))
        feature_dim = int(_cfg(cfg, "feature_dim", 64))
        slope = float(_cfg(cfg, "negative_slope", 0.01))
        self.encoder = _mlp([3, width, width, feature_dim], slope)
        self.offset = _mlp([feature_dim + 3, width, width, 3], slope)

    def forward(self, xyz):
        return xyz + self.offset(torch.cat([xyz, self.encoder(xyz)], dim=-1))

    def get_offset(self, xyz):
        return self.offset(torch.cat([xyz, self.encoder(xyz)], dim=-1))

    def get_gate(self, xyz):
        return torch.ones(xyz.shape[0], 1, device=xyz.device, dtype=xyz.dtype)


class FAMUVNetV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(_cfg(cfg, "width", 512))
        slope = float(_cfg(cfg, "negative_slope", 0.01))
        self.bounded_uv = bool(_cfg(cfg, "bounded_uv", True))
        self.cutting_net = ResidualCutNetV2(cfg)
        self.unwrap = _mlp([3, width, width, 2], slope)

    def forward(self, xyz, embedding=None, return_cut_info=False):
        cut_xyz = self.cutting_net(xyz)
        raw_uv = self.unwrap(cut_xyz)
        # Preserve the bounded V2 behavior by default.  Official-style
        # free-boundary ablations disable this and normalize only for texture
        # lookup, repulsion, visualization, and seam extraction.
        uv = torch.tanh(raw_uv) if self.bounded_uv else raw_uv
        if return_cut_info:
            return uv, {
                "cut_gate": self.cutting_net.get_gate(xyz),
                "xyz_original": xyz,
                "xyz_cut": cut_xyz,
            }
        return uv

    def get_cutting_gate(self, xyz):
        return self.cutting_net.get_gate(xyz)


class FAMGridDeformingV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(_cfg(cfg, "width", 512))
        feature_dim = int(_cfg(cfg, "feature_dim", 64))
        slope = float(_cfg(cfg, "negative_slope", 0.01))
        self.clamp_output = bool(_cfg(cfg, "clamp_grid", True))
        zero_last = bool(_cfg(cfg, "zero_init_deform", True))
        self.encoder = _mlp([2, width, width, width, feature_dim], slope)
        self.offset = _mlp(
            [feature_dim + 2, width, width, width, 2],
            slope,
            zero_last=zero_last,
        )

    def forward(self, uv):
        offset = self.offset(torch.cat([uv, self.encoder(uv)], dim=-1))
        deformed_uv = uv + offset
        return torch.clamp(deformed_uv, -1.0, 1.0) if self.clamp_output else deformed_uv

    def get_offset(self, uv):
        return self.offset(torch.cat([uv, self.encoder(uv)], dim=-1))


class FAMInvUVNetV2(nn.Module):
    def __init__(self, cfg, sampling_cfg):
        super().__init__()
        width = int(_cfg(cfg, "width", 512))
        feature_dim = int(_cfg(cfg, "feature_dim", 64))
        slope = float(_cfg(cfg, "negative_slope", 0.01))
        self.encoder = _mlp([2, width, width, width, feature_dim], slope)
        self.wrap = _mlp([feature_dim + 2, width, width, width, 3], slope)
        self.n_sample_points = int(_cfg(sampling_cfg, "n_sample_points", 4096))
        self.patch_scale = float(_cfg(sampling_cfg, "patch_scale", 8))

    def forward(self, uv, embedding=None):
        return self.wrap(torch.cat([uv, self.encoder(uv)], dim=-1))

    def sample(self, n_sample_points=None, device="cuda"):
        count = self.n_sample_points if n_sample_points is None else int(n_sample_points)
        return torch.rand(count, 2, device=device) * 2.0 - 1.0

    def regular_sample(self, n_sample_points=None, device="cuda"):
        count = self.n_sample_points if n_sample_points is None else int(n_sample_points)
        side = int(math.ceil(math.sqrt(count)))
        axis = torch.linspace(-1.0, 1.0, side, device=device)
        grid_v, grid_u = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack([grid_u.flatten(), grid_v.flatten()], dim=-1)[:count]

    def patch_sample(self, n_sample_points=None, device="cuda", patch_size=0.3):
        count = self.n_sample_points if n_sample_points is None else int(n_sample_points)
        center = torch.rand(2, device=device) * 2.0 - 1.0
        offsets = (torch.rand(count, 2, device=device) * 2.0 - 1.0) * patch_size
        return torch.clamp(center + offsets, -1.0, 1.0)
