"""Frozen Flatten Anything networks for loading V2 UV checkpoints in PuzzleGS V3."""

import torch
from torch import nn

from .utils import safe_get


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
        width = int(safe_get(cfg, "width", 512))
        feature_dim = int(safe_get(cfg, "feature_dim", 64))
        slope = float(safe_get(cfg, "negative_slope", 0.01))
        self.encoder = _mlp([3, width, width, feature_dim], slope)
        self.offset = _mlp([feature_dim + 3, width, width, 3], slope)

    def forward(self, xyz):
        return xyz + self.offset(torch.cat([xyz, self.encoder(xyz)], dim=-1))


class FAMUVNetV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(safe_get(cfg, "width", 512))
        slope = float(safe_get(cfg, "negative_slope", 0.01))
        self.bounded_uv = bool(safe_get(cfg, "bounded_uv", True))
        self.cutting_net = ResidualCutNetV2(cfg)
        self.unwrap = _mlp([3, width, width, 2], slope)

    def forward(self, xyz, embedding=None):
        cut_xyz = self.cutting_net(xyz)
        raw_uv = self.unwrap(cut_xyz)
        return torch.tanh(raw_uv) if self.bounded_uv else raw_uv


class FAMGridDeformingV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(safe_get(cfg, "width", 512))
        feature_dim = int(safe_get(cfg, "feature_dim", 64))
        slope = float(safe_get(cfg, "negative_slope", 0.01))
        self.clamp_output = bool(safe_get(cfg, "clamp_grid", True))
        zero_last = bool(safe_get(cfg, "zero_init_deform", True))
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


class FAMInvUVNetV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(safe_get(cfg, "width", 512))
        feature_dim = int(safe_get(cfg, "feature_dim", 64))
        slope = float(safe_get(cfg, "negative_slope", 0.01))
        self.encoder = _mlp([2, width, width, width, feature_dim], slope)
        self.wrap = _mlp([feature_dim + 2, width, width, width, 3], slope)

    def forward(self, uv, embedding=None):
        return self.wrap(torch.cat([uv, self.encoder(uv)], dim=-1))
