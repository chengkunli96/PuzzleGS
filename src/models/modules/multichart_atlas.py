# Four-chart UV mapping
# Adapted from PointGT (uv/nuvo.py, uv/losses.py and train_uv.py).
# https://github.com/zvict/pointgt/tree/cb1c807b26cc06d0307867d0f09d81bac4821f87
#
# MIT License
#
# Copyright (c) 2026 Yanshu Zhang, George Shramko, Pratul P. Srinivasan, Ke Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Four-chart UV mapping shared by UV training and PuzzleGS V3.

The module hierarchy and Fourier ordering are part of the checkpoint format.
"""
import math

import torch
from torch import nn


class _FourierInput(nn.Module):
    def __init__(self, size, degree):
        super().__init__()
        self.degree = degree
        self.layer = nn.Linear(size, 256)
        nn.init.xavier_normal_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)
        self.zero_init_layer = nn.Linear(size * (1 + 2 * degree), 256)
        nn.init.zeros_(self.zero_init_layer.weight)
        nn.init.zeros_(self.zero_init_layer.bias)

    def forward(self, x):
        scaled = x / math.pi
        features = [scaled]
        for i in range(self.degree):
            angle = (2.0 ** i) * scaled
            features.extend((angle.sin(), angle.cos()))
        # Each input coordinate is immediately followed by its Fourier terms.
        encoded = torch.stack(features, dim=-1).flatten(-2).float()
        return (self.layer(x) + self.zero_init_layer(encoded)).float()


class _OutputBias(nn.Module):
    def __init__(self, size, mean, std):
        super().__init__()
        self.bias = nn.Parameter(torch.normal(mean, std, size=(size,)))

    def forward(self, x):
        return x + self.bias


class _ChartNetwork(nn.Module):
    def __init__(self, inputs, outputs, degree, mean, std):
        super().__init__()
        first = _FourierInput(inputs, degree)
        bias = _OutputBias(outputs, mean, std)
        layers = []
        for _ in range(6):
            layers.extend((nn.Linear(256, 256), nn.ReLU(inplace=True)))
        layers.append(nn.Linear(256, outputs, bias=False))
        for layer in layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        self.model = nn.Sequential(first, nn.Sequential(*layers), bias)

    def forward(self, x):
        return self.model(x)


class MultiChartAtlas(nn.Module):
    """Map xyz to packed V3 UVs with a half-texel guard inside each tile."""

    def __init__(self, resolution):
        super().__init__()
        if resolution % 2 or resolution < 4:
            raise ValueError("Four charts require even atlas resolution >= 4")
        self.resolution = resolution
        self.chart_assignment_mlp = _ChartNetwork(3, 4, 1, 0.0, 0.0)
        self.texture_coordinate_mlp = _ChartNetwork(3, 8, 4, 0.5, 0.1)
        # The inverse network is serialized alongside the mapping network.
        self.surface_coordinate_mlp = _ChartNetwork(2, 12, 4, 0.0, 1.0)

    def probabilities(self, xyz):
        return self.chart_assignment_mlp(xyz).softmax(-1)

    def coordinates(self, xyz):
        """Unclamped UV for all charts, shape (N, 4, 2)."""
        return self.texture_coordinate_mlp(xyz).reshape(-1, 4, 2)

    def surface(self, uv):
        return self.surface_coordinate_mlp(uv).reshape(-1, 4, 3)

    def query(self, xyz, chart=None):
        if chart is None:
            chart = self.probabilities(xyz).argmax(-1)
        rows = torch.arange(len(xyz), device=xyz.device)
        return chart, self.coordinates(xyz)[rows, chart]

    def pack(self, uv, chart):
        size = self.resolution // 2
        tile = torch.stack((chart % 2, chart // 2), -1).to(uv)
        return ((tile * size + 0.5 + uv * (size - 1)) / self.resolution) * 2 - 1

    def inverse(self, packed):
        """Map packed V3 [-1, 1] coordinates to XYZ in the original scene frame."""
        size = self.resolution // 2
        pixel = (packed + 1) * 0.5 * self.resolution
        tile = (pixel / size).floor().long().clamp(0, 1)
        chart = tile[:, 0] + 2 * tile[:, 1]
        uv = (pixel - tile * size - 0.5) / (size - 1)
        return self.surface(uv)[torch.arange(len(packed), device=packed.device), chart]

    def forward(self, xyz, embedding=None):
        chart, uv = self.query(xyz)
        return self.pack(uv.clamp(0, 1), chart)

    def jacobian(self, xyz, eps=1e-4):
        # Hold the center chart fixed when perturbing all three coordinates.
        chart = self.probabilities(xyz).argmax(-1)
        batches = [xyz]
        for axis in range(3):
            shifted = xyz.clone()
            shifted[:, axis] += eps
            batches.append(shifted)
        indices, raw = self.query(torch.cat(batches), chart.repeat(4))
        uv = self.pack(raw.clamp(0, 1), indices).reshape(4, len(xyz), 2)
        return torch.stack([(uv[i + 1] - uv[0]) / eps for i in range(3)], -1)
