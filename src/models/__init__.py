# Texture-GS framework
# MIT License
#
# Copyright (c) 2024 slothfulxtx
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

from .gaussian3d import Gaussian3D
from .my_uv_map_gaussian3d import MYUVMapGaussian3D
from .puzzle_gs_v3 import PuzzleGaussian3D_V3
from .puzzle_gs_multichart import PuzzleGaussian3D_MultiChart
from .base import BaseModel

type2model = dict(
    Gaussian3D=Gaussian3D,
    MYUVMapGaussian3D=MYUVMapGaussian3D,
    PuzzleGaussian3D_V3=PuzzleGaussian3D_V3,
    PuzzleGaussian3D_MultiChart=PuzzleGaussian3D_MultiChart,
)

def create_model(cfg, *args, **kargs):
    return type2model[cfg.type](cfg, *args, **kargs)
