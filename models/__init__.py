from .gaussian3d import Gaussian3D
from .gaussian2d import Gaussian2D
from .my_uv_map_gaussian3d import MYUVMapGaussian3D
from .puzzle_gs_v3 import PuzzleGaussian3D_V3
from .base import BaseModel

type2model = dict(
    Gaussian3D=Gaussian3D,
    Gaussian2D=Gaussian2D,
    MYUVMapGaussian3D=MYUVMapGaussian3D,
    PuzzleGaussian3D_V3=PuzzleGaussian3D_V3,
)

def create_model(cfg, *args, **kargs):
    return type2model[cfg.type](cfg, *args, **kargs)
