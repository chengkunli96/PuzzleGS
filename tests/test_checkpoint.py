from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest


# Import the schema checker without initializing the CUDA-dependent models package.
check_keys = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/models/inference.py"))["check_keys"]


def tensor(*shape):
    return SimpleNamespace(shape=shape)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            multichart=False, shared_atlas=False, patch_size=16, global_texture_size=1024,
            uv_net=None, inv_uv_net=None, geo_emb=None, grid_deforming=None,
        )
        self.state = dict(
            stage=1, n_layer0=5, parameterization="logit",
            params=[tensor(5, 3), None, None, None, None, tensor(1, 3, 1024, 1024)],
            texture_shading=tensor(5, 1, 16, 16), sh_params=[None, None], sh_degree=[0, 0],
            net_state=[None, None, None], grid_deforming=None, uv_normalization=[None, None],
            uv_anchor=None, uv_anchor_gradient=None, layer1_params=[tensor(3, 3)] + [None] * 4,
            layer1_shading=tensor(3, 3, 16, 16), layer1_sh=[None, None],
        )

    def test_single_chart_local_rgb(self):
        check_keys(self.state, self.model, 10000)
        self.state["layer1_shading"] = tensor(3, 1, 16, 16)
        with self.assertRaisesRegex(ValueError, "layer1_color"):
            check_keys(self.state, self.model, 10000)

    def test_four_chart_shared_atlas(self):
        self.model.multichart = self.model.shared_atlas = True
        self.state["layer1_shading"] = tensor(3, 1, 16, 16)
        self.state["atlas_layout"] = dict(charts=4, rows=2, columns=2, resolution=1024)
        check_keys(self.state, self.model, 10000)
        self.state["atlas_layout"]["resolution"] = 512
        with self.assertRaisesRegex(ValueError, "Unsupported atlas layout"):
            check_keys(self.state, self.model, 10000)
