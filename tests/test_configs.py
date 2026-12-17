import itertools
from pathlib import Path
import tempfile
import unittest

import yaml

from train_pipeline import CONFIGS, stage_configs


class PresetTests(unittest.TestCase):
    def test_all_presets_have_training_sections(self):
        paths = list(CONFIGS.rglob("[!.]*.yaml"))
        self.assertTrue(any("ablations" in path.parts for path in paths))
        for path in paths:
            with self.subTest(path=path):
                cfg = yaml.safe_load(path.read_text())
                self.assertTrue(cfg["model_cfg"]["type"])
                self.assertEqual(cfg["dataset_cfg"]["type"], "scene")
                self.assertGreater(cfg["train_cfg"]["num_iterations"], 0)

    def test_stage_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blender, dtu = root / "blender", root / "dtu"
            (dtu / "sparse").mkdir(parents=True)
            ply = blender / "init_lod/pcd_8192.ply"
            ply.parent.mkdir(parents=True)
            ply.touch()
            for split in ("train", "test"):
                (blender / f"transforms_{split}.json").touch()

            for data, preset, charts, smoke in itertools.product(
                [blender, dtu], ["dtu_scan55", "dtu_scan114"], [1, 4], [False, True]
            ):
                with self.subTest(data=data.name, preset=preset, charts=charts, smoke=smoke):
                    cfg = stage_configs(data, charts, smoke, preset)
                    four = charts == 4
                    model = "PuzzleGaussian3D_MultiChart" if four else "PuzzleGaussian3D_V3"
                    self.assertEqual(cfg["puzzle"]["model_cfg"]["type"], model)
                    self.assertEqual("uv" in cfg, not four)
                    if not four:
                        self.assertEqual(cfg["uv"]["model_cfg"]["type"], "MYUVMapGaussian3D")
                    steps = (24 if four else 8) if smoke else 10000
                    self.assertEqual(cfg["puzzle"]["train_cfg"]["num_iterations"], steps)
                    for stage in cfg.values():
                        dataset = stage["dataset_cfg"]
                        if data == dtu:
                            self.assertNotIn("init_ply_path", dataset)
                            self.assertEqual(Path(dataset["data_root_dir"]).name, preset[4:])
                        elif four:
                            self.assertEqual(dataset["init_ply_path"], str(ply))
                        else:
                            self.assertEqual(dataset["background"], [1, 1, 1])
                        if smoke:
                            self.assertEqual(dataset["resolution"], 4)
