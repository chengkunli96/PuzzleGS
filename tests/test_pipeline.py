import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import edit_texture
import train_pipeline


class PipelineTests(unittest.TestCase):
    def test_geometry_launches_stage_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene, output = Path(tmp) / "scene", Path(tmp) / "run"
            (scene / "sparse").mkdir(parents=True)
            argv = ["train_pipeline.py", "--stage", "geometry", "--run", str(output),
                    "--data-root", str(scene), "--smoke-test"]
            # Stop at the subprocess boundary before any GPU work.
            with patch.object(sys, "argv", argv), patch("subprocess.run", return_value=SimpleNamespace(returncode=1)):
                with self.assertRaisesRegex(RuntimeError, "geometry failed"):
                    train_pipeline.main()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "failed")
            command = summary["stages"]["geometry"]["command"]
            self.assertEqual(Path(command[2]), train_pipeline.ROOT / "scripts/train.py")
            self.assertTrue(Path(command[2]).is_file())
            self.assertTrue(Path(command[3]).is_file())

    def test_example_textures_exist(self):
        args = SimpleNamespace(export_only=False, examples=True)
        with patch.object(edit_texture, "load_texture", side_effect=lambda path, atlas: path):
            examples = edit_texture.edits(args, None, None)
        self.assertEqual(len(examples), 6)
        for name, path in examples.items():
            self.assertEqual(path, train_pipeline.ROOT / "assets/textures" / f"{name}.png")
            self.assertTrue(path.is_file())
