"""Yield held-out cameras in the same order for inference and texture edits."""
from pathlib import Path


def test_views(data, output, requested):
    from . import create_dataset
    from .dataset_readers import readCamerasFromTransforms
    from utils.cameras import loadCam
    from utils.logger import get_logger

    root = Path(data.data_root_dir)
    blender = (root / "transforms_test.json").is_file()
    if blender:
        # Follow infer.py's file order and load only selected cameras onto the GPU.
        cameras = readCamerasFromTransforms(str(root), "transforms_test.json", data.background)
    else:
        data.update(shuffle=False, save_init_pcd=False, save_cameras=False)
        scene = create_dataset(data, get_logger("test_views"), str(output), False)
        cameras = scene.getTestCameras()
    indices = requested if requested is not None else range(len(cameras))
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(cameras):
        raise ValueError(f"Expected unique test indices for {len(cameras)} held-out views")
    for index in indices:
        view = cameras[index]
        yield index, loadCam(data, index, view, 1.0) if blender else view
