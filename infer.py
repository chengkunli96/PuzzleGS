"""Render a trusted V3 checkpoint on the held-out camera split."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import sys


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Effective V3 YAML")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trusted V3 .pth file")
    parser.add_argument("--data-root", required=True, type=Path, help="Scene directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--memory-gib", type=float, help="CUDA allocator limit in GiB")
    parser.add_argument("--views", nargs="+", type=int, help="Test indices, default all")
    parser.add_argument("--layer0-views", nargs="+", type=int, default=[],
                        help="Additionally render these indices with unit shading, no SH or Layer 1")
    parser.add_argument("--preview", action="store_true", help="Export atlas and Layer 0 comparison PNGs")
    return parser.parse_args()


def _atlas_only(model, camera, render_cfg, background):
    """Exclude residual surfels and disable shading and view-dependent colors."""
    import torch
    from render.puzzle_gs_v3_render import _create_raster_settings, _get_texture_alpha, _rasterizer

    count = len(model._xyz)
    xyz = model.get_xyz[:count]
    uv, jacobian = model.texture_coordinates(base_only=True)
    settings = _create_raster_settings(camera, model, render_cfg, background, 1.0, False)
    rasterizer = _rasterizer(model, settings)
    image, _, _ = rasterizer(
        means3D=xyz, means2D=torch.zeros_like(xyz),
        texture_alpha=_get_texture_alpha(model, camera, render_cfg, None)[:count],
        uvs=uv, gradient_uvs=jacobian,
        texture=model.get_texture,
        shading_texture=xyz.new_ones((count, 3, model.patch_size, model.patch_size)),
        shs=None, colors_precomp=xyz.new_zeros((count, 3)), scales=model.get_scaling[:count],
        rotations=model.get_rotation[:count], cov3D_precomp=None,
    )
    return image


def _save(image, camera, directory, index):
    import numpy as np
    import torch

    if image.shape != camera.original_image.shape or not torch.isfinite(image).all():
        raise ValueError(f"Invalid rendering for {camera.image_name} ({directory.name})")
    image = image.float().clamp(0, 1)
    np.save(directory / f"{index:03d}.npy", image.cpu().numpy())
    return image


def _preview(image, path):
    from PIL import Image

    pixels = image.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0)
    Image.fromarray(pixels.cpu().numpy()).save(path)


def main():
    args = _arguments()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from utils.device import limit_allocator
    limit_allocator(args.memory_gib)
    import torch
    import yaml
    from addict import Dict
    from dataset.views import test_views
    from models.inference import load_model
    from render import puzzle_gs_v3_render_all
    from utils.metrics import psnr, ssim

    cfg = Dict(yaml.safe_load(args.config.read_text()))
    if cfg.render_cfg.type != "puzzle_gs_v3_render_all":
        raise ValueError("This entrypoint requires the V3 full renderer")
    cfg.dataset_cfg.data_root_dir = str(args.data_root.resolve(strict=True))
    if args.views is not None and not set(args.layer0_views).issubset(args.views):
        raise ValueError("--layer0-views must be a subset of --views")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "full").mkdir()
    if args.layer0_views:
        (args.output / "layer0").mkdir()
    model, iteration = load_model(cfg.model_cfg, args.checkpoint, args.output)
    background = torch.tensor(cfg.dataset_cfg.get("render_background", cfg.dataset_cfg.background),
                              device="cuda", dtype=torch.float32)
    report = {"model": cfg.model_cfg.type, "step": iteration, "stage": model._stage,
              "missing_keys": [], "unexpected_keys": [], "background": background.tolist(),
              "split": "test", "format": "float32 CHW RGB in [0,1]",
              "layer0_views": args.layer0_views, "views": []}
    with torch.no_grad():
        if args.preview:
            _preview(model.get_texture_map(), args.output / "atlas.png")
        for index, camera in test_views(cfg.dataset_cfg, args.output, args.views):
            rendered = puzzle_gs_v3_render_all(
                camera, model, cfg.render_cfg, background, render_geometry=False,
                render_shading_vis=False, render_rgb_only=False, render_rgb_shaded=False,
            )
            image = _save(rendered["render"], camera, args.output / "full", index)
            target = camera.original_image.clamp(0, 1)
            mse = float((image - target).square().mean())
            if index in args.layer0_views:
                pure = _atlas_only(model, camera, cfg.render_cfg, background)
                pure = _save(pure, camera, args.output / "layer0", index)
                if args.preview:
                    panel = torch.cat((target, image, pure), dim=-1)
                    _preview(panel, args.output / f"preview-{index:03d}.png")
            report["views"].append({"index": index, "image": camera.image_name,
                                    "shape": list(image.shape), "mse": mse,
                                    "psnr": float(psnr(image, target).mean()),
                                    "ssim": float(ssim(image, target))})
    if not set(args.layer0_views).issubset(v["index"] for v in report["views"]):
        raise ValueError("--layer0-views contains indices outside the test split")
    for metric in ("psnr", "ssim"):
        report[metric] = fmean(view[metric] for view in report["views"])
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"Rendered {len(report['views'])} held-out views from step {iteration}")


if __name__ == "__main__":
    main()
