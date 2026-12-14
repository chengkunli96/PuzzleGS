"""Export or edit the RGB atlas of a trained PuzzleGS model."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Trusted pipeline directory with a completed puzzle stage")
    source.add_argument("--checkpoint", type=Path, help="Trusted PuzzleGS V3 checkpoint")
    parser.add_argument("--config", type=Path, help="Defaults to config.yaml above checkpoints/")
    parser.add_argument("--data-root", type=Path, help="Override the configured scene directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--views", type=int, nargs="+", help="Zero-based test indices, default all")
    parser.add_argument("--memory-gib", type=float, help="CUDA allocator limit in GiB")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export-only", action="store_true", help="Save texture_map.png without loading cameras")
    mode.add_argument("--checkerboard", action="store_true", help="Use a 24-cell checkerboard")
    mode.add_argument("--replace", type=Path, help="Fit an opaque RGB or RGBA PNG to the atlas")
    mode.add_argument("--examples", action="store_true", help="Render all six bundled textures")
    mode.add_argument("--paint", type=Path, help="Apply changed pixels from a painted copy of texture_map.png")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.export_only and args.views:
        parser.error("--views requires a rendering mode")
    if args.run is not None:
        try:
            summary = json.loads((args.run / "summary.json").read_text())
            stage = summary["stages"]["puzzle"]
            filename = Path(stage["checkpoint"]).name
            if stage["returncode"] != 0 or filename != f"{stage['stats']['updates']}.pth":
                raise ValueError("Inconsistent checkpoint")
        except (OSError, KeyError, TypeError, ValueError):
            parser.error("Expected a pipeline run with a completed puzzle stage")
        args.checkpoint = args.run / "puzzle" / "checkpoints" / filename
    if args.config is None:
        args.config = args.checkpoint.parent.parent / "config.yaml"
    for path in (args.config, args.checkpoint, args.replace, args.paint):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    return args


def load_texture(path, atlas, *, paint=False):
    import numpy as np
    from PIL import Image
    import torch

    width, height = atlas.shape[2], atlas.shape[1]
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected an RGB or RGBA PNG at {path}")
        if image.mode == "RGBA" and image.getchannel("A").getextrema() != (255, 255):
            raise ValueError("Flatten translucent pixels onto an opaque background before export")
        if "transparency" in image.info:
            raise ValueError("Remove PNG transparency before export")
        rgb_image = image.convert("RGB")
        if image.size != (width, height):
            if paint:
                raise ValueError(f"Keep the painted atlas at {width} x {height}")
            rgb_image = rgb_image.resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.array(rgb_image)).permute(2, 0, 1).to(atlas.device)
    rgb = pixels.float() / 255
    if not paint:
        return rgb
    # Match evaluate.save_image's uint8 conversion and preserve unpainted texels.
    changed = (pixels != atlas.clamp(0, 1).mul(255).byte()).any(dim=0, keepdim=True)
    if not changed.any():
        raise ValueError("No painted pixels differ from this checkpoint's texture_map.png")
    print(f"Painted texels: {changed.sum().item()} / {width * height}")
    return torch.where(changed, rgb, atlas)


def edits(args, model, atlas):
    if args.export_only:
        return {}
    if args.examples:
        textures = Path(__file__).resolve().parent / "src/assets/textures"
        names = ("chessboard", "ice", "marble", "wood", "red_brick", "cloud")
        return {name: load_texture(textures / f"{name}.png", atlas) for name in names}
    if args.checkerboard:
        return {"edited": model.generate_chessboard_texture(num_cells=24).squeeze(0)}
    return {"edited": load_texture(args.replace or args.paint, atlas, paint=bool(args.paint))}


def main(argv=None):
    args = arguments(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from utils.device import limit_allocator
    limit_allocator(args.memory_gib)
    import torch
    import yaml
    from addict import Dict
    from dataset.views import test_views
    from evaluate import save_image
    from models.inference import load_model
    from render import puzzle_gs_v3_render_all

    cfg = Dict(yaml.safe_load(args.config.read_text()))
    if cfg.render_cfg.type != "puzzle_gs_v3_render_all":
        raise ValueError("Texture editing requires the full V3 renderer")
    data = cfg.dataset_cfg
    if args.data_root:
        data.data_root_dir = str(args.data_root.resolve(strict=True))
    model, _ = load_model(cfg.model_cfg, args.checkpoint, args.output)
    with torch.no_grad():
        atlas = model.get_texture_map()
        textures = edits(args, model, atlas)
        args.output.mkdir(parents=True, exist_ok=False)
        save_image(atlas, args.output / "texture_map.png")
        if args.export_only:
            return
        for label, texture in textures.items():
            save_image(texture, args.output / f"{label}_atlas.png")
        bg = data.get("render_background", data.background)
        render = partial(puzzle_gs_v3_render_all, cfg=cfg.render_cfg,
                         bg_color=torch.tensor(bg, device="cuda", dtype=torch.float32),
                         render_geometry=False, render_rgb_only=False,
                         render_rgb_shaded=False, render_shading_vis=False)
        variants = {"original": None, **textures}
        for index, view in test_views(data, args.output, args.views):
            for label, texture in variants.items():
                scale = model.replacement_sh_scale if texture is not None and not args.paint else 1.0
                rgb = render(view, model, edited_texture=texture, sh_scale=scale)["render"]
                if not torch.isfinite(rgb).all():
                    raise ValueError(f"Non-finite {label} image at view {index}")
                save_image(rgb, args.output / f"{label}-{index:03d}.png")


if __name__ == "__main__":
    main()
