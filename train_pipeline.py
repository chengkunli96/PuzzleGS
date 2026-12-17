"""Train geometry, extract centers, learn UVs, fit PuzzleGS and verify test renders."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"


def prepare_scene(data, scene):
    """Write private camera lists pointing to the original read-only PNG files."""
    if scene is not None:
        scene.mkdir()
    selected = {}
    images, poses = set(), set()
    for split, count in (("train", 8), ("test", 3)):
        name = f"transforms_{split}.json"
        metadata = json.loads((data / name).read_text())
        frames = metadata["frames"]
        if scene is None:
            count = len(frames)
        if not count or len(frames) < count:
            raise ValueError(f"Need at least {count} {split} views")
        selected[split] = [i * len(frames) // count for i in range(count)]
        metadata["frames"] = [frames[i] for i in selected[split]]
        for frame in metadata["frames"]:
            path = data / frame["file_path"]
            if path.suffix != ".png":
                path = Path(f"{path}.png")
            path = path.resolve(strict=True)
            pose = tuple(tuple(row) for row in frame["transform_matrix"])
            if path in images or pose in poses:
                raise ValueError(f"Duplicate image or camera pose at {path}")
            images.add(path)
            poses.add(pose)
            frame["file_path"] = str(path.with_suffix(""))
        if scene is not None:
            (scene / name).write_text(json.dumps(metadata, indent=2))
    return selected


def stage_configs(data, charts, smoke, preset="dtu_scan55"):
    """Select a dataset loader independently of the UV parameterization."""
    import yaml

    blender = (data / "transforms_train.json").is_file()
    if blender:
        if not (data / "transforms_test.json").is_file():
            raise ValueError("Missing transforms_test.json")
    elif not any((data / name).exists() for name in ("transforms.json", "inputs/sfm_scene.json", "sparse")):
        raise ValueError("Expected a prepared Blender or DTU scene")

    def read(folder, name):
        return yaml.safe_load((CONFIGS / folder / f"{name}.yaml").read_text())

    four = charts == 4
    configs = {
        "geometry": read("blender", "geometry") if four and blender else read(preset, "geometry"),
        "puzzle": read("common", "four_chart") if four else read(preset, "single_chart"),
    }
    if not four:
        configs["uv"] = read(preset, "uv_mapping")
    elif not blender:
        configs["puzzle"]["dataset_cfg"] = configs["geometry"]["dataset_cfg"].copy()

    for name, cfg in configs.items():
        dataset, training, model = cfg["dataset_cfg"], cfg["train_cfg"], cfg["model_cfg"]
        dataset.update(eval=True, save_cameras=True)
        if blender and four:
            dataset["init_ply_path"] = str((data / dataset["init_ply_path"]).resolve(strict=True))
        if blender and not four:
            dataset.update(resolution=1, background=[1, 1, 1], save_init_pcd=False)
            if "background" in model:
                model["background"] = dataset["background"].copy()
        if not smoke:
            continue
        dataset.update(resolution=4, shuffle=False, save_init_pcd=False)
        steps = {"geometry": 32 if four else 10, "uv": 8, "puzzle": 24 if four else 8}[name]
        training.update(num_iterations=steps, ckpt_iters=[steps], visual_iters=[],
                        save_checkpoint_after_step=True, verify_gradients=True)
        if name == "uv":
            model["texture_resolution"] = 128
            model["normal_net_cfg"]["resolution"] = 128
            cfg["loss_cfg"].update(use_edge_mask=False, edge_mask_start_iter=3000,
                                   edge_neighbors=3, edge_threshold=0.02)
        elif name == "puzzle" and not four:
            model.update(init_grid_resolution=32, texture_freeze_iter=3, stage_transition_iter=5)
            model["tex_cfg"]["resolution"] = 128
            training["enable_adaptive_control"] = False
        elif name == "puzzle":
            model.update(texture_freeze_iter=10, stage_transition_iter=16)
            cfg["loss_cfg"].update(dist_start_iter=6, normal_start_iter=6)
            training.update(ckpt_iters=[8, 15, 16, 24], visual_iters=[8, 24],
                            densify_interval=4, densify_start=4, densify_end=8, relocate_end=8,
                            stage1_densify_start=20, stage1_densify_end=20, stage1_relocate_end=20)
    return configs


def check_split(directory):
    """Compare held-out poses against training poses before continuing."""
    train, test = [json.loads((directory / f"{split}_cameras.json").read_text())
                   for split in ("train", "test")]
    if not train or not test:
        raise ValueError("Both training and held-out views are required")
    def pose(v):
        return tuple(v["position"]), tuple(tuple(row) for row in v["rotation"])

    poses = {pose(v) for v in train}
    if any(pose(v) in poses for v in test):
        raise ValueError("Training and test poses overlap")
    return test


def verify_mapping(mapping, puzzle):
    """Compare every frozen mapping tensor against the input to V3 on CPU."""
    import torch

    original = torch.load(mapping, map_location="cpu", weights_only=True)
    state, step = torch.load(puzzle, map_location="cpu", weights_only=False)
    frozen = state["net_state"][0]
    weights = original["net_state"]
    if frozen.keys() != weights.keys() or not all(torch.equal(frozen[k], v) for k, v in weights.items()):
        raise RuntimeError("The mapping changed during V3 training")
    if state["stage"] != 1 or state["texture_trainable"] or state["atlas_layout"]["charts"] != 4:
        raise RuntimeError("Expected a frozen four-chart texture and a residual layer")
    if not torch.isfinite(state["params"][-1]).all() or not torch.count_nonzero(state["params"][-1]):
        raise ValueError("V3 did not learn a finite RGB atlas")
    return dict(step=step, unchanged_mapping_tensors=len(weights), layer0=len(state["params"][0]),
                layer1=len(state["layer1_params"][0]), layout=state["atlas_layout"])


STAGES = ("geometry", "extract", "uv", "puzzle", "inference")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("all", *STAGES, "edit"), default="all",
                        help="Run all training stages and inference, or one stage. For editing use --stage edit --help")
    parser.add_argument("--run", "--output", dest="output", type=Path, required=True,
                        help="New run directory for all/geometry, existing run for subsequent stages")
    parser.add_argument("--charts", type=int, choices=[1, 4], help="UV chart count (default 1)")
    parser.add_argument("--layer1-color", choices=("local_rgb", "shared_atlas"),
                        help="Color source for the second layer (default local_rgb)")
    parser.add_argument("--data-root", type=Path, help="Prepared DTU or Blender scene for all/geometry")
    parser.add_argument("--smoke-test", action="store_true", default=None, help="Use a short schedule")
    parser.add_argument("--preset", choices=["dtu_scan55", "dtu_scan114"], help="Base preset (default dtu_scan55)")
    parser.add_argument("--memory-gib", type=float, help="Per-process CUDA allocator cap in GiB (default 8)")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.stage in ("all", "geometry"):
        if args.output.exists():
            parser.error("Choose a new run directory")
        args.charts = args.charts or 1
        args.smoke_test = bool(args.smoke_test)
        args.preset = args.preset or "dtu_scan55"
    else:
        summary = args.output / "summary.json"
        if not summary.is_file():
            parser.error("Run --stage geometry first")
        saved = json.loads(summary.read_text())
        if not {"data_root", "charts", "full", "preset", "memory_gib", "layer1_color"} <= saved.keys():
            parser.error("Expected a run created by the stage-by-stage pipeline")
        if args.data_root and str(args.data_root.resolve()) != saved["data_root"]:
            parser.error("--data-root differs from the original run")
        args.data_root = Path(saved["data_root"])
        for name, value in (("charts", saved["charts"]), ("preset", saved["preset"]),
                            ("layer1_color", saved["layer1_color"]), ("smoke_test", not saved["full"])):
            if getattr(args, name) not in (None, value):
                parser.error(f"--{name.replace('_', '-')} differs from the original run")
            setattr(args, name, value)
        if args.memory_gib is None:
            args.memory_gib = saved["memory_gib"]
    if args.data_root is None or not args.data_root.is_dir():
        parser.error("--data-root must be a scene directory")
    if args.output.is_relative_to(args.data_root.resolve()):
        parser.error("Choose a run directory outside the input dataset")
    if args.memory_gib is None:
        args.memory_gib = 8
    if not 0 < args.memory_gib < float("inf"):
        parser.error("--memory-gib must be positive and finite")
    return args


def main():
    # Let the texture CLI own its arguments and help, including the standalone entry point.
    dispatch = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    dispatch.add_argument("--stage")
    mode, remaining = dispatch.parse_known_args()
    if mode.stage == "edit":
        from edit_texture import main as edit
        return edit(remaining)

    args = arguments()
    if args.stage in ("all", "geometry"):
        args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another stage is running in this directory")
        execute(args)


def execute(args):
    import yaml

    four, smoke = args.charts == 4, args.smoke_test
    data, out = args.data_root.resolve(), args.output
    blender = (data / "transforms_train.json").is_file()
    scene = out / "scene" if blender and smoke else data
    summary = out / "summary.json"
    stages = STAGES if args.stage == "all" else (args.stage,)
    if stages[0] == "geometry":
        report = {"data_root": str(data), "charts": args.charts, "full": not smoke,
                  "preset": args.preset, "memory_gib": args.memory_gib, "stages": {}}
    else:
        report = json.loads(summary.read_text())
        expected = STAGES[:STAGES.index(args.stage)]
        if (report["status"] != "ready" or report.get("next_stage") != args.stage
                or set(report["stages"]) != set(expected)):
            raise SystemExit(f"Cannot run {args.stage}. Next stage: {report.get('next_stage', 'none')}")
    configs = stage_configs(data, args.charts, smoke, args.preset)
    model = configs["puzzle"]["model_cfg"]
    if args.layer1_color:
        model["layer1_color"] = args.layer1_color
    report["layer1_color"] = model["layer1_color"]
    report.pop("next_stage", None)
    report["status"] = "running"
    points = out / "geometry" / "pcd.npy"

    def persist():
        temp = summary.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False))
        temp.replace(summary)

    def run(name, script, *flags):
        command = [sys.executable, "-B", str(ROOT / script), *map(str, flags),
                   "--memory-gib", str(args.memory_gib)]
        log = out / f"{name}.log"
        record = {"command": command, "log": str(log)}
        report["stages"][name] = record
        persist()
        print(f"Running {name}, log at {log}", flush=True)
        start = monotonic()
        with log.open("w") as stream:
            proc = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        record.update(seconds=monotonic() - start, returncode=proc.returncode)
        persist()
        if proc.returncode:
            raise RuntimeError(f"{name} failed with exit code {proc.returncode}. See {log}")
        return record

    def train(name, *inputs):
        config = out / f"{name}.yaml"
        cfg = configs[name]
        steps = cfg["train_cfg"]["num_iterations"]
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        directory = out / name
        record = run(name, "scripts/train.py", config, "--data-root", scene, "--output", directory, *inputs)
        stats = json.loads((directory / "training.json").read_text())
        checkpoint = directory / "checkpoints" / f"{steps}.pth"
        expected = ("0", "1") if name == "puzzle" else ("0",)
        if stats["updates"] != steps or not checkpoint.is_file():
            raise RuntimeError(f"{name} did not produce the expected step {steps} checkpoint")
        if smoke and not all(stats["nonzero_gradient_steps"].get(stage, 0) for stage in expected):
            raise RuntimeError(f"Missing nonzero gradients for {name}")
        record.update(stats=stats, checkpoint=str(checkpoint))
        return checkpoint

    def geometry_stage():
        if blender:
            report["source_indices"] = prepare_scene(data, scene if smoke else None)
        train("geometry")
        check_split(out / "geometry")

    def checkpoint(stage):
        return Path(report["stages"][stage]["checkpoint"]).resolve(strict=True)

    def extract_stage():
        import numpy as np

        geometry = checkpoint("geometry")
        limits = {1: 2048, 4: 6144} if smoke else {1: 16384, 4: 200000}
        cap = limits[args.charts]
        record = run("extract", "scripts/extract_points.py", out / "geometry" / "config.yaml",
                     "--checkpoint", geometry, "--output", points, "--max-points", cap)
        xyz = np.load(points)
        if not 0 < len(xyz) <= cap or xyz.shape[1:] != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Invalid extracted Gaussian centers")
        record.update(points=len(xyz), cap=cap)

    def uv_stage():
        if not four:
            train("uv", "--geometry-checkpoint", checkpoint("geometry"), "--points", points)
            return

        steps = 600 if smoke else 40000
        record = run("uv", "scripts/train_mapping.py", "--points", points, "--output", out / "uv",
                     "--steps", steps, "--seed", 37)
        uv = out / "uv" / "checkpoints" / f"{steps}.pth"
        stats = json.loads((out / "uv" / "training.json").read_text())
        if stats["iterations"] != steps or not stats["nonzero_gradient_steps"] or not uv.is_file():
            raise RuntimeError("Incomplete UV mapping optimization")
        record.update(stats=stats, checkpoint=str(uv))

    def puzzle_stage():
        uv = checkpoint("uv")
        if four:
            puzzle = train("puzzle", "--uv-checkpoint", uv, "--points", points)
            report["support"] = json.loads((out / "puzzle" / "initialization-audit.json").read_text())
            report["verification"] = verify_mapping(uv, puzzle)
        else:
            train("puzzle", "--uv-checkpoint", uv)
        check_cameras()

    def check_cameras():
        held_out = check_split(out / "geometry")
        if check_split(out / "puzzle") != held_out:
            raise RuntimeError("The geometry and appearance test cameras differ")
        return held_out

    def inference_stage():
        puzzle = checkpoint("puzzle")
        held_out = check_cameras()
        count = len(held_out)
        if blender and count != len(report["source_indices"]["test"]):
            raise RuntimeError("Unexpected number of Blender test cameras")
        indices = sorted({i * count // 3 for i in range(3)}) if four else [0]
        record = run("inference", "infer.py", "--config", out / "puzzle" / "config.yaml",
                     "--checkpoint", puzzle, "--data-root", scene, "--output", out / "inference",
                     "--layer0-views", *indices, "--preview")
        result = json.loads((out / "inference" / "summary.json").read_text())
        if (result["step"] != int(puzzle.stem) or result["stage"] != 1
                or result["layer0_views"] != indices
                or [v["image"] for v in result["views"]] != [v["img_name"] for v in held_out]):
            raise ValueError("Expected stage 1 and every held-out view from the final checkpoint")
        record["result"] = result

    actions = dict(geometry=geometry_stage, extract=extract_stage, uv=uv_stage,
                   puzzle=puzzle_stage, inference=inference_stage)
    try:
        for stage in stages:
            actions[stage]()
        if stages[-1] == STAGES[-1]:
            report["status"] = "passed"
        else:
            report.update(status="ready", next_stage=STAGES[STAGES.index(stages[-1]) + 1])
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        persist()
    print(f"Completed {args.stage}. See {summary}")


if __name__ == "__main__":
    main()
