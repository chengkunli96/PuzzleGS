"""Shared model training and validation loop."""

from functools import partial
import math
import os
from pathlib import Path
import random

from addict import Dict
import cv2
import numpy as np
import torch
from tqdm import tqdm

from dataset import create_dataset
from losses import l1_loss
from models import BaseModel, create_model
from render import create_render_func
from utils.metrics import psnr, ssim


def set_random_seed(seed):
    """Seed the generators used for camera and point sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def visualize(tb_writer, log, iteration, end_iteration, gaussians: BaseModel, scene, render, show_gt=False):

    def normalize_depth_map(depth, mask=None):
        # 1, H, W
        depth = depth.squeeze(0)
        if mask is not None:
            mask = mask.bool().squeeze(0)
            if not mask.any():
                mask = None
        device = depth.device
        min_d = torch.min(depth[mask]) if mask is not None else torch.min(depth)
        max_d = torch.max(depth[mask]) if mask is not None else torch.max(depth)
        depth = (depth-min_d)/(max_d-min_d+1e-8)
        depth = torch.clamp(depth, 0.0, 1.0)
        d_color = cv2.applyColorMap(cv2.convertScaleAbs(depth.detach().cpu().numpy()*255, alpha=1), cv2.COLORMAP_JET)
        d_color = cv2.cvtColor(d_color, cv2.COLOR_BGR2RGB)
        d_color = torch.tensor(d_color, device=device)
        if mask is not None:
            d_color[~mask] = 0
        return (d_color.float() / 255).permute(2, 0, 1)

    torch.cuda.empty_cache()
    validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},
                            {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            l1_test = 0.0
            psnr_test = 0.0
            ssim_test = 0.0

            for idx, viewpoint in enumerate(config['cameras']):
                gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                gt_normal = viewpoint.normal.to('cuda') if viewpoint.normal is not None else None
                gt_alpha = torch.clamp(viewpoint.alpha_mask.to("cuda"), 0.0, 1.0) if viewpoint.alpha_mask is not None else None

                visual_pkg : Dict = gaussians.visual_step(iteration, end_iteration, viewpoint, render)
                image = torch.clamp(visual_pkg.pop("image"), 0.0, 1.0)
                raw_depth = visual_pkg.pop("depth")
                depth = normalize_depth_map(raw_depth, gt_alpha)
                alpha = torch.clamp(visual_pkg.pop("alpha"), 0.0, 1.0)
                norm = visual_pkg.pop('norm')

                l1_test += l1_loss(image, gt_image).mean().item()
                ssim_test += ssim(image, gt_image)
                psnr_test += psnr(image, gt_image).mean().item()
                if tb_writer and (idx < 5):
                    norm = torch.clamp(0.5 * (norm + 1.), 0.0, 1.0)
                    gt_normal = torch.clamp(0.5 * (gt_normal + 1.), 0.0, 1.0) if viewpoint.normal is not None else None
                    tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                    tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                    tb_writer.add_images(config['name'] + "_view_{}/alpha".format(viewpoint.image_name), alpha[None], global_step=iteration)
                    tb_writer.add_images(config['name'] + "_view_{}/norm".format(viewpoint.image_name), norm[None], global_step=iteration)

                    for key, value in visual_pkg.items():
                        tb_writer.add_images(config['name'] + "_view_{}/{}".format(viewpoint.image_name, key), value[None], global_step=iteration)

                    if show_gt:
                        tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                        if gt_normal is not None:
                            tb_writer.add_images(config['name'] + "_view_{}/gt_norm".format(viewpoint.image_name), gt_normal[None], global_step=iteration)
                        if gt_alpha is not None:
                            tb_writer.add_images(config['name'] + "_view_{}/gt_alpha".format(viewpoint.image_name), gt_alpha[None], global_step=iteration)

            psnr_test /= len(config['cameras'])
            l1_test /= len(config['cameras'])
            ssim_test /= len(config['cameras'])
            log.info("\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {}".format(iteration, config['name'], l1_test, psnr_test, ssim_test))

            if tb_writer:
                tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)

    if tb_writer:
        tb_writer.add_histogram("scene/opacity_histogram", gaussians.get_opacity, iteration)
        tb_writer.add_scalar('total_points', gaussians.get_xyz.shape[0], iteration)

        # Models may expose atlas-level diagnostics that are independent of a
        # particular camera.  Log them once per visual iteration instead of
        # duplicating them under every validation view.
        if hasattr(gaussians, 'get_tensorboard_images'):
            diagnostic_images = gaussians.get_tensorboard_images(iteration)
            for tag, diagnostic_image in diagnostic_images.items():
                if diagnostic_image.dim() != 3:
                    raise ValueError(
                        f"TensorBoard image {tag!r} must have CHW shape, "
                        f"got {tuple(diagnostic_image.shape)}"
                    )
                tb_writer.add_image(
                    tag,
                    diagnostic_image.detach().float().clamp(0.0, 1.0),
                    global_step=iteration,
                )

    torch.cuda.empty_cache()


def _save_checkpoint(model, iteration, work_dir, log, viewpoints):
    log.info("Saving checkpoint at iteration %d", iteration)
    directory = Path(work_dir) / "checkpoints"
    directory.mkdir(exist_ok=True)
    state = model.state_dict()
    if getattr(model, "multichart", False):
        state["training_iteration"] = iteration
        state["trainer_state"] = {
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "remaining_views": [camera.image_name for camera in viewpoints],
        }
    torch.save((state, iteration), directory / f"{iteration}.pth")


def _restore_sampling(previous, viewpoints):
    if not previous:
        return viewpoints
    by_name = {camera.image_name: camera for camera in viewpoints}
    if len(by_name) != len(viewpoints):
        raise ValueError("Ambiguous camera names in the training split")
    remaining = [by_name[name] for name in previous["remaining_views"]]
    random.setstate(previous["python_rng"])
    np.random.set_state(previous["numpy_rng"])
    torch.set_rng_state(previous["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([rng.cpu() for rng in previous["cuda_rng"]])
    return remaining


def _check_gradients(model, iteration, counts):
    optimizer = getattr(model, "optimizer_uv", None) or model.optimizer
    norms = [param.grad.detach().norm() for group in optimizer.param_groups
             for param in group["params"] if param.grad is not None]
    if not norms:
        raise RuntimeError(f"Missing gradients at iteration {iteration}")
    norm = torch.stack(norms).norm().item()
    if not math.isfinite(norm):
        raise FloatingPointError(f"Non-finite gradients at iteration {iteration}")
    stage = str(getattr(model, "_stage", 0))
    counts[stage] = counts.get(stage, 0) + int(norm > 0)


def train(cfg, log, tb_writer):
    gaussians: BaseModel = create_model(cfg.model_cfg, log, cfg.work_dir, cfg.debug)
    scene = create_dataset(cfg.dataset_cfg, log, cfg.work_dir, cfg.debug)
    render_func = create_render_func(cfg.render_cfg)

    multichart = getattr(gaussians, "multichart", False)
    sampling = None
    if cfg.resume_from is None:
        gaussians.initialize(scene.scene_info.point_cloud, scene.cameras_extent)
        gaussians.setup_optim(cfg.optim_cfg)
        start_iteration = 0
    else:
        # Trusted four-chart checkpoints contain NumPy RNG state.
        state_dict, start_iteration = torch.load(
            cfg.resume_from, map_location="cuda", weights_only=not multichart
        )
        if cfg.model_cfg.type in ("PuzzleGaussian3D_V3", "PuzzleGaussian3D_MultiChart"):
            gaussians.spatial_lr_scale = float(scene.cameras_extent)
            state_dict.setdefault("training_iteration", start_iteration)
        if multichart:
            from models.inference import check_keys
            check_keys(state_dict, gaussians, start_iteration)
            sampling = state_dict.get("trainer_state")
            if not sampling:
                log.warning("Legacy checkpoint has no camera or RNG state. Restarting sampling.")
        gaussians.load_state_dict(state_dict, cfg.optim_cfg)
        # Optional loss-specific fine-tuning should not be forced to inherit
        # an exhausted scheduler from a converged checkpoint.  The default is
        # deliberately false so all existing resume behavior is unchanged.
        if bool(cfg.get("reset_optimizer_on_resume", False)):
            gaussians.setup_optim(cfg.optim_cfg)

    save_after_step = cfg.train_cfg.get("save_checkpoint_after_step", multichart)
    gradient_counts = {}
    atlas_gradient = None
    end_iteration = cfg.train_cfg.num_iterations
    if start_iteration >= end_iteration:
        raise ValueError("The training budget must exceed the checkpoint iteration")

    background = torch.tensor(cfg.dataset_cfg.background, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoints = _restore_sampling(sampling, scene.getTrainCameras().copy())
    ema_loss_for_log = 0.0
    progress_bar = tqdm(total=end_iteration - start_iteration)

    render = partial(
        render_func,
        cfg=cfg.render_cfg,
        bg_color=background,
        retain_grad=True,  # Required by geometry densification.
        debug=cfg.debug
    )

    def snapshot(iteration):
        with torch.no_grad():
            if iteration in cfg.train_cfg.visual_iters and not cfg.debug:
                log.info("\n[ITER {}] Saving Point Clouds {} points".format(iteration, len(gaussians.get_xyz)))
                os.makedirs(os.path.join(cfg.work_dir, 'pcds'), exist_ok=True)
                gaussians.save_point_cloud(os.path.join(cfg.work_dir, 'pcds', str(iteration) + ".ply"))

            if (iteration in cfg.train_cfg.visual_iters) or cfg.debug:
                visualize(tb_writer, log, iteration, end_iteration, gaussians, scene, render, show_gt=(iteration==min(cfg.train_cfg.visual_iters)))

        if iteration in cfg.train_cfg.ckpt_iters and not cfg.debug:
            _save_checkpoint(gaussians, iteration, cfg.work_dir, log, viewpoints)

    for iteration in range(start_iteration+1, end_iteration+1):

        iter_start.record()

        # Increase spherical harmonic degree at the configured interval.
        sh_upgrade_interval = cfg.train_cfg.get('sh_upgrade_interval', 1000)
        if sh_upgrade_interval > 0 and iteration % sh_upgrade_interval == 0:
            if hasattr(gaussians, 'oneupSHdegree'):
                gaussians.oneupSHdegree()

        if len(viewpoints) == 0:
            viewpoints = scene.getTrainCameras().copy()
        if cfg.debug:
            viewpoint = viewpoints.pop(0)
        else:
            viewpoint = viewpoints.pop(random.randint(0, len(viewpoints)-1))

        loss, loss_stats, extra_info = gaussians.compute_loss(iteration, end_iteration, viewpoint, render, cfg.loss_cfg)

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at iteration {iteration}")
            ema_loss_for_log = 0.4 * loss_value + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "L": f"{ema_loss_for_log:.{6}f}",
                    "N": f"{len(gaussians.get_xyz)}",
                })
            progress_bar.update(1)
            if iteration == end_iteration:
                progress_bar.close()

            if tb_writer:
                for loss_name, loss_val in loss_stats.items():
                    if isinstance(loss_val, torch.Tensor):
                        tb_writer.add_scalar('train_loss_patches/%s' % loss_name, loss_val.item(), iteration)
                    else:
                        tb_writer.add_scalar('train_loss_patches/%s' % loss_name, float(loss_val), iteration)
                iter_end.synchronize()
                tb_writer.add_scalar('iter_time', iter_start.elapsed_time(iter_end), iteration)

        if cfg.train_cfg.get("verify_gradients", False):
            _check_gradients(gaussians, iteration, gradient_counts)
        if multichart and iteration == 1:
            if any(p.requires_grad for p in gaussians.uv_net.parameters()):
                raise RuntimeError("The four-chart UV mapping must remain frozen")
            grad = gaussians._global_texture_rgb.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError("Missing or invalid atlas gradient")
            atlas_gradient = float(grad.norm())
            if not 0 < atlas_gradient < math.inf:
                raise RuntimeError("Expected a finite nonzero atlas gradient on the first view")
        # Keep the historical pre-update snapshot timing unless explicitly requested.
        if not save_after_step:
            snapshot(iteration)
        adaptive_stats = gaussians.optimize_step(iteration, end_iteration, cfg.train_cfg, extra_info)
        if save_after_step:
            snapshot(iteration)

        # Report changes in the surfel population.
        if adaptive_stats is not None and tb_writer:
            num_relocated = adaptive_stats.get('num_relocated', 0)
            num_added = adaptive_stats.get('num_added', 0)
            total_patches = adaptive_stats.get('total_patches', 0)

            if num_relocated > 0 or num_added > 0:
                tb_writer.add_scalar('adaptive/num_relocated', num_relocated, iteration)
                tb_writer.add_scalar('adaptive/num_added', num_added, iteration)
                tb_writer.add_scalar('adaptive/total_patches', total_patches, iteration)
                log.info(f"[ITER {iteration}] Adaptive: relocated={num_relocated}, added={num_added}, total={total_patches}")

    return {
        "start_iteration": start_iteration,
        "end_iteration": end_iteration,
        "updates": end_iteration - start_iteration,
        "last_loss": loss_value,
        "initial_atlas_gradient_norm": atlas_gradient,
        "nonzero_gradient_steps": gradient_counts,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
