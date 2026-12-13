"""Fit a four-chart map to frozen Gaussian centers.

This stage optimizes UV coordinates without texture supervision.
See modules/multichart_atlas.py for the four-chart UV license.
"""
import json
from time import monotonic

import torch
from pytorch3d.loss import chamfer_distance

from .modules.multichart_atlas import MultiChartAtlas


WEIGHTS = {
    "three_two_three": 1.0,
    "two_three_two": 1.0,
    "entropy": 0.04,
    "surface": 10.0,
    "cluster": 0.5,
    "jacobian_conformal": 0.4,
}


def _conformal_loss(uv, xyz):
    """Squared difference of the two singular values of the 2x3 UV Jacobian."""
    du, dv = (torch.autograd.grad(c.sum(), xyz, create_graph=True)[0] for c in uv.unbind(1))
    uu = du.square().sum(1)
    vv = dv.square().sum(1)
    uv_dot = (du * dv).sum(1)
    trace = uu + vv
    determinant = uu * vv - uv_dot.square()
    # Roundoff near equal singular values can produce a negative discriminant.
    delta = (trace.square() - 4 * determinant).clamp_min(1e-8).sqrt()
    large = ((trace + delta) * 0.5).clamp_min(1e-8).sqrt()
    small = ((trace - delta) * 0.5).clamp_min(1e-8).sqrt()
    return (large - small).square().mean()


def mapping_losses(atlas, xyz):
    """Compute the two cycles in raw local UV space before packing or clamping."""
    probs = atlas.probabilities(xyz)
    uv = torch.rand(len(xyz), 2, device=xyz.device)
    local = atlas.coordinates(xyz)
    generated = atlas.surface(uv).unbind(1)
    xyz_cycle, uv_cycle, entropy, conformal = [], [], [], []
    for chart, surface in enumerate(generated):
        reconstructed = atlas.surface(local[:, chart])[:, chart]
        xyz_cycle.append((probs[:, chart] * (xyz - reconstructed).norm(dim=1).square()).mean())
        recovered = atlas.coordinates(surface)[:, chart]
        uv_cycle.append((uv - recovered).norm(dim=1).square().mean())
        entropy.append(-(atlas.probabilities(surface)[:, chart] + 1e-6).log().mean())
        conformal.append(_conformal_loss(local[:, chart], xyz))

    distance, _ = chamfer_distance(xyz[None], torch.cat(generated)[None])
    centroids = (probs.T @ xyz) / probs.sum(dim=0)[:, None]
    cluster = (torch.cdist(xyz, centroids).square() * probs / len(xyz)).sum()
    return dict(three_two_three=sum(xyz_cycle), two_three_two=sum(uv_cycle),
                entropy=sum(entropy), surface=distance, cluster=cluster,
                jacobian_conformal=torch.stack(conformal).mean())


def train_mapping(points, output, steps, seed, points_sha256):
    """Preserve the original independent Adam groups and cosine horizon."""
    batch_size = min(len(points), 5120)
    # Packing resolution is only used downstream. Mapping learns local coordinates.
    atlas = MultiChartAtlas(resolution=1024).cuda()
    optimizers = {name: torch.optim.Adam(net.parameters(), lr=1e-4)
                  for name, net in atlas.named_children()}
    schedules = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250000)
                 for name, opt in optimizers.items()}
    scaler = torch.amp.GradScaler("cuda", init_scale=65536.0)
    stats = dict(seed=seed, points_sha256=points_sha256, points=len(points), charts=4,
                 batch_size=batch_size, loss_weights=WEIGHTS, coordinate_frame="as stored",
                 target_steps=steps, initial_lr=1e-4, scheduler_horizon=250000,
                 initial_grad_scale=scaler.get_scale())
    (output / "config.json").write_text(json.dumps(stats, indent=2))
    start = monotonic()
    counts = dict.fromkeys(optimizers, 0)
    successful = 0
    updates = dict.fromkeys(optimizers, 0)
    for step in range(1, steps + 1):
        # Keep permutation and UV sampling on separate CPU and CUDA RNG streams.
        indices = torch.randperm(len(points))[:batch_size]
        batch = points[indices].requires_grad_()
        atlas.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            terms = mapping_losses(atlas, batch)
            loss = sum(WEIGHTS[key] * value for key, value in terms.items())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite mapping loss at step {step}")
        scaler.scale(loss).backward()
        norms = []
        for name, net in atlas.named_children():
            scaler.unscale_(optimizers[name])
            norms.append(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()])))
            scaler.step(optimizers[name])

        scaler.update()
        norms = torch.stack(norms)
        # GradScaler can skip a single optimizer on overflow. Only advance
        # that network's schedule when it actually received a finite update.
        for name, finite in zip(optimizers, torch.isfinite(norms).tolist()):
            if finite:
                schedules[name].step()
                updates[name] += 1
        valid = (torch.isfinite(norms) & (norms > 0)).tolist()
        successful += int(all(valid))
        for name, ok in zip(optimizers, valid):
            counts[name] += int(ok)
        if step == 1 or step % 200 == 0 or step == steps:
            stats.update(iterations=step, optimizer_updates=updates, grad_scale=scaler.get_scale(),
                         nonzero_gradient_steps=successful, network_gradient_steps=counts,
                         last_loss=loss.item(), last_terms={k: v.item() for k, v in terms.items()},
                         seconds=monotonic() - start, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
            (output / "training.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
            print(f"Mapping {step}/{steps}, loss {loss.item():.6f}, valid gradients {successful}", flush=True)
        if step == steps or step % 5000 == 0:
            if not successful or not all(torch.isfinite(p).all() for p in atlas.parameters()):
                raise FloatingPointError("Invalid mapping parameters or no joint finite gradient step")
            torch.save({"net_state": atlas.state_dict(), "step": step, "points_sha256": points_sha256},
                       output / "checkpoints" / f"{step}.pth")
