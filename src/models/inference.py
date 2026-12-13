"""Restore inference parameters from a trusted PuzzleGS V3 checkpoint."""
import logging
from collections.abc import Mapping


def check_keys(state, model, iteration):
    """Reject missing render parameters before the trainer's compatibility defaults run."""
    if not isinstance(state, Mapping):
        raise ValueError("Expected a dictionary of V3 parameters")
    required = {
        "params", "texture_shading", "sh_params", "sh_degree", "net_state",
        "grid_deforming", "uv_normalization", "uv_anchor", "uv_anchor_gradient",
        "stage", "n_layer0",
    }
    optional = {"optimizer", "optimizer_tex", "spatial_lr_scale", "texture_trainable",
                "trainer_state", "training_iteration", "parameterization"}
    if state.get("stage") == 1:
        required.update({"layer1_params", "layer1_shading", "layer1_sh"})
    if getattr(model, "multichart", False):
        required.add("atlas_layout")
    missing = sorted(required - state.keys())
    unexpected = sorted(state.keys() - required - optional)
    if missing or unexpected:
        raise ValueError(f"Checkpoint missing keys {missing}, unexpected keys {unexpected}")
    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Expected a non-negative iteration")
    if state["stage"] not in (0, 1) or state.get("training_iteration", iteration) != iteration:
        raise ValueError("Invalid stage or inconsistent training iteration")
    for name, length in {"params": 6, "net_state": 3, "sh_params": 2, "sh_degree": 2,
                         "uv_normalization": 2, "layer1_params": 5, "layer1_sh": 2}.items():
        if name in required and (not isinstance(state[name], (tuple, list))
                                 or len(state[name]) != length):
            raise ValueError(f"Expected {length} items in {name}")
    patch = model.patch_size
    for layer, params, shading, channels in (
        (0, "params", "texture_shading", 1),
        (1, "layer1_params", "layer1_shading", 3),
    ):
        if params not in required:
            continue
        shape = getattr(state[params][0], "shape", ())
        if len(shape) != 2 or shape[1] != 3 or shape[0] <= 0:
            raise ValueError(f"Expected non-empty Layer-{layer} xyz positions")
        count = shape[0]
        if layer == 0 and state["stage"] == 1 and state["n_layer0"] != count:
            raise ValueError("Inconsistent Layer-0 surfel count")
        if tuple(getattr(state[shading], "shape", ())) != (count, channels, patch, patch):
            raise ValueError(f"Inconsistent Layer-{layer} shading dimensions")
    size = model.global_texture_size
    if tuple(getattr(state["params"][-1], "shape", ())) != (1, 3, size, size):
        raise ValueError("Texture dimensions disagree with model configuration")
    if "atlas_layout" in required:
        layout = state["atlas_layout"]
        if not isinstance(layout, Mapping) or any(layout.get(k) != v for k, v in
               dict(charts=4, rows=2, columns=2, resolution=size).items()):
            raise ValueError(f"Unsupported atlas layout {layout}")
    if state.get("parameterization", "logit") != "logit":
        raise ValueError("Unsupported V3 texture parameterization")
    for name, module, weights in zip(
        ("uv_net", "inv_uv_net", "geo_emb", "grid_deforming"),
        (model.uv_net, model.inv_uv_net, model.geo_emb, model.grid_deforming),
        (*state["net_state"], state["grid_deforming"]), strict=True
    ):
        expected = set(module.state_dict()) if module is not None else set()
        if weights is not None and not isinstance(weights, Mapping):
            raise ValueError(f"Invalid state dictionary for {name}")
        actual = set(weights or {})
        if expected != actual:
            raise ValueError(f"{name} missing keys {sorted(expected - actual)}, "
                             f"unexpected keys {sorted(actual - expected)}")


def load_model(cfg, checkpoint, output):
    import torch
    from models import create_model

    log = logging.getLogger("PuzzleGS")
    if cfg.type not in ("PuzzleGaussian3D_V3", "PuzzleGaussian3D_MultiChart"):
        raise ValueError(f"Unsupported V3 model {cfg.type}")
    if cfg.type == "PuzzleGaussian3D_V3" and cfg.get("uv_backend"):
        raise ValueError(f"Unsupported UV backend for {cfg.type}")
    model = create_model(cfg, log, str(output))
    # Historical training snapshots include NumPy RNG state. Only load trusted files.
    payload = torch.load(checkpoint, map_location="cuda", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise ValueError("Expected a (state, iteration) V3 checkpoint")
    state, iteration = payload
    check_keys(state, model, iteration)
    # Four-chart pilots predate the explicit marker but always stored logits.
    if "atlas_layout" in state:
        state.setdefault("parameterization", "logit")
    model.load_state_dict(state, optim_cfg=None)
    model.eval()
    return model, int(iteration)
