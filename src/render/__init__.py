from .render import render
from .puzzle_gs_v3_render import puzzle_gs_v3_render, puzzle_gs_v3_render_all, puzzle_gs_v3_render_layer

type2render_func = dict(
    render=render,
    puzzle_gs_v3_render=puzzle_gs_v3_render,
    puzzle_gs_v3_render_all=puzzle_gs_v3_render_all,
)

def create_render_func(cfg, *args, **kargs):
    return type2render_func[cfg.type]
