from .render import render
from .render_2dgs import render_2dgs
from .puzzle_gs_v3_render import puzzle_gs_v3_render, puzzle_gs_v3_render_all, puzzle_gs_v3_render_layer

type2render_func = dict(
    render=render,
    render_2dgs=render_2dgs,
    puzzle_gs_v3_render=puzzle_gs_v3_render,
    puzzle_gs_v3_render_all=puzzle_gs_v3_render_all,
)

def create_render_func(cfg, *args, **kargs):
    return type2render_func[cfg.type]
