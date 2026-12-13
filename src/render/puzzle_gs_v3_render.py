"""Rasterize surfels by sampling the global atlas at UV + J times the pixel offset."""

import torch
import math

from diff_puzzle_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def depths_to_points(view, depthmap):
    """Unproject a depth map into world coordinates."""
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    fx = W / (2 * math.tan(view.FoVx / 2.))
    fy = H / (2 * math.tan(view.FoVy / 2.))
    intrins = torch.tensor(
        [[fx, 0., W/2.],
        [0., fy, H/2.],
        [0., 0., 1.0]]
    ).float().cuda()
    grid_x, grid_y = torch.meshgrid(
        torch.arange(W, device='cuda').float(),
        torch.arange(H, device='cuda').float(),
        indexing='xy'
    )
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3,:3].T
    rays_o = c2w[:3, 3]
    points = depthmap.reshape(-1, 1) * rays_d + rays_o
    return points


def depth_to_normal(view, depth):
    """Estimate normals from neighboring unprojected points."""
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


def _get_backface_culling_config(cfg, override=None):
    if override is not None:
        return override, 0.0
    
    backface_cfg = cfg.get('backface_culling', None)
    if backface_cfg is None:
        return None, 0.0
    
    if isinstance(backface_cfg, str):
        return backface_cfg, 0.0
    elif isinstance(backface_cfg, dict):
        enable = backface_cfg.get('enable', False)
        if not enable:
            return None, 0.0
        mode = backface_cfg.get('mode', 'hard')
        threshold = backface_cfg.get('threshold', 0.0)
        return mode, threshold
    else:
        return None, 0.0


def _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling):
    bc_mode, bc_threshold = _get_backface_culling_config(cfg, backface_culling)
    if bc_mode == 'none':
        bc_mode = None
    
    if bc_mode is not None and hasattr(gaussians, 'get_texture_alpha_with_backface_culling'):
        texture_alpha = gaussians.get_texture_alpha_with_backface_culling(
            viewpoint_camera, mode=bc_mode, threshold=bc_threshold
        )
    else:
        texture_alpha = gaussians.get_texture_alpha
    
    assert texture_alpha.dim() == 3, f"texture_alpha should be 3D, got {texture_alpha.dim()}D"
    assert texture_alpha.shape[1] == texture_alpha.shape[2], \
        f"texture_alpha should be square, got shape {texture_alpha.shape}"
    
    return texture_alpha


def _rasterizer(gaussians, settings):
    """Clamp sampling footprints to the selected atlas tile for four-chart models."""
    cls = GaussianRasterizer
    if getattr(gaussians, 'multichart', False):
        from diff_puzzle_multichart import GaussianRasterizer as cls
    return cls(raster_settings=settings)


def _create_raster_settings(viewpoint_camera, gaussians, cfg, bg_color,
                             scaling_modifier, debug, start_idx=0, end_idx=-1):
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    
    return GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=debug,
        start_idx=start_idx,
        end_idx=end_idx,
    )


def _process_depth_outputs(allmap, viewpoint_camera, cfg):
    render_depth_expected = allmap[0:1]
    render_alpha = allmap[1:2]
    render_normal = allmap[2:5]
    render_depth_median = allmap[5:6]
    render_dist = allmap[6:7]


    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)
    render_depth_expected = render_depth_expected / (render_alpha + 1e-8)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)


    render_normal_cam = (render_normal.permute(1, 2, 0) @ 
                         (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)


    depth_ratio = cfg.get('depth_ratio', 0.0)
    surf_depth = render_depth_expected * (1 - depth_ratio) + depth_ratio * render_depth_median


    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2, 0, 1)
    surf_normal = surf_normal * render_alpha.detach()
    
    return {
        'render_alpha': render_alpha,
        'render_normal_cam': render_normal_cam,
        'render_dist': render_dist,
        'surf_depth': surf_depth,
        'surf_normal': surf_normal,
    }


def puzzle_gs_v3_render(
    viewpoint_camera,
    gaussians,  # PuzzleGaussian3D_V3 model
    cfg,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    extra_attrs=None,
    retain_grad=False,
    debug=False,
    backface_culling=None,
):
    """Render textured surfels using per-pixel Jacobian offsets."""

    xyz = gaussians.get_xyz          # (N, 3)
    scaling = gaussians.get_scaling  # (N, 2)
    rotation = gaussians.get_rotation  # (N, 4)


    texture_alpha = _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling)


    uvs = gaussians.get_uvs                    # (N, 2) in [0, 1]
    gradient_uvs = gaussians.get_gradient_uvs  # (N, 6) Jacobian row-major


    texture = gaussians.get_texture  # (TR, TR, 3) in [0, 1]
    
    # ========== Per-surfel shading texture ==========
    shading_texture = gaussians.get_shading_texture  # (N, 3, H, W)
    
    # ========== Screen-space points ==========
    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass
    
    # ========== Texture surfel range ==========
    start_idx, end_idx = getattr(gaussians, 'get_texture_surfel_range', lambda: (0, -1))()


    raster_settings = _create_raster_settings(
        viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
        start_idx=start_idx, end_idx=end_idx,
    )
    rasterizer = _rasterizer(gaussians, raster_settings)


    shs = gaussians.get_features  # (N, (max_sh+1)^2, 3)


    #   color = (texture_rgb_from_global + sh_color) * alpha

    #        sh_color = SH(view_dir) + 0.5, clamped to [0, 1]
    #        alpha = bilinear_sample(texture_alpha, s)
    if gaussians.use_color_residual:
        rendered_image, radii, allmap = rasterizer(
            means3D=xyz,
            means2D=screenspace_points,
            texture_alpha=texture_alpha,
            uvs=uvs,
            gradient_uvs=gradient_uvs,
            texture=texture,
            shading_texture=shading_texture,
            shs=shs,
            colors_precomp=None,
            scales=scaling * scaling_modifier,
            rotations=rotation,
            cov3D_precomp=None,
        )
    else:
        colors_precomp = torch.zeros(xyz.shape[0], 3, device='cuda')
        rendered_image, radii, allmap = rasterizer(
            means3D=xyz,
            means2D=screenspace_points,
            texture_alpha=texture_alpha,
            uvs=uvs,
            gradient_uvs=gradient_uvs,
            texture=texture,
            shading_texture=shading_texture,
            shs=None,
            colors_precomp=colors_precomp,
            scales=scaling * scaling_modifier,
            rotations=rotation,
            cov3D_precomp=None,
        )


    depth_info = _process_depth_outputs(allmap, viewpoint_camera, cfg)
    
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,

        "depth": depth_info['surf_depth'],
        "alpha": depth_info['render_alpha'],
        "normal": depth_info['render_normal_cam'],

        "rend_alpha": depth_info['render_alpha'],
        "rend_normal": depth_info['render_normal_cam'],
        "rend_dist": depth_info['render_dist'],
        "surf_depth": depth_info['surf_depth'],
        "surf_normal": depth_info['surf_normal'],
    }


def puzzle_gs_v3_render_all(
    viewpoint_camera,
    gaussians,  # PuzzleGaussian3D_V3 model
    cfg,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    extra_attrs=None,
    retain_grad=False,
    debug=False,
    render_rgb_only=True,
    render_rgb_shaded=True,
    render_shading_vis=True,
    render_geometry=True,
    backface_culling=None,
    residual_mode='semantic',
):
    """Render the full model and optional appearance decompositions."""

    xyz = gaussians.get_xyz          # (N, 3)
    scaling = gaussians.get_scaling  # (N, 2)
    rotation = gaussians.get_rotation  # (N, 4)
    scaled_scaling = scaling * scaling_modifier


    texture_alpha = _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling)


    uvs = gaussians.get_uvs                    # (N, 2)
    gradient_uvs = gaussians.get_gradient_uvs  # (N, 6)


    texture = gaussians.get_texture  # (TR, TR, 3)
    
    # Per-surfel shading texture
    shading_texture = gaussians.get_shading_texture  # (N, 3, H, W)


    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass
    
    # Texture surfel range
    start_idx, end_idx = getattr(gaussians, 'get_texture_surfel_range', lambda: (0, -1))()
    
    raster_settings = _create_raster_settings(
        viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
        start_idx=start_idx, end_idx=end_idx,
    )
    rasterizer = _rasterizer(gaussians, raster_settings)
    
    # SH features
    shs = gaussians.get_features  # (N, (max_sh+1)^2, 3)
    zero_colors = torch.zeros(xyz.shape[0], 3, device='cuda')


    if gaussians.use_color_residual:
        rendered_image, radii, allmap = rasterizer(
            means3D=xyz,
            means2D=screenspace_points,
            texture_alpha=texture_alpha,
            uvs=uvs,
            gradient_uvs=gradient_uvs,
            texture=texture,
            shading_texture=shading_texture,
            shs=shs,
            colors_precomp=None,
            scales=scaled_scaling,
            rotations=rotation,
            cov3D_precomp=None,
        )
    else:
        rendered_image, radii, allmap = rasterizer(
            means3D=xyz,
            means2D=screenspace_points,
            texture_alpha=texture_alpha,
            uvs=uvs,
            gradient_uvs=gradient_uvs,
            texture=texture,
            shading_texture=shading_texture,
            shs=None,
            colors_precomp=zero_colors,
            scales=scaled_scaling,
            rotations=rotation,
            cov3D_precomp=None,
        )


    #


    # - shading_vis:  Layer 0 only, white texture, scalar shading, no SH
    # - residual:     complete Layer 1 + Layer 0 SH (black global texture)
    rendered_rgb_only = None
    rendered_rgb_shaded = None
    rendered_shading_vis = None
    residual = None
    residual_vis = None
    
    need_decomposed = render_rgb_only or render_rgb_shaded or render_shading_vis
    
    if need_decomposed:
        screenspace_points_dummy = torch.zeros_like(xyz, dtype=xyz.dtype, device="cuda")
        ones_shading = torch.ones_like(shading_texture)


        #     shading_texture=1 → color = 1 * tex(uv) + 0 = tex(uv)


        if render_rgb_only:
            rendered_rgb_only, _, _ = rasterizer(
                means3D=xyz,
                means2D=screenspace_points_dummy,
                texture_alpha=texture_alpha,
                uvs=uvs,
                gradient_uvs=gradient_uvs,
                texture=texture,
                shading_texture=ones_shading,
                shs=None,
                colors_precomp=zero_colors,
                scales=scaled_scaling,
                rotations=rotation,
                cov3D_precomp=None,
            )


        #     shading_texture=actual → color = sf * tex(uv) + 0
        if render_rgb_shaded or render_shading_vis:
            rendered_rgb_shaded_result, _, _ = rasterizer(
                means3D=xyz,
                means2D=screenspace_points_dummy,
                texture_alpha=texture_alpha,
                uvs=uvs,
                gradient_uvs=gradient_uvs,
                texture=texture,
                shading_texture=shading_texture,
                shs=None,
                colors_precomp=zero_colors,
                scales=scaled_scaling,
                rotations=rotation,
                cov3D_precomp=None,
            )
            
            if render_rgb_shaded:
                rendered_rgb_shaded = rendered_rgb_shaded_result
        
        # 4c. Strict Layer-0-only scalar shading visualization.
        #     Layer 1 stores an RGB appearance texture rather than scalar shading,
        #     so it must be excluded from this visualization.
        if render_shading_vis:
            if getattr(gaussians, '_stage', 0) == 1 and getattr(gaussians, '_n_layer0', 0) > 0:
                n_layer0 = gaussians._n_layer0
            else:
                n_layer0 = xyz.shape[0]

            TR = texture.shape[0]
            white_texture = torch.ones(TR, TR, 3, device='cuda')
            layer0_xyz = xyz[:n_layer0]
            layer0_screenspace = torch.zeros_like(layer0_xyz, dtype=layer0_xyz.dtype, device='cuda')
            layer0_zero_colors = torch.zeros(n_layer0, 3, device='cuda')
            layer0_raster_settings = _create_raster_settings(
                viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
                start_idx=0, end_idx=-1,
            )
            layer0_rasterizer = _rasterizer(gaussians, layer0_raster_settings)

            rendered_shading_vis, _, _ = layer0_rasterizer(
                means3D=layer0_xyz,
                means2D=layer0_screenspace,
                texture_alpha=texture_alpha[:n_layer0],
                uvs=uvs[:n_layer0],
                gradient_uvs=gradient_uvs[:n_layer0],
                texture=white_texture,
                shading_texture=shading_texture[:n_layer0],
                shs=None,
                colors_precomp=layer0_zero_colors,
                scales=scaled_scaling[:n_layer0],
                rotations=rotation[:n_layer0],
                cov3D_precomp=None,
            )

            # Enforce exact R=G=B even if tiny channel-wise numerical differences
            # are introduced by rasterization.
            shading_gray = rendered_shading_vis.mean(dim=0, keepdim=True)
            rendered_shading_vis = shading_gray.expand(3, -1, -1).contiguous()

        if render_shading_vis and residual_mode == 'legacy':
            # Legacy signed image-space residual:
            #   zero -> 0.5 gray, positive -> brighter, negative -> darker.
            residual = rendered_image - rendered_rgb_shaded_result
            residual_vis = torch.clamp(residual * 0.5 + 0.5, 0.0, 1.0)
        elif render_shading_vis:
            # 4d. Residual visualization under the two-layer definition:
            #     - Layer 0 texture term is removed by using a black global texture,
            #       leaving only its SH term.
            #     - Layer 1 ignores the global texture by design, so its complete RGB
            #       appearance (including its SH term) remains.
            # This extra rasterization is visualization-only; training calls that
            # request rgb_shaded but not shading_vis keep their original cost.
            black_texture = torch.zeros_like(texture)
            if gaussians.use_color_residual:
                residual, _, _ = rasterizer(
                    means3D=xyz,
                    means2D=screenspace_points_dummy,
                    texture_alpha=texture_alpha,
                    uvs=uvs,
                    gradient_uvs=gradient_uvs,
                    texture=black_texture,
                    shading_texture=shading_texture,
                    shs=shs,
                    colors_precomp=None,
                    scales=scaled_scaling,
                    rotations=rotation,
                    cov3D_precomp=None,
                )
            else:
                residual, _, _ = rasterizer(
                    means3D=xyz,
                    means2D=screenspace_points_dummy,
                    texture_alpha=texture_alpha,
                    uvs=uvs,
                    gradient_uvs=gradient_uvs,
                    texture=black_texture,
                    shading_texture=shading_texture,
                    shs=None,
                    colors_precomp=zero_colors,
                    scales=scaled_scaling,
                    rotations=rotation,
                    cov3D_precomp=None,
                )
            residual_vis = torch.clamp(residual, 0.0, 1.0)


    if render_geometry:
        depth_info = _process_depth_outputs(allmap, viewpoint_camera, cfg)
    else:
        depth_info = None
    
    return {

        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,


        "depth": depth_info['surf_depth'] if depth_info is not None else None,
        "alpha": depth_info['render_alpha'] if depth_info is not None else allmap[1:2],
        "normal": depth_info['render_normal_cam'] if depth_info is not None else None,


        "rend_alpha": depth_info['render_alpha'] if depth_info is not None else allmap[1:2],
        "rend_normal": depth_info['render_normal_cam'] if depth_info is not None else None,
        "rend_dist": depth_info['render_dist'] if depth_info is not None else None,
        "surf_depth": depth_info['surf_depth'] if depth_info is not None else None,
        "surf_normal": depth_info['surf_normal'] if depth_info is not None else None,


        "rgb_only": rendered_rgb_only,
        "rgb_shaded": rendered_rgb_shaded,
        "shading_vis": rendered_shading_vis,
        "residual": residual,
        "residual_vis": residual_vis,
    }


def puzzle_gs_v3_render_layer(
    viewpoint_camera,
    gaussians,
    cfg,
    bg_color: torch.Tensor,
    layer='nt',
    scaling_modifier=1.0,
    debug=False,
    backface_culling=None,
):
    """Render one layer using the same camera and sampling policy as the full model."""
    if not hasattr(gaussians, '_stage') or gaussians._stage != 1:
        return None
    
    N0 = gaussians._n_layer0
    
    with torch.no_grad():

        all_xyz = gaussians.get_xyz
        all_scaling = gaussians.get_scaling
        all_rotation = gaussians.get_rotation
        all_texture_alpha = _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling)
        all_uvs = gaussians.get_uvs
        all_gradient_uvs = gaussians.get_gradient_uvs
        all_shading_texture = gaussians.get_shading_texture
        all_shs = gaussians.get_features if gaussians.use_color_residual else None
        texture = gaussians.get_texture
        
        if layer == 'nt':
            # Layer 1 only: indices [N0:]
            xyz = all_xyz[N0:]
            scaling = all_scaling[N0:]
            rotation = all_rotation[N0:]
            texture_alpha = all_texture_alpha[N0:]
            uvs = all_uvs[N0:]
            gradient_uvs = all_gradient_uvs[N0:]
            shading_texture = all_shading_texture[N0:]
            shs = all_shs[N0:] if all_shs is not None else None

            start_idx, end_idx = 0, 0
        elif layer == 'tex':
            # Layer 0 only: indices [:N0]
            xyz = all_xyz[:N0]
            scaling = all_scaling[:N0]
            rotation = all_rotation[:N0]
            texture_alpha = all_texture_alpha[:N0]
            uvs = all_uvs[:N0]
            gradient_uvs = all_gradient_uvs[:N0]
            shading_texture = all_shading_texture[:N0]
            shs = all_shs[:N0] if all_shs is not None else None

            start_idx, end_idx = 0, -1
        else:
            raise ValueError(f"Unknown layer: {layer}, must be 'nt' or 'tex'")


        screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, device="cuda")
        
        raster_settings = _create_raster_settings(
            viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
            start_idx=start_idx, end_idx=end_idx,
        )
        rasterizer = _rasterizer(gaussians, raster_settings)
        
        if shs is not None:
            rendered_image, _, _ = rasterizer(
                means3D=xyz,
                means2D=screenspace_points,
                texture_alpha=texture_alpha,
                uvs=uvs,
                gradient_uvs=gradient_uvs,
                texture=texture,
                shading_texture=shading_texture,
                shs=shs,
                colors_precomp=None,
                scales=scaling * scaling_modifier,
                rotations=rotation,
                cov3D_precomp=None,
            )
        else:
            zero_colors = torch.zeros(xyz.shape[0], 3, device='cuda')
            rendered_image, _, _ = rasterizer(
                means3D=xyz,
                means2D=screenspace_points,
                texture_alpha=texture_alpha,
                uvs=uvs,
                gradient_uvs=gradient_uvs,
                texture=texture,
                shading_texture=shading_texture,
                shs=None,
                colors_precomp=zero_colors,
                scales=scaling * scaling_modifier,
                rotations=rotation,
                cov3D_precomp=None,
            )
    
    return rendered_image
