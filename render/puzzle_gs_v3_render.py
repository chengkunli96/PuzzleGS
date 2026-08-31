"""
PuzzleGS v3 渲染器

使用 diff-puzzle-rasterization：
- 2DGS surfel 几何（来自 BBSplat）
- per-surfel alpha 纹理（bilinear 采样）
- 全局 2D 纹理 + Jacobian UV 映射（在 CUDA 端逐像素采样）
- SH 残差（视角相关颜色补偿）

与 V2 渲染器的关键区别：
- V2 (BBSplat): Python 端采样全局纹理 → 传 per-surfel (N,3,H,W) 给 CUDA
- V3 (diff-puzzle): 传全局纹理 (TR,TR,3) + uvs (N,2) + gradient_uvs (N,6) 给 CUDA
  CUDA 端通过 Jacobian 逐像素计算 UV 偏移，直接采样全局纹理
  梯度完整传播: texture → uv_center → Jacobian → delta_xyz → scale/rotation
"""

import torch
import torch.nn.functional as F
import math

from diff_puzzle_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def depths_to_points(view, depthmap):
    """将深度图转换为 3D 点云"""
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
    """从深度图计算伪表面法向量"""
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


def _get_backface_culling_config(cfg, override=None):
    """从配置中获取 backface culling 设置"""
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
    """获取 texture_alpha，支持 backface culling"""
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


def _create_raster_settings(viewpoint_camera, gaussians, cfg, bg_color,
                             scaling_modifier, debug, start_idx=0, end_idx=-1):
    """创建光栅化设置
    
    Args:
        start_idx: texture surfel range start (inclusive). Default 0.
        end_idx: texture surfel range end (exclusive). Default -1 means all surfels.
    """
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
    """
    处理 depth 输出（allmap = out_others）
    
    diff-puzzle out_others 结构（8 通道）：
        [0] depth_expected
        [1] alpha  
        [2:5] normal (3 通道)
        [5] depth_median
        [6] distortion
        [7] median_weight
    """
    render_depth_expected = allmap[0:1]
    render_alpha = allmap[1:2]
    render_normal = allmap[2:5]
    render_depth_median = allmap[5:6]
    render_dist = allmap[6:7]
    
    # 处理 NaN
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)
    render_depth_expected = render_depth_expected / (render_alpha + 1e-8)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # 法向量变换到相机坐标系
    render_normal_cam = (render_normal.permute(1, 2, 0) @ 
                         (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)
    
    # 伪表面深度
    depth_ratio = cfg.get('depth_ratio', 0.0)
    surf_depth = render_depth_expected * (1 - depth_ratio) + depth_ratio * render_depth_median
    
    # 从深度图计算伪表面法向量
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
    """
    PuzzleGS v3 渲染器 - 使用 diff-puzzle rasterizer
    
    流程：
    1. 获取 3D 几何参数（xyz, scaling, rotation）
    2. 获取 per-surfel alpha 纹理
    3. 获取 UV 中心 + Jacobian（gradient_uvs）
    4. 获取全局 RGB 纹理
    5. 传给 diff-puzzle rasterizer 在 CUDA 端完成 UV→RGB 采样 + alpha 合成
    
    与 V2 的区别：
    - 不在 Python 端采样纹理，而是传全局纹理给 CUDA
    - CUDA 端通过 Jacobian 逐像素计算精确 UV 并采样
    - 梯度可以从纹理一直传回到 scale/rotation
    """
    # ========== 几何参数 ==========
    xyz = gaussians.get_xyz          # (N, 3)
    scaling = gaussians.get_scaling  # (N, 2)
    rotation = gaussians.get_rotation  # (N, 4)
    
    # ========== Per-surfel alpha 纹理 ==========
    texture_alpha = _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling)
    
    # ========== UV 参数 ==========
    uvs = gaussians.get_uvs                    # (N, 2) in [0, 1]
    gradient_uvs = gaussians.get_gradient_uvs  # (N, 6) Jacobian row-major
    
    # ========== 全局纹理 ==========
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
    
    # ========== 光栅化设置 ==========
    raster_settings = _create_raster_settings(
        viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
        start_idx=start_idx, end_idx=end_idx,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    # ========== SH 残差 ==========
    shs = gaussians.get_features  # (N, (max_sh+1)^2, 3)
    
    # ========== 渲染 ==========
    # diff-puzzle CUDA 公式:
    #   color = (texture_rgb_from_global + sh_color) * alpha
    #   其中 texture_rgb = global_texture[uv + J · delta_xyz]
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
    
    # ========== 处理深度/法向量输出 ==========
    depth_info = _process_depth_outputs(allmap, viewpoint_camera, cfg)
    
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        # 几何输出
        "depth": depth_info['surf_depth'],
        "alpha": depth_info['render_alpha'],
        "normal": depth_info['render_normal_cam'],
        # 用于正则化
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
    """
    统一渲染函数：一次性计算所有输出
    
    包含:
    - 完整渲染（render）= sampled_shading * tex(uv) + SH 残差
    - RGB-only（纯全局纹理 albedo，shading=1, spec_rgb=0）- 用于 chromaticity loss
    - RGB-shaded（纹理 × shading，无 SH 残差）- 用于 no_sh loss / shading_lum loss
    - Shading 可视化：仅 Layer 0 的严格单通道灰度 shading
    - Residual 可视化：完整 Layer 1 + Layer 0 SH
    - 深度、法向量、alpha 等几何信息
    
    CUDA 公式: final_color = sampled_shading * tex(uv) + spec_rgb
    
    分解渲染策略：
    - rgb_only:   shading=1, spec_rgb=0 → 纯纹理 albedo
    - rgb_shaded: shading=actual, spec_rgb=0 → 纹理 × shading（no_sh loss 使用此输出）
    - shading_vis: Layer 0 only，white texture，spec_rgb=0
    - residual:   black global texture → Layer 1 complete + Layer 0 SH
    - 完整渲染:   shading=actual, spec_rgb=SH → 完整效果
    """
    # ========== 1. 获取所有几何参数（只计算一次）==========
    xyz = gaussians.get_xyz          # (N, 3)
    scaling = gaussians.get_scaling  # (N, 2)
    rotation = gaussians.get_rotation  # (N, 4)
    scaled_scaling = scaling * scaling_modifier
    
    # Per-surfel alpha 纹理
    texture_alpha = _get_texture_alpha(gaussians, viewpoint_camera, cfg, backface_culling)
    
    # UV 参数
    uvs = gaussians.get_uvs                    # (N, 2)
    gradient_uvs = gaussians.get_gradient_uvs  # (N, 6)
    
    # 全局纹理
    texture = gaussians.get_texture  # (TR, TR, 3)
    
    # Per-surfel shading texture
    shading_texture = gaussians.get_shading_texture  # (N, 3, H, W)
    
    # ========== 2. 设置光栅化 ==========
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
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    # SH features
    shs = gaussians.get_features  # (N, (max_sh+1)^2, 3)
    zero_colors = torch.zeros(xyz.shape[0], 3, device='cuda')
    
    # ========== 3. 主渲染（完整效果：纹理 + SH 残差）==========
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
    
    # ========== 4. 分解渲染（类似 V2 的分解方式）==========
    # CUDA 公式: color = sampled_shading * tex(uv) + spec_rgb
    #
    # 分解策略：
    # - rgb_only:     shading_texture=1, spec_rgb=0 → 纯纹理 albedo（需配合 shading mean reg）
    # - rgb_shaded:   shading_texture=actual, spec_rgb=0 → 纹理 × shading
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
        ones_shading = torch.ones_like(shading_texture)  # (N, 3, H, W) 全 1
        
        # 4a. RGB-only（纯纹理 = albedo，shading=1，无 SH 残差）
        #     shading_texture=1 → color = 1 * tex(uv) + 0 = tex(uv)
        #     配合 shading mean regularization (lambda_shading_mean)，
        #     约束 texture_shading 均值→1，使纹理学到真正的 albedo，
        #     此时 shading=1 渲染出的就是 albedo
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
        
        # 4b. RGB × shading（无 SH 残差）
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
            layer0_rasterizer = GaussianRasterizer(raster_settings=layer0_raster_settings)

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
    
    # ========== 5. 处理几何输出 ==========
    if render_geometry:
        depth_info = _process_depth_outputs(allmap, viewpoint_camera, cfg)
    else:
        depth_info = None
    
    return {
        # 主渲染输出
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        
        # 几何输出
        "depth": depth_info['surf_depth'] if depth_info is not None else None,
        "alpha": depth_info['render_alpha'] if depth_info is not None else allmap[1:2],
        "normal": depth_info['render_normal_cam'] if depth_info is not None else None,
        
        # 用于正则化
        "rend_alpha": depth_info['render_alpha'] if depth_info is not None else allmap[1:2],
        "rend_normal": depth_info['render_normal_cam'] if depth_info is not None else None,
        "rend_dist": depth_info['render_dist'] if depth_info is not None else None,
        "surf_depth": depth_info['surf_depth'] if depth_info is not None else None,
        "surf_normal": depth_info['surf_normal'] if depth_info is not None else None,
        
        # 分解渲染输出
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
    """
    渲染单独某一层的 surfels（用于可视化）
    
    Args:
        layer: 'nt' = non-texture surfels only (Layer 1)
               'tex' = texture surfels only (Layer 0)
    
    Layer 1 (non-texture) only 渲染：
        只取 Layer 1 的参数，start_idx=0, end_idx=0（所有 surfel 都当 non-texture）
        CUDA 公式: color = shading_texture_sample + SH
        
    Layer 0 (texture) only 渲染：
        只取 Layer 0 的参数，start_idx=0, end_idx=-1（所有 surfel 都当 texture）
        CUDA 公式: color = shading × tex(uv) + SH
    
    Returns:
        rendered_image: (3, H, W) 渲染结果
        None if stage != 1
    """
    if not hasattr(gaussians, '_stage') or gaussians._stage != 1:
        return None
    
    N0 = gaussians._n_layer0
    
    with torch.no_grad():
        # ========== 获取完整参数并切片 ==========
        all_xyz = gaussians.get_xyz
        all_scaling = gaussians.get_scaling
        all_rotation = gaussians.get_rotation
        all_opacity = gaussians.get_opacity  # 需要 unsqueeze 回 (N,1) 吗？不，get_opacity 返回 (N,1) 经过 sigmoid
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
            # 所有 surfel 都是 non-texture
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
            # 所有 surfel 都是 texture
            start_idx, end_idx = 0, -1
        else:
            raise ValueError(f"Unknown layer: {layer}, must be 'nt' or 'tex'")
        
        # ========== 光栅化 ==========
        screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, device="cuda")
        
        raster_settings = _create_raster_settings(
            viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier, debug,
            start_idx=start_idx, end_idx=end_idx,
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        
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
