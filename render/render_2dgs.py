import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.sh import eval_sh


def depths_to_points(view, depthmap):
    """Convert depth map to 3D point cloud"""
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    fx = W / (2 * math.tan(view.FoVx / 2.))
    fy = H / (2 * math.tan(view.FoVy / 2.))
    intrins = torch.tensor(
        [[fx, 0., W / 2.],
         [0., fy, H / 2.],
         [0., 0., 1.0]]
    ).float().cuda()
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(), indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3, :3].T
    rays_o = c2w[:3, 3]
    points = depthmap.reshape(-1, 1) * rays_d + rays_o
    return points


def depth_to_normal(view, depth):
    """Compute pseudo surface normal from depth map"""
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


def render_2dgs(viewpoint_camera, gaussians, cfg, bg_color, scaling_modifier=1.0, override_color=None, extra_attrs=None, retain_grad=False, debug=False, rgb_only=False):
    """
    Render the scene using 2D Gaussian Splatting (surfel-based).
    
    This renderer uses diff_surfel_rasterization for 2D Gaussian primitives.
    
    Background tensor (bg_color) must be on GPU!
    
    Args:
        rgb_only: If True, skip expensive post-processing (depth_to_normal, etc.)
                  and return only the rendered image. Useful for FPS benchmarking.
    """
 
    # Training needs gradients on the screen-space means for densification.
    # Inference/FPS runs under torch.no_grad(), so avoid autograd allocation there.
    needs_screen_grad = torch.is_grad_enabled() or retain_grad
    screenspace_points = torch.zeros_like(
        gaussians.get_xyz,
        dtype=gaussians.get_xyz.dtype,
        requires_grad=needs_screen_grad,
        device="cuda",
    )
    if needs_screen_grad:
        screenspace_points = screenspace_points + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree if hasattr(gaussians, 'active_sh_degree') else 0,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = gaussians.get_xyz
    means2D = screenspace_points
    opacity = gaussians.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if cfg.compute_cov3D_python:
        # For 2DGS, compute surfel-to-world transformation
        splat2world = gaussians.get_covariance(scaling_modifier)
        W, H = viewpoint_camera.image_width, viewpoint_camera.image_height
        near, far = viewpoint_camera.znear, viewpoint_camera.zfar
        ndc2pix = torch.tensor([
            [W / 2, 0, 0, (W - 1) / 2],
            [0, H / 2, 0, (H - 1) / 2],
            [0, 0, far - near, near],
            [0, 0, 0, 1]
        ]).float().cuda().T
        world2pix = viewpoint_camera.full_proj_transform @ ndc2pix
        cov3D_precomp = (splat2world[:, [0, 1, 3]] @ world2pix[:, [0, 1, 3]]).permute(0, 2, 1).reshape(-1, 9)  # column major
    else:
        scales = gaussians.get_scaling
        rotations = gaussians.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if cfg.convert_SHs_python:
            shs_view = gaussians.get_features.transpose(1, 2).view(-1, 3, (gaussians.max_sh_degree + 1) ** 2)
            dir_pp = (gaussians.get_xyz - viewpoint_camera.camera_center.repeat(gaussians.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(gaussians.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = gaussians.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image
    rendered_image, radii, allmap = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rets = {
        "render": rendered_image,
        "viewspace_points": means2D,
        "visibility_filter": radii > 0,
        "radii": radii,
    }

    # When rgb_only is True, skip all post-processing (depth_to_normal, etc.)
    # to get pure rasterization speed for FPS benchmarking.
    if rgb_only:
        return rets

    # Additional regularizations specific to 2DGS
    render_alpha = allmap[1:2]

    # Get normal map
    # Transform normal from view space to world space
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1, 2, 0) @ (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)
    
    # Get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # Get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # Get depth distortion map
    render_dist = allmap[6:7]

    # Pseudo surface attributes
    # surf depth is either median or expected by setting depth_ratio to 1 or 0
    # For bounded scene, use median depth, i.e., depth_ratio = 1
    # For unbounded scene, use expected depth, i.e., depth_ratio = 0, to reduce disk aliasing
    depth_ratio = cfg.depth_ratio if hasattr(cfg, 'depth_ratio') else 0.0
    surf_depth = render_depth_expected * (1 - depth_ratio) + depth_ratio * render_depth_median
    
    # Assume the depth points form the 'surface' and generate pseudo surface normal for regularizations
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2, 0, 1)
    # Remember to multiply with accum_alpha since render_normal is unnormalized
    surf_normal = surf_normal * (render_alpha).detach()

    rets.update({
        'rend_alpha': render_alpha,
        'rend_normal': render_normal,
        'rend_dist': render_dist,
        'surf_depth': surf_depth,
        'surf_normal': surf_normal,
    })

    return rets
