#
# diff-puzzle-rasterization
# Python API: GaussianRasterizationSettings + GaussianRasterizer (autograd)
# Combines BBSplat 2DGS surfel geometry with a global 2D planar texture.
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)


def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    texture_alpha,
    uvs,
    gradient_uvs,
    texture,
    shading_texture,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        texture_alpha,
        uvs,
        gradient_uvs,
        texture,
        shading_texture,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        texture_alpha,
        uvs,
        gradient_uvs,
        texture,
        shading_texture,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        # Resolve end_idx: -1 means all surfels are texture surfels
        start_idx = raster_settings.start_idx
        end_idx = raster_settings.end_idx
        if end_idx < 0:
            end_idx = means3D.shape[0]

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            texture_alpha,
            uvs,
            gradient_uvs,
            texture,
            shading_texture,
            start_idx,
            end_idx,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(
            color, depth, colors_precomp, means3D, scales, rotations,
            texture_alpha, uvs, gradient_uvs, texture, shading_texture,
            cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer
        )

        return color, radii, depth

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_depth):
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        (
            out_colors, out_others, colors_precomp, means3D, scales, rotations,
            texture_alpha, uvs, gradient_uvs, texture, shading_texture,
            cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer
        ) = ctx.saved_tensors

        # Resolve end_idx: -1 means all surfels are texture surfels
        start_idx = raster_settings.start_idx
        end_idx = raster_settings.end_idx
        if end_idx < 0:
            end_idx = means3D.shape[0]

        # Restructure args as C++ method expects them
        args = (
            raster_settings.bg,
            means3D,
            radii,
            out_colors,
            out_others,
            colors_precomp,
            texture_alpha,
            scales,
            rotations,
            uvs,
            gradient_uvs,
            texture,
            shading_texture,
            start_idx,
            end_idx,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_out_color,
            grad_depth,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            raster_settings.debug
        )

        # Compute gradients
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (
                    grad_means2D, grad_colors_precomp, grad_texture_alpha,
                    grad_uvs, grad_gradient_uvs, grad_texture, grad_shading_texture,
                    grad_means3D, grad_cov3Ds_precomp, grad_sh,
                    grad_scales, grad_rotations
                ) = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            (
                grad_means2D, grad_colors_precomp, grad_texture_alpha,
                grad_uvs, grad_gradient_uvs, grad_texture, grad_shading_texture,
                grad_means3D, grad_cov3Ds_precomp, grad_sh,
                grad_scales, grad_rotations
            ) = _C.rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,       # means3D
            grad_means2D,       # means2D
            grad_sh,            # sh
            grad_colors_precomp,  # colors_precomp
            grad_texture_alpha, # texture_alpha
            grad_uvs,           # uvs
            grad_gradient_uvs,  # gradient_uvs
            grad_texture,       # texture
            grad_shading_texture,  # shading_texture
            grad_scales,        # scales
            grad_rotations,     # rotations
            grad_cov3Ds_precomp,  # cov3Ds_precomp
            None,               # raster_settings
        )

        return grads


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    start_idx: int = 0
    end_idx: int = -1  # -1 means use P (all surfels are texture surfels)


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
        return visible

    def forward(self, means3D, means2D, texture_alpha, uvs, gradient_uvs, texture, shading_texture,
                shs=None, colors_precomp=None, scales=None, rotations=None, cov3D_precomp=None):
        """
        Rasterize 2DGS surfels with per-surfel texture alpha and global 2D planar RGB texture.
        
        Args:
            means3D: (N, 3) Gaussian centers
            means2D: (N, 3) screen-space means (for gradient hack)
            texture_alpha: (N, tex_size, tex_size) per-surfel alpha texture
            uvs: (N, 2) per-Gaussian UV center in [0, 1]
            gradient_uvs: (N, 6) per-Gaussian Jacobian (2x3 matrix, row-major)
            texture: (TR, TR, 3) global 2D texture
            shading_texture: (N, 3, tex_size, tex_size) per-surfel RGB shading texture
            shs: (N, K, 3) spherical harmonics coefficients (specular)
            colors_precomp: (N, 3) precomputed colors (alternative to SH)
            scales: (N, 2) 2D scales
            rotations: (N, 4) quaternions
            cov3D_precomp: precomputed transMat (N, 9) or empty
        
        Returns:
            color: (3, H, W)
            radii: (N,) integer radii
            depth: (8, H, W) auxiliary outputs (depth, alpha, normal, mid_depth, distortion, median_weight)
        """
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide exactly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or \
           ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([]).cuda()
        if colors_precomp is None:
            colors_precomp = torch.Tensor([]).cuda()

        if scales is None:
            scales = torch.Tensor([]).cuda()
        if rotations is None:
            rotations = torch.Tensor([]).cuda()
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([]).cuda()

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            texture_alpha,
            uvs,
            gradient_uvs,
            texture,
            shading_texture,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
        )
