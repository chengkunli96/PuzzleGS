/*
 * diff-puzzle-rasterization
 * Backward pass header.
 */

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace BACKWARD
{
	void render(
		const dim3 grid, const dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		float focal_x, float focal_y,
		const float* bg_color,
		const float* texture_alpha,
		int tex_size,
		const float* uvs,
		const float* gradient_uvs,
		const float* texture,
		int texture_resolution,
		const float* shading_texture,
		const int start_idx,
		const int end_idx,
		const float2* means2D,
		const float3* normal_array,
		const float* colors,
		const float* transMats,
		const float* depths,
		const float* world_Tu,
		const float* world_Tv,
		const float* final_Ts,
		const uint32_t* n_contrib,
		const float* dL_dpixels,
		const float* dL_depths,
		float* dL_dtransMat,
		float3* dL_dmean2D,
		float* dL_dnormal3D,
		float* dL_dcolors,
		float* dL_dtexture_alpha,
		float* dL_duvs,
		float* dL_dgradient_uvs,
		float* dL_dtexture,
		float* dL_dshading_texture,
		float* dL_dworld_Tu,
		float* dL_dworld_Tv);

	void preprocess(
		int P, int D, int M,
		const float3* means3D,
		const int* radii,
		const float* shs,
		const bool* clamped,
		const glm::vec2* scales,
		const glm::vec4* rotations,
		const float scale_modifier,
		const float* transMats,
		const float* viewmatrix,
		const float* projmatrix,
		const float focal_x, const float focal_y,
		const float tan_fovx, const float tan_fovy,
		const glm::vec3* campos,
		float3* dL_dmean2Ds,
		const float* dL_dnormal3Ds,
		float* dL_dtransMats,
		float* dL_dcolors,
		float* dL_dshs,
		glm::vec3* dL_dmean3Ds,
		glm::vec2* dL_dscales,
		glm::vec4* dL_drots,
		float* dL_dworld_Tu,
		float* dL_dworld_Tv);
}

#endif
