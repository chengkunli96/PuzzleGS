/*
 * diff-puzzle-rasterization
 * Combines BBSplat 2DGS surfel geometry with a global 2D planar texture.
 */

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
		const float* orig_points,
		const glm::vec2* scales,
		const float scale_modifier,
		const glm::vec4* rotations,
		const float* shs,
		bool* clamped,
		const float* transMat_precomp,
		const float* colors_precomp,
		const float* viewmatrix,
		const float* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		int* radii,
		float2* rects,
		float2* points_xy_image,
		float* depths,
		float* transMats,
		float* rgb,
		float3* normal_array,
		float* world_Tu,
		float* world_Tv,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		float focal_x, float focal_y,
		const float2* points_xy_image,
		const float* features,
		const float* texture_alpha,
		int tex_size,
		const float* uvs,
		const float* gradient_uvs,
		const float* texture,
		int texture_resolution,
		const float* shading_texture,
		const int start_idx,
		const int end_idx,
		const float* transMats,
		const float* depths,
		const float3* normal_array,
		const float* world_Tu,
		const float* world_Tv,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		float* out_color,
		float* out_others);
		
	void duplicate(
		int P,
		const float2 *means2D,
		const float* depths,
		const uint32_t* offsets,
		const int* radii,
		const float2* rects,
		uint64_t* gaussian_keys_unsorted,
		uint32_t* gaussian_values_unsorted,
		dim3 grid);
}


#endif
