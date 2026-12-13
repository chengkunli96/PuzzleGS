/*
 * diff-puzzle-rasterization
 * Forward pass: 2DGS surfel geometry + global 2D planar texture.
 */

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	// Do NOT add +0.5 here because global_texture_fetch already adds it.
	// SH is used as specular/residual only.
	// The DC (0th order) SH_C0 * sh[0] serves as per-Gaussian color bias.
	// result += 0.5f;  // REMOVED: double +0.5 bug fix

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Compute a 2D-to-2D mapping matrix from a tangent plane into an image plane
// given a 2D Gaussian parameters. Also compute world-space surfel axes.
__device__ bool computeTransMat(
	const glm::vec3 &p_world,
	const glm::vec4 &quat,
	const glm::vec2 &scale,
	const float *viewmat,
	const float4 &intrins,
	float tan_fovx, float tan_fovy,
	float* transMat,
	float3 &normal,
	float3 &wTu,   // world-space Tu axis (R[:,0] * scale_x)
	float3 &wTv)   // world-space Tv axis (R[:,1] * scale_y)
{
	const glm::mat3 W = glm::mat3(
		viewmat[0],viewmat[1],viewmat[2],
		viewmat[4],viewmat[5],viewmat[6],
		viewmat[8],viewmat[9],viewmat[10]
	);
	const glm::vec3 cam_pos = glm::vec3(viewmat[12], viewmat[13], viewmat[14]);
	const glm::mat4 P = glm::mat4(
		intrins.x, 0.0, 0.0, 0.0,
		0.0, intrins.y, 0.0, 0.0,
		intrins.z, intrins.w, 1.0, 1.0,
		0.0, 0.0, 0.0, 0.0
	);

	glm::vec3 p_view = W * p_world + cam_pos;
	glm::mat3 R = quat_to_rotmat(quat) * scale_to_mat({scale.x, scale.y, 1.0f}, 1.0f);
	glm::mat3 M = glm::mat3(W * R[0], W * R[1], p_view);
	glm::vec3 tn = W * R[2];
	float cos = glm::dot(-tn, p_view);

#if BACKFACE_CULL
	if (cos == 0.0f) return false;
#endif

#if RENDER_AXUTILITY and DUAL_VISIABLE
	float multiplier = cos > 0 ? 1 : -1;
	tn *= multiplier;
#endif

	glm::mat4x3 T = glm::transpose(P * glm::mat3x4(
		glm::vec4(M[0], 0.0),
		glm::vec4(M[1], 0.0),
		glm::vec4(M[2], 1.0)
	));

	transMat[0] = T[0].x; transMat[1] = T[0].y; transMat[2] = T[0].z;
	transMat[3] = T[1].x; transMat[4] = T[1].y; transMat[5] = T[1].z;
	transMat[6] = T[2].x; transMat[7] = T[2].y; transMat[8] = T[2].z;
	normal = {tn.x, tn.y, tn.z};

	// Store world-space surfel axes for UV Jacobian computation
	// R[0] * scale_x and R[1] * scale_y (the actual columns of RS in world space)
	glm::mat3 R_pure = quat_to_rotmat(quat);
	wTu = {R_pure[0].x * scale.x, R_pure[0].y * scale.x, R_pure[0].z * scale.x};
	wTv = {R_pure[1].x * scale.y, R_pure[1].y * scale.y, R_pure[1].z * scale.y};

	return true;
}

// Computing the bounding box of the 2D Gaussian and its center
__device__ bool computeAABB(const float *transMat, float2 & center, float2 & extent) {
	glm::mat4x3 T = glm::mat4x3(
		transMat[0], transMat[1], transMat[2],
		transMat[3], transMat[4], transMat[5],
		transMat[6], transMat[7], transMat[8],
		transMat[6], transMat[7], transMat[8]
	);

	float d = glm::dot(glm::vec3(1.0, 1.0, -1.0), T[3] * T[3]);
	if (d == 0.0f) return false;

	glm::vec3 f = glm::vec3(1.0, 1.0, -1.0) * (1.0f / d);
	glm::vec3 p = glm::vec3(
		glm::dot(f, T[0] * T[3]),
		glm::dot(f, T[1] * T[3]),
		glm::dot(f, T[2] * T[3]));

	glm::vec3 h0 = p * p -
		glm::vec3(
			glm::dot(f, T[0] * T[0]),
			glm::dot(f, T[1] * T[1]),
			glm::dot(f, T[2] * T[2])
		);

	glm::vec3 h = sqrt(max(glm::vec3(0.0), h0)) + glm::vec3(0.0, 0.0, 1e-2);
	center = {p.x, p.y};
	extent = {h.x, h.y};
	return true;
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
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
	const float tan_fovx, const float tan_fovy,
	const float focal_x, const float focal_y,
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
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	radii[idx] = 0;
	tiles_touched[idx] = 0;

	glm::vec3 p_world = glm::vec3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	float4 intrins = {focal_x, focal_y, float(W)/2.0, float(H)/2.0};
	glm::vec2 scale = scales[idx];
	glm::vec4 quat = rotations[idx];

	const float* transMat;
	bool ok;
	float3 normal;
	float3 wTu_val, wTv_val;
	if (transMat_precomp != nullptr)
	{
		transMat = transMat_precomp + idx * 9;
		// Still need to compute world-space axes
		glm::mat3 R_pure = quat_to_rotmat(quat);
		wTu_val = {R_pure[0].x * scale.x, R_pure[0].y * scale.x, R_pure[0].z * scale.x};
		wTv_val = {R_pure[1].x * scale.y, R_pure[1].y * scale.y, R_pure[1].z * scale.y};
		// Compute normal
		const glm::mat3 W_mat = glm::mat3(
			viewmatrix[0],viewmatrix[1],viewmatrix[2],
			viewmatrix[4],viewmatrix[5],viewmatrix[6],
			viewmatrix[8],viewmatrix[9],viewmatrix[10]
		);
		glm::vec3 tn = W_mat * R_pure[2];
		float cos_val = glm::dot(-tn, glm::vec3(p_view.x, p_view.y, p_view.z));
#if DUAL_VISIABLE
		float multiplier = cos_val > 0 ? 1 : -1;
		tn *= multiplier;
#endif
		normal = {tn.x, tn.y, tn.z};
	}
	else
	{
		ok = computeTransMat(p_world, quat, scale, viewmatrix, intrins, tan_fovx, tan_fovy,
			transMats + idx * 9, normal, wTu_val, wTv_val);
		if (!ok) return;
		transMat = transMats + idx * 9;
	}

	// Compute center and extent
	float2 center;
	float2 extent;
	ok = computeAABB(transMat, center, extent);
	if (!ok) return;

	float truncated_R = 3.f;
	float radius = ceil(truncated_R * max(max(extent.x, extent.y), FilterSize));

	uint2 rect_min, rect_max;
	getRectOld(center, radius, rect_min, rect_max, grid);

	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// Compute SH colors (used as specular/view-dependent residual)
	if (colors_precomp == nullptr) {
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	depths[idx] = p_view.z;
	rects[idx] = extent;
	radii[idx] = (int)radius;
	points_xy_image[idx] = center;
	normal_array[idx] = normal;
	// Store world-space surfel axes
	world_Tu[idx * 3 + 0] = wTu_val.x;
	world_Tu[idx * 3 + 1] = wTu_val.y;
	world_Tu[idx * 3 + 2] = wTu_val.z;
	world_Tv[idx * 3 + 0] = wTv_val.x;
	world_Tv[idx * 3 + 1] = wTv_val.y;
	world_Tv[idx * 3 + 2] = wTv_val.z;
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method.
// For each pixel, ray-splat intersection gives surfel-local coords s=(s.x, s.y).
// For texture surfels (start_idx <= g_idx < end_idx):
//   delta_xyz = s.x * world_Tu + s.y * world_Tv
//   delta_uv = J * delta_xyz, final UV = uv_center + delta_uv
//   Color = sampled_shading * tex(uv) + spec_rgb
// For non-texture surfels:
//   Color = sampled_shading + spec_rgb  (shading_texture acts as per-surfel color texture)
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ texture_alpha,
	int tex_size,
	const float* __restrict__ uvs,
	const float* __restrict__ gradient_uvs,
	const float* __restrict__ texture,
	int texture_resolution,
	const float* __restrict__ shading_texture,
	const int start_idx,
	const int end_idx,
	const float* __restrict__ transMats,
	const float* __restrict__ depths,
	const float3* __restrict__ normal_array,
	const float* __restrict__ world_Tu,
	const float* __restrict__ world_Tv,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_others)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y, H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x + 0.5f, (float)pix.y + 0.5f };

	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float3 collected_normal[BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];

	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

#if RENDER_AXUTILITY
	float D_val = { 0 };
	float N[3] = {0};
	float dist1 = {0};
	float dist2 = {0};
	float distortion = {0};
	float median_depth = {100};
	float median_weight = {0};
	float median_contributor = {-1};
#endif

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_normal[block.thread_rank()] = normal_array[coll_id];
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			contributor++;

			// Ray-splat intersection (2DGS)
			float3 Tu = collected_Tu[j];
			float3 Tv = collected_Tv[j];
			float3 Tw = collected_Tw[j];
			float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
			float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
			float3 p = crossProduct(k, l);
#if BACKFACE_CULL
			if (p.z == 0.0) continue;
#endif
			float2 s = {p.x / p.z, p.y / p.z};
			float rho3d = (s.x * s.x + s.y * s.y);

			float depth = (s.x * Tw.x + s.y * Tw.y) + Tw.z;
			if (depth < NEAR_PLANE) continue;

			float3 nor = collected_normal[j];
			float normal[3] = {nor.x, nor.y, nor.z};

			// Compute alpha from per-surfel texture_alpha via bilinear sampling
			int global_id = collected_id[j];
			int texture_pixels = tex_size * tex_size;
			int texture_offset = global_id * texture_pixels;
			float sampled_alpha_array[1];
			biliniar_texture_sampler(sampled_alpha_array, s.x, s.y, texture_alpha + texture_offset, tex_size, 1);
			float sampled_alpha = sampled_alpha_array[0];

			float alpha = min(0.99f, sampled_alpha);
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Compute per-pixel UV from Jacobian mapping
			// delta_xyz (in world space) = s.x * world_Tu + s.y * world_Tv
			float3 wTu_val = {world_Tu[global_id * 3 + 0], world_Tu[global_id * 3 + 1], world_Tu[global_id * 3 + 2]};
			float3 wTv_val = {world_Tv[global_id * 3 + 0], world_Tv[global_id * 3 + 1], world_Tv[global_id * 3 + 2]};

			// Sample per-surfel shading texture (3 channels) at pixel position
			int shading_texture_pixels = tex_size * tex_size;
			int shading_texture_offset = global_id * 3 * shading_texture_pixels;
			float sampled_shading_array[3];
			biliniar_texture_sampler(sampled_shading_array, s.x, s.y, shading_texture + shading_texture_offset, tex_size, 3);
			float3 sf = {sampled_shading_array[0], sampled_shading_array[1], sampled_shading_array[2]};

			float3 color;
			// Branch: texture surfels vs non-texture surfels
			if (start_idx <= global_id && global_id < end_idx) {
				// Texture surfel: color = shading * tex(uv) + spec_rgb
				float3 delta_xyz = {
					s.x * wTu_val.x + s.y * wTv_val.x,
					s.x * wTu_val.y + s.y * wTv_val.y,
					s.x * wTu_val.z + s.y * wTv_val.z
				};

				// Apply Jacobian: delta_uv = J * delta_xyz (J is 2x3)
				const float* J = gradient_uvs + global_id * 6;
				float2 delta_uv = Vec2x3(J, delta_xyz);

				// Final UV = uv_center + delta_uv, clamped to [0, 1]
				float2 uv_center = {uvs[global_id * 2 + 0], uvs[global_id * 2 + 1]};
				float4 bounds = chart_bounds(uv_center, texture_resolution);
				float2 final_uv = {
					fminf(fmaxf(uv_center.x + delta_uv.x, bounds.x), bounds.y),
					fminf(fmaxf(uv_center.y + delta_uv.y, bounds.z), bounds.w)
				};

				// Fetch color from global texture + SH features as specular
				float3 spec_rgb = {features[global_id * CHANNELS + 0], features[global_id * CHANNELS + 1], features[global_id * CHANNELS + 2]};
				color = global_texture_fetch(final_uv, texture, texture_resolution, sf, spec_rgb);
			} else {
				// Non-texture surfel: color = shading_texture_sample + spec_rgb
				// shading_texture acts as per-surfel color texture directly
				float3 spec_rgb = {features[global_id * CHANNELS + 0], features[global_id * CHANNELS + 1], features[global_id * CHANNELS + 2]};
				color = {
					max(sf.x + spec_rgb.x, 0.0f),
					max(sf.y + spec_rgb.y, 0.0f),
					max(sf.z + spec_rgb.z, 0.0f)
				};
			}

#if RENDER_AXUTILITY
			float A = 1 - T;
			float mapped_depth = (FAR_PLANE * depth - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * depth);
			float error = mapped_depth * mapped_depth * A + dist2 - 2 * mapped_depth * dist1;
			distortion += error * alpha * T;

			if (T > 0.5 && alpha > 0.05) {
				median_depth = depth;
				median_weight = alpha * T;
				median_contributor = contributor;
			}
			for (int ch = 0; ch < 3; ch++) N[ch] += normal[ch] * alpha * T;
			D_val += depth * alpha * T;
			dist1 += mapped_depth * alpha * T;
			dist2 += mapped_depth * mapped_depth * alpha * T;
#endif

			// Accumulate color with alpha blending
			C[0] += color.x * alpha * T;
			C[1] += color.y * alpha * T;
			C[2] += color.z * alpha * T;

			T = test_T;
			last_contributor = contributor;
		}
	}

	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];

#if RENDER_AXUTILITY
		n_contrib[pix_id + H * W] = median_contributor;
		final_T[pix_id + H * W] = dist1;
		final_T[pix_id + 2 * H * W] = dist2;
		out_others[pix_id + DEPTH_OFFSET * H * W] = D_val;
		out_others[pix_id + ALPHA_OFFSET * H * W] = 1 - T;
		for (int ch = 0; ch < 3; ch++) out_others[pix_id + (NORMAL_OFFSET+ch) * H * W] = N[ch];
		out_others[pix_id + MIDDEPTH_OFFSET * H * W] = median_depth;
		out_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;
		out_others[pix_id + MEDIAN_WEIGHT_OFFSET * H * W] = median_weight;
#endif
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* means2D,
	const float* colors,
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
	float* out_others)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		means2D,
		colors,
		texture_alpha,
		tex_size,
		uvs,
		gradient_uvs,
		texture,
		texture_resolution,
		shading_texture,
		start_idx,
		end_idx,
		transMats,
		depths,
		normal_array,
		world_Tu,
		world_Tv,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_others);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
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
	const int W, const int H,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy,
	int* radii,
	float2* rects,
	float2* means2D,
	float* depths,
	float* transMats,
	float* rgb,
	float3* normal_array,
	float* world_Tu,
	float* world_Tv,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		shs,
		clamped,
		transMat_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		rects,
		means2D,
		depths,
		transMats,
		rgb,
		normal_array,
		world_Tu,
		world_Tv,
		grid,
		tiles_touched,
		prefiltered
	);
}

// Generates one key/value pair for all Gaussian / tile overlaps.
__global__ void duplicateWithKeys(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	float2* rects,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	if (radii[idx] > 0)
	{
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;
		getRectOld(points_xy[idx], radii[idx], rect_min, rect_max, grid);

		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

void FORWARD::duplicate(
	int P,
	const float2* means2D,
	const float* depths,
	const uint32_t* offsets,
	const int* radii,
	const float2* rects,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	dim3 grid)
{
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P,
		means2D,
		depths,
		offsets,
		gaussian_keys_unsorted,
		gaussian_values_unsorted,
		(int*)radii,
		(float2*)rects,
		grid
	);
}
