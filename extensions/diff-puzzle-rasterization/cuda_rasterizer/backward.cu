/*
 * diff-puzzle-rasterization
 * Backward pass: 2DGS surfel geometry + global 2D planar texture.
 */

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Backward pass for conversion of spherical harmonics to RGB for each Gaussian.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;

	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;

	float dRGBdsh0 = SH_C0;
	dL_dsh[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		dL_dsh[1] = dRGBdsh1 * dL_dRGB;
		dL_dsh[2] = dRGBdsh2 * dL_dRGB;
		dL_dsh[3] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh[3];
		dRGBdy = -SH_C1 * sh[1];
		dRGBdz = SH_C1 * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			dL_dsh[4] = dRGBdsh4 * dL_dRGB;
			dL_dsh[5] = dRGBdsh5 * dL_dRGB;
			dL_dsh[6] = dRGBdsh6 * dL_dRGB;
			dL_dsh[7] = dRGBdsh7 * dL_dRGB;
			dL_dsh[8] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				dL_dsh[9] = dRGBdsh9 * dL_dRGB;
				dL_dsh[10] = dRGBdsh10 * dL_dRGB;
				dL_dsh[11] = dRGBdsh11 * dL_dRGB;
				dL_dsh[12] = dRGBdsh12 * dL_dRGB;
				dL_dsh[13] = dRGBdsh13 * dL_dRGB;
				dL_dsh[14] = dRGBdsh14 * dL_dRGB;
				dL_dsh[15] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
					SH_C3[1] * sh[10] * yz +
					SH_C3[2] * sh[11] * -2.f * xy +
					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh[14] * 2.f * xz +
					SH_C3[6] * sh[15] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
					SH_C3[1] * sh[10] * xz +
					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
					SH_C3[4] * sh[13] * -2.f * xy +
					SH_C3[5] * sh[14] * -2.f * yz +
					SH_C3[6] * sh[15] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh[10] * xy +
					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
					SH_C3[5] * sh[14] * (xx - yy));
			}
		}
	}

	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}


// Backward version of the rendering procedure.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float* __restrict__ bg_color,
	const float* __restrict__ texture_alpha,
	int tex_size,
	const float* __restrict__ uvs,
	const float* __restrict__ gradient_uvs,
	const float* __restrict__ texture,
	int texture_resolution,
	const float* __restrict__ shading_texture,
	const int start_idx,
	const int end_idx,
	const float2* __restrict__ points_xy_image,
	const float3* __restrict__ normal_array,
	const float* __restrict__ transMats,
	const float* __restrict__ colors,
	const float* __restrict__ depths,
	const float* __restrict__ world_Tu,
	const float* __restrict__ world_Tv,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	const float* __restrict__ dL_depths,
	float* __restrict__ dL_dtransMat,
	float3* __restrict__ dL_dmean2D,
	float* __restrict__ dL_dnormal3D,
	float* __restrict__ dL_dcolors,
	float* __restrict__ dL_dtexture_alpha,
	float* __restrict__ dL_duvs,
	float* __restrict__ dL_dgradient_uvs,
	float* __restrict__ dL_dtexture,
	float* __restrict__ dL_dshading_texture,
	float* __restrict__ dL_dworld_Tu,
	float* __restrict__ dL_dworld_Tv)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y, H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x + 0.5f, (float)pix.y + 0.5f };

	const bool inside = pix.x < W && pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float3 collected_normal[BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];

	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];

#if RENDER_AXUTILITY
	float dL_dreg;
	float dL_ddepth;
	float dL_daccum;
	float dL_dnormal2D[3];
	const int median_contributor = inside ? n_contrib[pix_id + H * W] : 0;
	float dL_dmedian_depth;
	float dL_dmax_dweight;

	if (inside) {
		dL_ddepth = dL_depths[DEPTH_OFFSET * H * W + pix_id];
		dL_daccum = dL_depths[ALPHA_OFFSET * H * W + pix_id];
		dL_dreg = dL_depths[DISTORTION_OFFSET * H * W + pix_id];
		for (int i = 0; i < 3; i++)
			dL_dnormal2D[i] = dL_depths[(NORMAL_OFFSET + i) * H * W + pix_id];
		dL_dmedian_depth = dL_depths[MIDDEPTH_OFFSET * H * W + pix_id];
		dL_dmax_dweight = dL_depths[MEDIAN_WEIGHT_OFFSET * H * W + pix_id];
	}

	float last_depth = 0;
	float last_normal[3] = { 0 };
	float accum_depth_rec = 0;
	float accum_alpha_rec = 0;
	float accum_normal_rec[3] = {0};
	const float final_D = inside ? final_Ts[pix_id + H * W] : 0;
	const float final_D2 = inside ? final_Ts[pix_id + 2 * H * W] : 0;
	const float final_A = 1 - T_final;
	float last_dL_dT = 0;
#endif

	if (inside) {
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };

	// Traverse all Gaussians (back to front)
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_normal[block.thread_rank()] = normal_array[coll_id];
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Recompute ray-splat intersection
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
			float rho3d = s.x * s.x + s.y * s.y;

			float c_d = (s.x * Tw.x + s.y * Tw.y) + Tw.z;
			if (c_d < NEAR_PLANE) continue;

			float3 nor = collected_normal[j];
			float normal[3] = {nor.x, nor.y, nor.z};

			const int global_id = collected_id[j];
			int texture_pixels = tex_size * tex_size;
			int alpha_texture_offset = global_id * texture_pixels;
			float sampled_alpha_array[1];
			biliniar_texture_sampler(sampled_alpha_array, s.x, s.y, texture_alpha + alpha_texture_offset, tex_size, 1);
			float sampled_alpha = sampled_alpha_array[0];

			float alpha = min(0.99f, sampled_alpha);
			if (alpha < 1.0f / 255.0f)
				continue;

			T = T / (1.f - alpha);
			const float dchannel_dcolor = alpha * T;

			// Recompute UV
			float3 wTu_val = {world_Tu[global_id * 3 + 0], world_Tu[global_id * 3 + 1], world_Tu[global_id * 3 + 2]};
			float3 wTv_val = {world_Tv[global_id * 3 + 0], world_Tv[global_id * 3 + 1], world_Tv[global_id * 3 + 2]};

			// Sample per-surfel shading_texture at this pixel's surfel-local coord
			int shading_texture_pixels = tex_size * tex_size;
			int shading_texture_offset = global_id * 3 * shading_texture_pixels;
			float sampled_shading_array[3];
			biliniar_texture_sampler(sampled_shading_array, s.x, s.y, shading_texture + shading_texture_offset, tex_size, 3);
			float3 sf = {sampled_shading_array[0], sampled_shading_array[1], sampled_shading_array[2]};

			float3 color;
			float dL_dalpha = 0.0f;
			float dL_dsx_from_uv = 0.0f;
			float dL_dsy_from_uv = 0.0f;

			// Branch: texture surfels vs non-texture surfels
			bool is_texture_surfel = (start_idx <= global_id && global_id < end_idx);

			if (is_texture_surfel) {
				// Texture surfel: recompute UV path
				float3 delta_xyz = {
					s.x * wTu_val.x + s.y * wTv_val.x,
					s.x * wTu_val.y + s.y * wTv_val.y,
					s.x * wTu_val.z + s.y * wTv_val.z
				};
				const float* J = gradient_uvs + global_id * 6;
				float2 delta_uv = Vec2x3(J, delta_xyz);
				float2 uv_center = {uvs[global_id * 2 + 0], uvs[global_id * 2 + 1]};
				float2 final_uv_unclamped = {uv_center.x + delta_uv.x, uv_center.y + delta_uv.y};
				float4 bounds = chart_bounds(uv_center, texture_resolution);
				float2 final_uv = {
					fminf(fmaxf(final_uv_unclamped.x, bounds.x), bounds.y),
					fminf(fmaxf(final_uv_unclamped.y, bounds.z), bounds.w)
				};

				// Recompute color for backward tracking
				float3 spec_rgb = {colors[global_id * C + 0], colors[global_id * C + 1], colors[global_id * C + 2]};
				int3 color_clamped;
				color = global_texture_fetch_forward(final_uv, texture, texture_resolution, sf, spec_rgb, color_clamped);

				// Propagate gradients to per-Gaussian colors
				float dL_dalpha_color = 0.0f;

				for (int ch = 0; ch < C; ch++)
				{
					float c_val;
					if (ch == 0) c_val = color.x;
					else if (ch == 1) c_val = color.y;
					else c_val = color.z;

					accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
					last_color[ch] = c_val;

					const float dL_dchannel = dL_dpixel[ch];
					dL_dalpha_color += (c_val - accum_rec[ch]) * dL_dchannel;
				}

				// Gradient of color w.r.t. texture and UV
				float3 grad_color = {
					dchannel_dcolor * dL_dpixel[0],
					dchannel_dcolor * dL_dpixel[1],
					dchannel_dcolor * dL_dpixel[2]
				};

				// Backward through global_texture_fetch
				float2 grad_uv = {0, 0};
				float3 grad_sampled_shading;
				global_texture_fetch_backward(
					global_id,
					final_uv, texture, texture_resolution,
					sf,
					color_clamped, {grad_color.x, grad_color.y, grad_color.z},
					grad_uv, dL_dtexture, (float3*)dL_dcolors, grad_sampled_shading);

				// Propagate per-pixel shading gradient to shading_texture
				float shading_grads[3] = {grad_sampled_shading.x, grad_sampled_shading.y, grad_sampled_shading.z};
				float2 DL_ds_shading_tex = backward_biliniar_texture_sampler(
					shading_grads, s.x, s.y,
					shading_texture + shading_texture_offset,
					dL_dshading_texture + shading_texture_offset,
					tex_size, 3);

				// Clamp backward: if UV was clamped, zero the gradient
				bool uv_x_clamped = (final_uv_unclamped.x < bounds.x || final_uv_unclamped.x > bounds.y);
				bool uv_y_clamped = (final_uv_unclamped.y < bounds.z || final_uv_unclamped.y > bounds.w);
				if (uv_x_clamped) grad_uv.x = 0.0f;
				if (uv_y_clamped) grad_uv.y = 0.0f;

				// Gradient to uv_center
				atomicAdd(&dL_duvs[global_id * 2 + 0], grad_uv.x);
				atomicAdd(&dL_duvs[global_id * 2 + 1], grad_uv.y);

				// Gradient to gradient_uvs (Jacobian J)
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 0], grad_uv.x * delta_xyz.x);
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 1], grad_uv.x * delta_xyz.y);
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 2], grad_uv.x * delta_xyz.z);
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 3], grad_uv.y * delta_xyz.x);
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 4], grad_uv.y * delta_xyz.y);
				atomicAdd(&dL_dgradient_uvs[global_id * 6 + 5], grad_uv.y * delta_xyz.z);

				// Gradient to delta_xyz (through Jacobian)
				float3 dL_ddelta_xyz = {
					J[0] * grad_uv.x + J[3] * grad_uv.y,
					J[1] * grad_uv.x + J[4] * grad_uv.y,
					J[2] * grad_uv.x + J[5] * grad_uv.y
				};

				// Gradient to world_Tu and world_Tv
				atomicAdd(&dL_dworld_Tu[global_id * 3 + 0], s.x * dL_ddelta_xyz.x);
				atomicAdd(&dL_dworld_Tu[global_id * 3 + 1], s.x * dL_ddelta_xyz.y);
				atomicAdd(&dL_dworld_Tu[global_id * 3 + 2], s.x * dL_ddelta_xyz.z);
				atomicAdd(&dL_dworld_Tv[global_id * 3 + 0], s.y * dL_ddelta_xyz.x);
				atomicAdd(&dL_dworld_Tv[global_id * 3 + 1], s.y * dL_ddelta_xyz.y);
				atomicAdd(&dL_dworld_Tv[global_id * 3 + 2], s.y * dL_ddelta_xyz.z);

				// Gradient to s from delta_xyz path
				dL_dsx_from_uv = dL_ddelta_xyz.x * wTu_val.x + dL_ddelta_xyz.y * wTu_val.y + dL_ddelta_xyz.z * wTu_val.z;
				dL_dsy_from_uv = dL_ddelta_xyz.x * wTv_val.x + dL_ddelta_xyz.y * wTv_val.y + dL_ddelta_xyz.z * wTv_val.z;

				// Add shading texture s-gradient
				dL_dsx_from_uv += DL_ds_shading_tex.x;
				dL_dsy_from_uv += DL_ds_shading_tex.y;

				dL_dalpha = dL_dalpha_color;
			} else {
				// Non-texture surfel: color = shading_texture_sample + spec_rgb
				float3 spec_rgb = {colors[global_id * C + 0], colors[global_id * C + 1], colors[global_id * C + 2]};
				float3 raw_color = {sf.x + spec_rgb.x, sf.y + spec_rgb.y, sf.z + spec_rgb.z};
				int3 nt_clamped = make_int3(raw_color.x < 0.0f, raw_color.y < 0.0f, raw_color.z < 0.0f);
				color = {max(raw_color.x, 0.0f), max(raw_color.y, 0.0f), max(raw_color.z, 0.0f)};

				// Propagate gradients to per-Gaussian colors
				float dL_dalpha_color = 0.0f;

				for (int ch = 0; ch < C; ch++)
				{
					float c_val;
					if (ch == 0) c_val = color.x;
					else if (ch == 1) c_val = color.y;
					else c_val = color.z;

					accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
					last_color[ch] = c_val;

					const float dL_dchannel = dL_dpixel[ch];
					dL_dalpha_color += (c_val - accum_rec[ch]) * dL_dchannel;
				}

				// Gradient of color w.r.t. shading and spec_rgb
				// color = clamp(sf + spec_rgb, 0)
				float3 grad_color = {
					dchannel_dcolor * dL_dpixel[0],
					dchannel_dcolor * dL_dpixel[1],
					dchannel_dcolor * dL_dpixel[2]
				};

				// dL/d(spec_rgb) = dL/d(color) * (1 - clamped)
				float3 dL_dRGB = {
					grad_color.x * (1 - nt_clamped.x),
					grad_color.y * (1 - nt_clamped.y),
					grad_color.z * (1 - nt_clamped.z)
				};
				atomicAdd(&((float3*)dL_dcolors)[global_id].x, dL_dRGB.x);
				atomicAdd(&((float3*)dL_dcolors)[global_id].y, dL_dRGB.y);
				atomicAdd(&((float3*)dL_dcolors)[global_id].z, dL_dRGB.z);

				// dL/d(sf) = dL/d(color) * (1 - clamped) = same as dL_dRGB
				float shading_grads[3] = {dL_dRGB.x, dL_dRGB.y, dL_dRGB.z};
				float2 DL_ds_shading_tex = backward_biliniar_texture_sampler(
					shading_grads, s.x, s.y,
					shading_texture + shading_texture_offset,
					dL_dshading_texture + shading_texture_offset,
					tex_size, 3);

				dL_dsx_from_uv = DL_ds_shading_tex.x;
				dL_dsy_from_uv = DL_ds_shading_tex.y;

				dL_dalpha = dL_dalpha_color;
			}

			float dL_dz = 0.0f;
			float dL_dweight = 0;
#if RENDER_AXUTILITY
			float m_d = (FAR_PLANE * c_d - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d);
			float dmd_dd = (FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d * c_d);
			if (contributor == median_contributor - 1) {
				dL_dz += dL_dmedian_depth;
				dL_dweight += dL_dmax_dweight;
			}
#if DETACH_WEIGHT
			dL_dweight += 0;
#else
			dL_dweight += (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;
#endif
			dL_dalpha += dL_dweight - last_dL_dT;
			last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
			float dL_dmd = 2.0f * (T * alpha) * (m_d * final_A - final_D) * dL_dreg;
			dL_dz += dL_dmd * dmd_dd;

			accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
			last_depth = c_d;
			dL_dalpha += (c_d - accum_depth_rec) * dL_ddepth;
			accum_alpha_rec = last_alpha * 1.0 + (1.f - last_alpha) * accum_alpha_rec;
			dL_dalpha += (1 - accum_alpha_rec) * dL_daccum;

			for (int ch = 0; ch < 3; ch++) {
				accum_normal_rec[ch] = last_alpha * last_normal[ch] + (1.f - last_alpha) * accum_normal_rec[ch];
				last_normal[ch] = normal[ch];
				dL_dalpha += (normal[ch] - accum_normal_rec[ch]) * dL_dnormal2D[ch];
				atomicAdd((&dL_dnormal3D[global_id * 3 + ch]), alpha * T * dL_dnormal2D[ch]);
			}
#endif

			dL_dalpha *= T;
			last_alpha = alpha;

			float bg_dot_dpixel = 0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;

#if RENDER_AXUTILITY
			dL_dz += alpha * T * dL_ddepth;
#endif

			// Gradient of alpha w.r.t. per-surfel texture_alpha
			// alpha = min(0.99, sampled_alpha) where sampled_alpha = bilinear(texture_alpha[id], s)
			// Propagate dL_dalpha to texture_alpha via backward_biliniar_texture_sampler
			float alpha_grads[1] = {dL_dalpha};
			float2 DL_ds_alpha = backward_biliniar_texture_sampler(
				alpha_grads, s.x, s.y,
				texture_alpha + alpha_texture_offset,
				dL_dtexture_alpha + alpha_texture_offset,
				tex_size, 1);

			float dL_dsx = DL_ds_alpha.x + dL_dsx_from_uv;
			float dL_dsy = DL_ds_alpha.y + dL_dsy_from_uv;

			// Combine all s gradients
			float2 dL_ds = {dL_dsx + dL_dz * Tw.x, dL_dsy + dL_dz * Tw.y};

			// Gradient to transMat through s
			float dsx_pz = dL_ds.x / p.z;
			float dsy_pz = dL_ds.y / p.z;
			float3 dL_dp = {dsx_pz, dsy_pz, -(dsx_pz * s.x + dsy_pz * s.y)};
			float3 dL_dk = crossProduct(l, dL_dp);
			float3 dL_dl = crossProduct(dL_dp, k);

			float3 dL_dTu = {-dL_dk.x, -dL_dk.y, -dL_dk.z};
			float3 dL_dTv = {-dL_dl.x, -dL_dl.y, -dL_dl.z};
			float3 dz_dTw = {s.x, s.y, 1.0};
			float3 dL_dTw = {
				pixf.x * dL_dk.x + pixf.y * dL_dl.x + dL_dz * dz_dTw.x,
				pixf.x * dL_dk.y + pixf.y * dL_dl.y + dL_dz * dz_dTw.y,
				pixf.x * dL_dk.z + pixf.y * dL_dl.z + dL_dz * dz_dTw.z};

			atomicAdd(&dL_dtransMat[global_id * 9 + 0], dL_dTu.x);
			atomicAdd(&dL_dtransMat[global_id * 9 + 1], dL_dTu.y);
			atomicAdd(&dL_dtransMat[global_id * 9 + 2], dL_dTu.z);
			atomicAdd(&dL_dtransMat[global_id * 9 + 3], dL_dTv.x);
			atomicAdd(&dL_dtransMat[global_id * 9 + 4], dL_dTv.y);
			atomicAdd(&dL_dtransMat[global_id * 9 + 5], dL_dTv.z);
			atomicAdd(&dL_dtransMat[global_id * 9 + 6], dL_dTw.x);
			atomicAdd(&dL_dtransMat[global_id * 9 + 7], dL_dTw.y);
			atomicAdd(&dL_dtransMat[global_id * 9 + 8], dL_dTw.z);
		}
	}
}

inline __device__ void computeTransMat(
	const glm::vec3 & p_world,
	const glm::vec4 & quat,
	const glm::vec2 & scale,
	const float* viewmat,
	const float4 & intrins,
	float tan_fovx,
	float tan_fovy,
	const float* transMat,
	const float* dL_dtransMat,
	const float* dL_dnormal3D,
	glm::vec3 & dL_dmean3D,
	glm::vec2 & dL_dscale,
	glm::vec4 & dL_drot,
	const float* dL_dworld_Tu_ptr,
	const float* dL_dworld_Tv_ptr
) {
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

	glm::mat3 S = scale_to_mat({scale.x, scale.y, 1.0f}, 1.0f);
	glm::mat3 R = quat_to_rotmat(quat);
	glm::mat3 RS = R * S;
	glm::vec3 p_view = W * p_world + cam_pos;
	glm::mat3 M = glm::mat3(W * RS[0], W * RS[1], p_view);

	glm::mat4x3 dL_dT = glm::mat4x3(
		dL_dtransMat[0], dL_dtransMat[1], dL_dtransMat[2],
		dL_dtransMat[3], dL_dtransMat[4], dL_dtransMat[5],
		dL_dtransMat[6], dL_dtransMat[7], dL_dtransMat[8],
		0.0, 0.0, 0.0
	);

	glm::mat3x4 dL_dM_aug = glm::transpose(P) * glm::transpose(dL_dT);
	glm::mat3 dL_dM = glm::mat3(
		glm::vec3(dL_dM_aug[0]),
		glm::vec3(dL_dM_aug[1]),
		glm::vec3(dL_dM_aug[2])
	);

	glm::mat3 W_t = glm::transpose(W);
	glm::mat3 dL_dRS = W_t * dL_dM;
	glm::vec3 dL_dRS0 = dL_dRS[0];
	glm::vec3 dL_dRS1 = dL_dRS[1];
	glm::vec3 dL_dpw = dL_dRS[2];
	glm::vec3 dL_dtn = W_t * glm::vec3(dL_dnormal3D[0], dL_dnormal3D[1], dL_dnormal3D[2]);

#if DUAL_VISIABLE
	glm::vec3 tn = W * R[2];
	float cos = glm::dot(-tn, M[2]);
	float multiplier = cos > 0 ? 1 : -1;
	dL_dtn *= multiplier;
#endif

	// Also add gradients from world_Tu and world_Tv
	// world_Tu = R[:,0] * scale_x => dL/dR[:,0] += dL/dwTu * scale_x, dL/dscale_x += dot(dL/dwTu, R[:,0])
	// world_Tv = R[:,1] * scale_y => similar
	glm::vec3 dL_dwTu = glm::vec3(dL_dworld_Tu_ptr[0], dL_dworld_Tu_ptr[1], dL_dworld_Tu_ptr[2]);
	glm::vec3 dL_dwTv = glm::vec3(dL_dworld_Tv_ptr[0], dL_dworld_Tv_ptr[1], dL_dworld_Tv_ptr[2]);

	// Gradient contribution to R from world axes
	// dL/dR[:,0] from transMat path: dL_dRS0 / scale_x (already scaled)
	// dL/dR[:,0] from world_Tu path: dL_dwTu * scale_x
	// Combined: dL_dRS0 already contains scale_x factor from transMat path
	// For the rotation gradient, we need:
	glm::mat3 dL_dR = glm::mat3(
		dL_dRS0 * glm::vec3(scale.x) + dL_dwTu * glm::vec3(scale.x),
		dL_dRS1 * glm::vec3(scale.y) + dL_dwTv * glm::vec3(scale.y),
		dL_dtn
	);

	dL_drot = quat_to_rotmat_vjp(quat, dL_dR);
	dL_dscale = glm::vec2(
		(float)glm::dot(dL_dRS0, R[0]) + (float)glm::dot(dL_dwTu, R[0]),
		(float)glm::dot(dL_dRS1, R[1]) + (float)glm::dot(dL_dwTv, R[1])
	);

	dL_dmean3D = dL_dpw;
}


template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means3D,
	const float* transMats,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec2* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x,
	const float focal_y,
	const float tan_fovx,
	const float tan_fovy,
	const glm::vec3* campos,
	const float* dL_dtransMats,
	const float* dL_dnormal3Ds,
	float* dL_dcolors,
	float* dL_dshs,
	glm::vec3* dL_dmean3Ds,
	glm::vec2* dL_dscales,
	glm::vec4* dL_drots,
	const float* dL_dworld_Tu,
	const float* dL_dworld_Tv)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	const float* transMat = &(transMats[9 * idx]);
	const float* dL_dtransMat = &(dL_dtransMats[9 * idx]);
	const float* dL_dnormal3D = &(dL_dnormal3Ds[3 * idx]);
	const float* dL_dwTu_ptr = &(dL_dworld_Tu[3 * idx]);
	const float* dL_dwTv_ptr = &(dL_dworld_Tv[3 * idx]);

	glm::vec3 p_world = glm::vec3(means3D[idx].x, means3D[idx].y, means3D[idx].z);
	float4 intrins = {focal_x, focal_y, focal_x * tan_fovx, focal_y * tan_fovy};

	glm::vec3 dL_dmean3D;
	glm::vec2 dL_dscale;
	glm::vec4 dL_drot;
	computeTransMat(
		p_world,
		rotations[idx],
		scales[idx],
		viewmatrix,
		intrins,
		tan_fovx,
		tan_fovy,
		transMat,
		dL_dtransMat,
		dL_dnormal3D,
		dL_dmean3D,
		dL_dscale,
		dL_drot,
		dL_dwTu_ptr,
		dL_dwTv_ptr
	);

	dL_dmean3Ds[idx] = dL_dmean3D;
	dL_dscales[idx] = dL_dscale;
	dL_drots[idx] = dL_drot;

	if (shs)
		computeColorFromSH(idx, D, M, (glm::vec3*)means3D, *campos, shs, clamped, (glm::vec3*)dL_dcolors, (glm::vec3*)dL_dmean3Ds, (glm::vec3*)dL_dshs);
}

__global__ void computeAABB(int P,
	const int* radii,
	const float W, const float H,
	const float* transMats,
	float3* dL_dmean2Ds,
	float* dL_dtransMats) {

	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	const float* transMat = transMats + 9 * idx;
	const float3 dL_dmean2D = dL_dmean2Ds[idx];
	glm::mat4x3 T = glm::mat4x3(
		transMat[0], transMat[1], transMat[2],
		transMat[3], transMat[4], transMat[5],
		transMat[6], transMat[7], transMat[8],
		transMat[6], transMat[7], transMat[8]
	);

	float d = glm::dot(glm::vec3(1.0, 1.0, -1.0), T[3] * T[3]);
	glm::vec3 f = glm::vec3(1.0, 1.0, -1.0) * (1.0f / d);

	glm::vec3 p = glm::vec3(
		glm::dot(f, T[0] * T[3]),
		glm::dot(f, T[1] * T[3]),
		glm::dot(f, T[2] * T[3]));

	glm::vec3 dL_dT0 = dL_dmean2D.x * f * T[3];
	glm::vec3 dL_dT1 = dL_dmean2D.y * f * T[3];
	glm::vec3 dL_dT3 = dL_dmean2D.x * f * T[0] + dL_dmean2D.y * f * T[1];
	glm::vec3 dL_df = (dL_dmean2D.x * T[0] * T[3]) + (dL_dmean2D.y * T[1] * T[3]);
	float dL_dd = glm::dot(dL_df, f) * (-1.0 / d);
	glm::vec3 dd_dT3 = glm::vec3(1.0, 1.0, -1.0) * T[3] * 2.0f;
	dL_dT3 += dL_dd * dd_dT3;
	dL_dtransMats[9 * idx + 0] += dL_dT0.x;
	dL_dtransMats[9 * idx + 1] += dL_dT0.y;
	dL_dtransMats[9 * idx + 2] += dL_dT0.z;
	dL_dtransMats[9 * idx + 3] += dL_dT1.x;
	dL_dtransMats[9 * idx + 4] += dL_dT1.y;
	dL_dtransMats[9 * idx + 5] += dL_dT1.z;
	dL_dtransMats[9 * idx + 6] += dL_dT3.x;
	dL_dtransMats[9 * idx + 7] += dL_dT3.y;
	dL_dtransMats[9 * idx + 8] += dL_dT3.z;

	float z = transMat[8];
	dL_dmean2Ds[idx].x = dL_dtransMats[9 * idx + 2] * z * W;
	dL_dmean2Ds[idx].y = dL_dtransMats[9 * idx + 5] * z * H;
}


void BACKWARD::preprocess(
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
	float* dL_dworld_Tv)
{
	float W_val = focal_x * tan_fovx;
	float H_val = focal_y * tan_fovy;
	computeAABB << <(P + 255) / 256, 256 >> >(
		P,
		radii,
		W_val, H_val,
		transMats,
		dL_dmean2Ds,
		dL_dtransMats);

	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		(float3*)means3D,
		transMats,
		radii,
		shs,
		clamped,
		(glm::vec2*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		viewmatrix,
		projmatrix,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		campos,
		dL_dtransMats,
		dL_dnormal3Ds,
		dL_dcolors,
		dL_dshs,
		dL_dmean3Ds,
		dL_dscales,
		dL_drots,
		dL_dworld_Tu,
		dL_dworld_Tv
	);
}

void BACKWARD::render(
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
	float* dL_dworld_Tv)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		bg_color,
		texture_alpha,
		tex_size,
		uvs,
		gradient_uvs,
		texture,
		texture_resolution,
		shading_texture,
		start_idx,
		end_idx,
		means2D,
		normal_array,
		transMats,
		colors,
		depths,
		world_Tu,
		world_Tv,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_depths,
		dL_dtransMat,
		dL_dmean2D,
		dL_dnormal3D,
		dL_dcolors,
		dL_dtexture_alpha,
		dL_duvs,
		dL_dgradient_uvs,
		dL_dtexture,
		dL_dshading_texture,
		dL_dworld_Tu,
		dL_dworld_Tv);
}
