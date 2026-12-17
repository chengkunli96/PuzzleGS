/*
 * diff-puzzle-rasterization
 * Combines BBSplat 2DGS surfel geometry with a global 2D planar texture.
 * Based on diff-bbsplat-rasterization and diff-gauss-hybrid-tex.
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"
#include <glm/glm.hpp>

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)
#define FilterSize 0.7071067811865476
#define FilterInvSquare 1/(FilterSize*FilterSize)

#define RENDER_AXUTILITY 1
#define DEPTH_OFFSET 0
#define ALPHA_OFFSET 1
#define NORMAL_OFFSET 2 
#define MIDDEPTH_OFFSET 5
#define DISTORTION_OFFSET 6
#define MEDIAN_WEIGHT_OFFSET 7
#define OUTPUT_CHANNELS 8

// distortion helper macros
#define BACKFACE_CULL 1
#define DUAL_VISIABLE 1
#define NEAR_PLANE 0.2
#define FAR_PLANE 100.0
#define DETACH_WEIGHT 0

#define FAST_INFERENCE 0
#define MAX_BILLBOARD_SIZE 1000

constexpr uint32_t WARP_SIZE = 32U;
constexpr uint32_t WARP_MASK = 0xFFFFFFFFU;

// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

template<typename T>
__device__ void swap_T(T& a, T& b)
{
	T temp = a;
	a = b;
	b = temp;
}

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__forceinline__ __device__ void getRect(const float2 p, float2 max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)floorf((p.x - max_radius.x) / BLOCK_X))),
		min(grid.y, max((int)0, (int)floorf((p.y - max_radius.y) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)ceilf((p.x + max_radius.x) / BLOCK_X))),
		min(grid.y, max((int)0, (int)ceilf((p.y + max_radius.y) / BLOCK_Y)))
	};
}

__forceinline__ __device__ void getRectOld(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdz;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float4 vdv = { v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w };
	float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
	float4 dnormvdv;
	dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
	dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
	dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
	dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float3 crossProduct(float3 a, float3 b) {
	float3 result;
	result.x = a.y * b.z - a.z * b.y;
	result.y = a.z * b.x - a.x * b.z;
	result.z = a.x * b.y - a.y * b.x;
	return result;
}

__forceinline__ __device__ bool in_frustum(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
	p_view = transformPoint4x3(p_orig, viewmatrix);

	if (p_view.z <= 0.2f)
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return false;
	}
	return true;
}

// adopt from gsplat
inline __device__ glm::mat3 quat_to_rotmat(const glm::vec4 quat) {
	float s = rsqrtf(
		quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z
	);
	float w = quat.x * s;
	float x = quat.y * s;
	float y = quat.z * s;
	float z = quat.w * s;
	return glm::mat3(
		1.f - 2.f * (y * y + z * z),
		2.f * (x * y + w * z),
		2.f * (x * z - w * y),
		2.f * (x * y - w * z),
		1.f - 2.f * (x * x + z * z),
		2.f * (y * z + w * x),
		2.f * (x * z + w * y),
		2.f * (y * z - w * x),
		1.f - 2.f * (x * x + y * y)
	);
}

inline __device__ glm::vec4
quat_to_rotmat_vjp(const glm::vec4 quat, const glm::mat3 v_R) {
	float s = rsqrtf(
		quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z
	);
	float w = quat.x * s;
	float x = quat.y * s;
	float y = quat.z * s;
	float z = quat.w * s;

	glm::vec4 v_quat;
	v_quat.x = 2.f * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) + z * (v_R[0][1] - v_R[1][0]));
	v_quat.y = 2.f * (-2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) + z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1]));
	v_quat.z = 2.f * (x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) + z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2]));
	v_quat.w = 2.f * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) - 2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0]));
	return v_quat;
}

inline __device__ glm::mat3
scale_to_mat(const float3 scale, const float glob_scale) {
	glm::mat3 S = glm::mat3(1.f);
	S[0][0] = glob_scale * scale.x;
	S[1][1] = glob_scale * scale.y;
	return S;
}

// ============ 2D Planar Texture Helpers (from hybrid-tex) ============

// Bilinear index into a 2D texture of size (TR x TR x 3), stored as (TR*TR, 3) in row-major
static __device__ __forceinline__ float2 indexTextureLinear(float2 uv, int4& tcOut, const int TR)
{
	float u = uv.x * (float)TR - 0.5f;
	float v = uv.y * (float)TR - 0.5f;

	int iu0 = __float2int_rd(u);
	int iv0 = __float2int_rd(v);
	int iu1 = min(iu0 + 1, TR - 1);
	int iv1 = min(iv0 + 1, TR - 1);
	u -= (float)iu0;
	v -= (float)iv0;

	tcOut.x = TR * iv0 + iu0;
	tcOut.y = TR * iv0 + iu1;
	tcOut.z = TR * iv1 + iu0;
	tcOut.w = TR * iv1 + iu1;

	return make_float2(u, v);
}

static __device__ __forceinline__ void fetchQuad(glm::vec3& a00, glm::vec3& a10, glm::vec3& a01, glm::vec3& a11, const glm::vec3* pIn, int4 tc)
{
	a00 = (tc.x >= 0) ? pIn[tc.x] : glm::vec3(0, 0, 0);
	a10 = (tc.y >= 0) ? pIn[tc.y] : glm::vec3(0, 0, 0);
	a01 = (tc.z >= 0) ? pIn[tc.z] : glm::vec3(0, 0, 0);
	a11 = (tc.w >= 0) ? pIn[tc.w] : glm::vec3(0, 0, 0);
}

template<class T> static __device__ __forceinline__ T lerp_t(const T& a, const T& b, float c) { return a + c * (b - a); }
template<class T> static __device__ __forceinline__ T bilerp(const T& a, const T& b, const T& c, const T& d, const float2& e) { return lerp_t(lerp_t(a, b, e.x), lerp_t(c, d, e.x), e.y); }

// Forward: sample color from global 2D texture with per-pixel shading + SH specular
// color = sampled_shading * tex(uv) + spec_rgb
// sampled_shading is already sampled per-pixel from the per-surfel shading texture
// texture stores direct RGB values in [0, 1], no SH_C0 transform needed
__forceinline__ __device__ float3 global_texture_fetch(const float2& uv, const float* texture, const int TR, const float3& sampled_shading, const float3& spec_rgb)
{
	int4 tc0 = {0, 0, 0, 0};
	float2 uv0 = indexTextureLinear(uv, tc0, TR);
	glm::vec3 a00, a10, a01, a11;
	fetchQuad(a00, a10, a01, a11, (glm::vec3*)texture, tc0);
	glm::vec3 tex_rgb = bilerp(a00, a10, a01, a11, uv0);
	glm::vec3 result = glm::vec3(sampled_shading.x, sampled_shading.y, sampled_shading.z) * tex_rgb + glm::vec3(spec_rgb.x, spec_rgb.y, spec_rgb.z);
	return {max(result.x, 0.0f), max(result.y, 0.0f), max(result.z, 0.0f)};
}

// Forward with clamped tracking (for backward)
__forceinline__ __device__ float3 global_texture_fetch_forward(const float2& uv, const float* texture, const int TR, const float3& sampled_shading, const float3& spec_rgb, int3& clamped)
{
	int4 tc0 = {0, 0, 0, 0};
	float2 uv0 = indexTextureLinear(uv, tc0, TR);
	glm::vec3 a00, a10, a01, a11;
	fetchQuad(a00, a10, a01, a11, (glm::vec3*)texture, tc0);
	glm::vec3 tex_rgb = bilerp(a00, a10, a01, a11, uv0);
	glm::vec3 result = glm::vec3(sampled_shading.x, sampled_shading.y, sampled_shading.z) * tex_rgb + glm::vec3(spec_rgb.x, spec_rgb.y, spec_rgb.z);
	clamped = make_int3(result.x < 0.0f, result.y < 0.0f, result.z < 0.0f);
	return {max(result.x, 0.0f), max(result.y, 0.0f), max(result.z, 0.0f)};
}

static __device__ __forceinline__ void accumQuad(const float4& w, const glm::vec3& dL_dsh, float* pOut, const int4& tc)
{
	if (tc.x >= 0) {
		atomicAdd(&(pOut[tc.x * 3 + 0]), w.x * dL_dsh.x);
		atomicAdd(&(pOut[tc.x * 3 + 1]), w.x * dL_dsh.y);
		atomicAdd(&(pOut[tc.x * 3 + 2]), w.x * dL_dsh.z);
	}
	if (tc.y >= 0) {
		atomicAdd(&(pOut[tc.y * 3 + 0]), w.y * dL_dsh.x);
		atomicAdd(&(pOut[tc.y * 3 + 1]), w.y * dL_dsh.y);
		atomicAdd(&(pOut[tc.y * 3 + 2]), w.y * dL_dsh.z);
	}
	if (tc.z >= 0) {
		atomicAdd(&(pOut[tc.z * 3 + 0]), w.z * dL_dsh.x);
		atomicAdd(&(pOut[tc.z * 3 + 1]), w.z * dL_dsh.y);
		atomicAdd(&(pOut[tc.z * 3 + 2]), w.z * dL_dsh.z);
	}
	if (tc.w >= 0) {
		atomicAdd(&(pOut[tc.w * 3 + 0]), w.w * dL_dsh.x);
		atomicAdd(&(pOut[tc.w * 3 + 1]), w.w * dL_dsh.y);
		atomicAdd(&(pOut[tc.w * 3 + 2]), w.w * dL_dsh.z);
	}
}

// Backward: compute grad w.r.t. UV, texture, sampled_shading, and spec_rgb
// Forward: color = sampled_shading * tex(uv) + spec_rgb
// sampled_shading is already sampled per-pixel from per-surfel shading texture
// texture stores direct RGB values, no SH_C0 transform
__forceinline__ __device__ void global_texture_fetch_backward(
	const int idx,
	const float2& uv, const float* texture, const int TR,
	const float3& sampled_shading,
	const int3& clamped, const float3& grad_color,
	float2& grad_uv, float* grad_tex, float3* grad_spec_rgbs, float3& grad_sampled_shading)
{
	int4 tc0 = {0, 0, 0, 0};
	float2 uv0 = indexTextureLinear(uv, tc0, TR);
	float uv011 = uv0.x * uv0.y;
	float uv010 = uv0.x - uv011;
	float uv001 = uv0.y - uv011;
	float uv000 = 1.f - uv0.x - uv001;
	float4 tw0 = make_float4(uv000, uv010, uv001, uv011);

	glm::vec3 dL_dRGB = {grad_color.x * (1 - clamped.x), grad_color.y * (1 - clamped.y), grad_color.z * (1 - clamped.z)};
	
	// Gradient to specular SH color: dL/d(spec_rgb) = dL/d(color)
	atomicAdd(&grad_spec_rgbs[idx].x, dL_dRGB.x);
	atomicAdd(&grad_spec_rgbs[idx].y, dL_dRGB.y);
	atomicAdd(&grad_spec_rgbs[idx].z, dL_dRGB.z);

	// Recompute tex_rgb (bilinear sample from texture)
	glm::vec3 a00, a10, a01, a11;
	fetchQuad(a00, a10, a01, a11, (glm::vec3*)texture, tc0);
	glm::vec3 tex_rgb = bilerp(a00, a10, a01, a11, uv0);

	// Gradient to sampled_shading: dL/d(sf) = dL/d(color) * tex_rgb
	// This is returned directly (not atomicAdd) — caller handles accumulation to shading_texture
	grad_sampled_shading = {dL_dRGB.x * tex_rgb.x, dL_dRGB.y * tex_rgb.y, dL_dRGB.z * tex_rgb.z};

	// Gradient to tex_rgb: dL/d(tex_rgb) = sampled_shading * dL/d(color)
	glm::vec3 sf = glm::vec3(sampled_shading.x, sampled_shading.y, sampled_shading.z);
	glm::vec3 dL_dtex_rgb = sf * dL_dRGB;

	// Gradient to texture
	accumQuad(tw0, dL_dtex_rgb, grad_tex, tc0);
	// Gradient to UV
	glm::vec3 ad = (a11 + a00 - a10 - a01);
	glm::vec3 tmp;
	tmp = dL_dtex_rgb * ((a10 - a00) + uv0.y * ad) * float(TR);
	float gu = tmp.x + tmp.y + tmp.z;
	tmp = dL_dtex_rgb * ((a01 - a00) + uv0.x * ad) * float(TR);
	float gv = tmp.x + tmp.y + tmp.z;

	grad_uv = make_float2(gu, gv);
}

// ============ Per-surfel texture samplers (from BBSplat grid_sample.h) ============

__forceinline__ __device__
bool within_bounds_2d(int h, int w, int H, int W) {
    return h >= 0 && h < H && w >= 0 && w < W;
}

// Bilinear sampling on a per-surfel texture.
// u, v in [-1, 1], texture is (channels, tex_size, tex_size) for one surfel.
__forceinline__ __device__
void biliniar_texture_sampler(float* result, float u, float v, const float* __restrict__ texture, int texture_size, int channels) {
    float x = ((u + 1) / 2) * (texture_size - 1);
    float y = ((v + 1) / 2) * (texture_size - 1);
    int ix_nw = static_cast<int>(::floor(x));
    int iy_nw = static_cast<int>(::floor(y));

    int ix_ne = ix_nw + 1;
    int iy_ne = iy_nw;
    int ix_sw = ix_nw;
    int iy_sw = iy_nw + 1;
    int ix_se = ix_nw + 1;
    int iy_se = iy_nw + 1;

    float nw = (ix_se - x) * (iy_se - y);
    float ne = (x - ix_sw) * (iy_sw - y);
    float sw = (ix_ne - x) * (y - iy_ne);
    float se = (x - ix_nw) * (y - iy_nw);

    int texture_area = texture_size * texture_size;
    for (int c = 0; c < channels; ++c) {
        result[c] = 0;
        if (within_bounds_2d(iy_nw, ix_nw, texture_size, texture_size))
            result[c] += texture[c * texture_area + iy_nw * texture_size + ix_nw] * nw;
        if (within_bounds_2d(iy_ne, ix_ne, texture_size, texture_size))
            result[c] += texture[c * texture_area + iy_ne * texture_size + ix_ne] * ne;
        if (within_bounds_2d(iy_sw, ix_sw, texture_size, texture_size))
            result[c] += texture[c * texture_area + iy_sw * texture_size + ix_sw] * sw;
        if (within_bounds_2d(iy_se, ix_se, texture_size, texture_size))
            result[c] += texture[c * texture_area + iy_se * texture_size + ix_se] * se;
    }
}

__forceinline__ __device__
void safe_add_2d(float *data, int y, int x, int texture_size, float delta) {
    if (within_bounds_2d(y, x, texture_size, texture_size)) {
        atomicAdd(data + y * texture_size + x, delta);
    }
}

// Backward bilinear sampling. Returns gradient w.r.t. (u, v) grid coords.
__forceinline__ __device__
float2 backward_biliniar_texture_sampler(
    float* perchannel_grads,
    float u, float v,
    const float* __restrict__ input,
    float* __restrict__ grad_input,
    int texture_size,
    int channels) {
    float x = ((u + 1) / 2) * (texture_size - 1);
    float y = ((v + 1) / 2) * (texture_size - 1);

    int ix_nw = static_cast<int>(::floor(x));
    int iy_nw = static_cast<int>(::floor(y));

    int ix_ne = ix_nw + 1;
    int iy_ne = iy_nw;
    int ix_sw = ix_nw;
    int iy_sw = iy_nw + 1;
    int ix_se = ix_nw + 1;
    int iy_se = iy_nw + 1;

    float nw = (ix_se - x) * (iy_se - y);
    float ne = (x - ix_sw) * (iy_sw - y);
    float sw = (ix_ne - x) * (y - iy_ne);
    float se = (x - ix_nw) * (y - iy_nw);

    float gix = 0, giy = 0;
    for (int c = 0; c < channels; ++c) {
        int channel_offset = c * texture_size * texture_size;
        float g_out = perchannel_grads[c];
        safe_add_2d(grad_input + channel_offset, iy_nw, ix_nw, texture_size, nw * g_out);
        safe_add_2d(grad_input + channel_offset, iy_ne, ix_ne, texture_size, ne * g_out);
        safe_add_2d(grad_input + channel_offset, iy_sw, ix_sw, texture_size, sw * g_out);
        safe_add_2d(grad_input + channel_offset, iy_se, ix_se, texture_size, se * g_out);

        if (within_bounds_2d(iy_nw, ix_nw, texture_size, texture_size)) {
            float nw_val = input[channel_offset + iy_nw * texture_size + ix_nw];
            gix -= nw_val * (iy_se - y) * g_out;
            giy -= nw_val * (ix_se - x) * g_out;
        }
        if (within_bounds_2d(iy_ne, ix_ne, texture_size, texture_size)) {
            float ne_val = input[channel_offset + iy_ne * texture_size + ix_ne];
            gix += ne_val * (iy_sw - y) * g_out;
            giy -= ne_val * (x - ix_sw) * g_out;
        }
        if (within_bounds_2d(iy_sw, ix_sw, texture_size, texture_size)) {
            float sw_val = input[channel_offset + iy_sw * texture_size + ix_sw];
            gix -= sw_val * (y - iy_ne) * g_out;
            giy += sw_val * (ix_ne - x) * g_out;
        }
        if (within_bounds_2d(iy_se, ix_se, texture_size, texture_size)) {
            float se_val = input[channel_offset + iy_se * texture_size + ix_se];
            gix += se_val * (y - iy_nw) * g_out;
            giy += se_val * (x - ix_nw) * g_out;
        }
    }
    float2 grad_grid;
    grad_grid.x = gix * (texture_size - 1) / 2;
    grad_grid.y = giy * (texture_size - 1) / 2;
    return grad_grid;
}

// Matrix-vector multiply: 2x3 * 3x1 -> 2x1 (for Jacobian * delta_xyz)
__forceinline__ __device__ float2 Vec2x3(const float* matrix, const float3& p)
{
	float2 ret = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[3] * p.x + matrix[4] * p.y + matrix[5] * p.z,
	};
	return ret;
}

#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}

// 2x2 atlas: four disjoint charts, no interpolation across tile edges.
static __device__ __forceinline__ float4 chart_bounds(float2 center, int resolution) {
#ifndef PUZZLE_MULTICHART
    return make_float4(0.f, 1.f, 0.f, 1.f);
#else
    float h = 0.5f / resolution;
    float x = center.x >= 0.5f ? 0.5f : 0.0f;
    float y = center.y >= 0.5f ? 0.5f : 0.0f;
    return make_float4(x+h, x+0.5f-h, y+h, y+0.5f-h);
#endif
}

#endif // CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
