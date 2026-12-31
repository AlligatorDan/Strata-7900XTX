#pragma once
// engine/src/glimmer/glimmer_kernels.cuh - CUDA kernels for Muse-Glimmer 1.5 GGUF + DFlash-2

#include "glimmer_hip_compat.hpp"
#include <cstdint>
#include <cstring>
#include "../glimmer_pdl.cuh"

namespace strata::glimmer::kernels {

// KV cache storage format identifier shared by fused writers and paged/split attention kernels.
enum class KvCacheFmt : int {
    Fp16  = 0,
    Q8_0  = 1,
    Q5_0  = 2,
    Q4_0  = 3,
    Q4_1  = 4,
    NvFp4 = 5,
};

// Pre-SM80 safe BF16 <-> FP32 bit-shift shims (works cleanly on SM70/SM75 as well as SM80+).
__host__ __device__ __forceinline__ float glimmer_bf16_to_f32(__nv_bfloat16 v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __bfloat162float(v);
#else
    uint16_t raw;
    memcpy(&raw, &v, sizeof(raw));
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
#endif
}

__host__ __device__ __forceinline__ __nv_bfloat16 glimmer_f32_to_bf16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float2bfloat16_rn(f);
#else
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t bits = __float_as_uint(f);
#else
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
#endif
    uint16_t raw;
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        raw = static_cast<uint16_t>((bits >> 16) | 0x0040u);
    } else {
        const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
        raw = static_cast<uint16_t>((bits + rounding_bias) >> 16);
    }
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n_embd;
    float* yr = y + static_cast<size_t>(row) * n_embd;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

__global__ void k_residual_rmsnorm(float* __restrict__ res, const float* __restrict__ branch,
                                   const float* __restrict__ post_w, const float* __restrict__ next_w,
                                   float* __restrict__ out_norm, int n_embd,
                                   float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    float* rr = res + static_cast<size_t>(row) * n_embd;
    const float* br = branch + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm + static_cast<size_t>(row) * n_embd;

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    // 1. RMSNorm(branch, post_eps) * post_w + res -> res
    float bsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = br[i];
        bsum += v * v;
    }
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_b[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    float rsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float updated = rr[i] + br[i] * binv * post_w[i];
        rr[i] = updated;
        rsum += updated * updated;
    }
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_r[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = rr[i] * rinv * next_w[i];
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_rmsnorm_vec(
    const float* x, const float* __restrict__ w,
    float* y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * n_embd);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * n_embd);

    float4 xreg[kMaxV4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = xr4[idx];
            xreg[k] = v;
            sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
        }
    }
    __shared__ float warp_sum[32];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 wv = __ldg(wr4 + idx);
            const float4 v = xreg[k];
            float4 outv;
            outv.x = v.x * inv * wv.x;
            outv.y = v.y * inv * wv.y;
            outv.z = v.z * inv * wv.z;
            outv.w = v.w * inv * wv.w;
            yr4[idx] = outv;
        }
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_residual_rmsnorm_vec(
    float* __restrict__ res, const float* __restrict__ branch,
    const float* __restrict__ post_w, const float* __restrict__ next_w,
    float* __restrict__ out_norm, int n_embd,
    float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    float4* rr4 = reinterpret_cast<float4*>(res + static_cast<size_t>(row) * n_embd);
    const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * n_embd);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* yr4 = reinterpret_cast<float4*>(out_norm + static_cast<size_t>(row) * n_embd);

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    float4 reg[kMaxV4];

    // 1. Load branch once (LDG.128) + RMSNorm sum (post_eps = 1e-8f)
    float bsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = br4[idx];
            reg[k] = v;
            bsum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, bsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Load res + post_w once (LDG.128), store updated res (STG.128), keep updated res in reg[k]
    float rsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 r = rr4[idx];
            const float4 pw = __ldg(pw4 + idx);
            const float4 b = reg[k];
            float4 u;
            u.x = r.x + b.x * binv * pw.x;
            u.y = r.y + b.y * binv * pw.y;
            u.z = r.z + b.z * binv * pw.z;
            u.w = r.w + b.w * binv * pw.w;
            rr4[idx] = u;
            reg[k] = u;
            rsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, rsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit out_norm directly from cached reg[k] (zero re-read of res)
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 nw = __ldg(nw4 + idx);
            const float4 u = reg[k];
            float4 y;
            y.x = u.x * rinv * nw.x;
            y.y = u.y * rinv * nw.y;
            y.z = u.z * rinv * nw.z;
            y.w = u.w * rinv * nw.w;
            yr4[idx] = y;
        }
    }
}

inline void launch_rmsnorm(const float* x, const float* w, float* y, int T, int n_embd, float eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_rmsnorm_vec<1024, 2><<<T, 1024, 0, s>>>(x, w, y, n_embd, eps);
        } else {
            k_rmsnorm_vec<512, 4><<<T, 512, 0, s>>>(x, w, y, n_embd, eps);
        }
        return;
    }
    k_rmsnorm<<<T, 256, 0, s>>>(x, w, y, n_embd, eps);
}

// Explicit two-eps launcher: post_eps (1e-8f) for post_attention_layernorm / post_feedforward_layernorm,
// pre_eps (1e-5f) for input_layernorm / pre_feedforward_layernorm / output_norm.
inline void launch_residual_rmsnorm(float* res, const float* branch, const float* post_w, const float* next_w,
                                    float* out_norm, int T, int n_embd,
                                    float post_eps, float pre_eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(branch) |
                            reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(next_w) |
                            reinterpret_cast<uintptr_t>(out_norm);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_residual_rmsnorm_vec<1024, 2><<<T, 1024, 0, s>>>(
                res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
        } else {
            k_residual_rmsnorm_vec<512, 4><<<T, 512, 0, s>>>(
                res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
        }
        return;
    }
    k_residual_rmsnorm<<<T, 256, 0, s>>>(
        res, branch, post_w, next_w, out_norm, n_embd, post_eps, pre_eps);
}

// Single-eps convenience overload: defaults post_eps = 1e-8f, pre_eps = eps.
inline void launch_residual_rmsnorm(float* res, const float* branch, const float* post_w, const float* next_w,
                                    float* out_norm, int T, int n_embd, float eps, cudaStream_t s) {
    launch_residual_rmsnorm(res, branch, post_w, next_w, out_norm, T, n_embd, 1e-8f, eps, s);
}

// Phase 1 Prefill (0-ULP): Fused RMSNorm -> BF16 (eliminates dead FP32 w.x_norm write + k_f32_to_bf16 read).
__device__ __forceinline__ uint2 pack_f32x4_bf16_u2(float a, float b, float c, float d) {
    const uint16_t b0 = __bfloat16_as_ushort(glimmer_f32_to_bf16(a));
    const uint16_t b1 = __bfloat16_as_ushort(glimmer_f32_to_bf16(b));
    const uint16_t b2 = __bfloat16_as_ushort(glimmer_f32_to_bf16(c));
    const uint16_t b3 = __bfloat16_as_ushort(glimmer_f32_to_bf16(d));
    return make_uint2(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
}

__global__ void k_rmsnorm_bf16(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ out_norm_opt, __nv_bfloat16* __restrict__ out_bf16,
                               int n_embd, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm_opt ? (out_norm_opt + static_cast<size_t>(row) * n_embd) : nullptr;
    __nv_bfloat16* yb = out_bf16 + static_cast<size_t>(row) * n_embd;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        if (yr) yr[i] = v;
        yb[i] = glimmer_f32_to_bf16(v);
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_rmsnorm_bf16_vec(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out_norm_opt, __nv_bfloat16* __restrict__ out_bf16,
    int n_embd, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * n_embd);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = out_norm_opt ? reinterpret_cast<float4*>(out_norm_opt + static_cast<size_t>(row) * n_embd) : nullptr;
    uint2* yb2 = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(row) * n_embd);

    float4 xreg[kMaxV4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = xr4[idx];
            xreg[k] = v;
            sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
        }
    }
    __shared__ float warp_sum[32];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 wv = __ldg(wr4 + idx);
            const float4 v = xreg[k];
            float4 outv;
            outv.x = v.x * inv * wv.x;
            outv.y = v.y * inv * wv.y;
            outv.z = v.z * inv * wv.z;
            outv.w = v.w * inv * wv.w;
            if (yr4) yr4[idx] = outv;
            yb2[idx] = pack_f32x4_bf16_u2(outv.x, outv.y, outv.z, outv.w);
        }
    }
}

__global__ void k_residual_rmsnorm_bf16(float* __restrict__ res, const float* __restrict__ branch,
                                        const float* __restrict__ post_w, const float* __restrict__ next_w,
                                        float* __restrict__ out_norm_opt, __nv_bfloat16* __restrict__ out_bf16,
                                        int n_embd, float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    float* rr = res + static_cast<size_t>(row) * n_embd;
    const float* br = branch + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm_opt ? (out_norm_opt + static_cast<size_t>(row) * n_embd) : nullptr;
    __nv_bfloat16* yb = out_bf16 + static_cast<size_t>(row) * n_embd;

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    float bsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = br[i];
        bsum += v * v;
    }
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_b[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    float rsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float updated = rr[i] + br[i] * binv * post_w[i];
        rr[i] = updated;
        rsum += updated * updated;
    }
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum_r[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = rr[i] * rinv * next_w[i];
        if (yr) yr[i] = v;
        yb[i] = glimmer_f32_to_bf16(v);
    }
}

template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_residual_rmsnorm_bf16_vec(
    float* __restrict__ res, const float* __restrict__ branch,
    const float* __restrict__ post_w, const float* __restrict__ next_w,
    float* __restrict__ out_norm_opt, __nv_bfloat16* __restrict__ out_bf16,
    int n_embd, float post_eps, float pre_eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = kBlock >> 5;
    const int n4 = n_embd >> 2;
    float4* rr4 = reinterpret_cast<float4*>(res + static_cast<size_t>(row) * n_embd);
    const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * n_embd);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* yr4 = out_norm_opt ? reinterpret_cast<float4*>(out_norm_opt + static_cast<size_t>(row) * n_embd) : nullptr;
    uint2* yb2 = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(row) * n_embd);

    __shared__ float warp_sum_b[32];
    __shared__ float warp_sum_r[32];
    float4 reg[kMaxV4];

    float bsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = br4[idx];
            reg[k] = v;
            bsum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, bsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    float rsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 r = rr4[idx];
            const float4 pw = __ldg(pw4 + idx);
            const float4 b = reg[k];
            float4 u;
            u.x = r.x + b.x * binv * pw.x;
            u.y = r.y + b.y * binv * pw.y;
            u.z = r.z + b.z * binv * pw.z;
            u.w = r.w + b.w * binv * pw.w;
            rr4[idx] = u;
            reg[k] = u;
            rsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, rsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 nw = __ldg(nw4 + idx);
            const float4 u = reg[k];
            float4 y;
            y.x = u.x * rinv * nw.x;
            y.y = u.y * rinv * nw.y;
            y.z = u.z * rinv * nw.z;
            y.w = u.w * rinv * nw.w;
            if (yr4) yr4[idx] = y;
            yb2[idx] = pack_f32x4_bf16_u2(y.x, y.y, y.z, y.w);
        }
    }
}

inline void launch_rmsnorm_bf16(const float* x, const float* w, float* out_norm_opt, __nv_bfloat16* out_bf16,
                                int T, int n_embd, float eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                            reinterpret_cast<uintptr_t>(out_norm_opt) | reinterpret_cast<uintptr_t>(out_bf16);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_rmsnorm_bf16_vec<1024, 2><<<T, 1024, 0, s>>>(x, w, out_norm_opt, out_bf16, n_embd, eps);
        } else {
            k_rmsnorm_bf16_vec<512, 4><<<T, 512, 0, s>>>(x, w, out_norm_opt, out_bf16, n_embd, eps);
        }
        return;
    }
    k_rmsnorm_bf16<<<T, 256, 0, s>>>(x, w, out_norm_opt, out_bf16, n_embd, eps);
}

inline void launch_residual_rmsnorm_bf16(float* res, const float* branch, const float* post_w, const float* next_w,
                                         float* out_norm_opt, __nv_bfloat16* out_bf16, int T, int n_embd,
                                         float post_eps, float pre_eps, cudaStream_t s) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(branch) |
                            reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(next_w) |
                            reinterpret_cast<uintptr_t>(out_norm_opt) | reinterpret_cast<uintptr_t>(out_bf16);
    if ((n_embd & 3) == 0 && (align & 15u) == 0 && (n_embd >> 2) <= 2048) {
        if (T <= 32) {
            k_residual_rmsnorm_bf16_vec<1024, 2><<<T, 1024, 0, s>>>(
                res, branch, post_w, next_w, out_norm_opt, out_bf16, n_embd, post_eps, pre_eps);
        } else {
            k_residual_rmsnorm_bf16_vec<512, 4><<<T, 512, 0, s>>>(
                res, branch, post_w, next_w, out_norm_opt, out_bf16, n_embd, post_eps, pre_eps);
        }
        return;
    }
    k_residual_rmsnorm_bf16<<<T, 256, 0, s>>>(
        res, branch, post_w, next_w, out_norm_opt, out_bf16, n_embd, post_eps, pre_eps);
}

// Portable cache-streaming (evict-first in L1/L2) global load helpers so long-context KV scans
// do not thrash L2 weight/activation caches. Uses scalar/uint2/uint32_t intrinsics for full
// CUDA 11/12/13 & SM70-SM121 overload portability.
__device__ __forceinline__ uint8_t glimmer_ldcs_u8(const uint8_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint16_t glimmer_ldcs_u16(const uint16_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t glimmer_ldcs_u32(const uint32_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint2 glimmer_ldcs_u2(const uint2* p) {
    return __ldg(p);
}

__device__ __forceinline__ __half glimmer_ldcs_half(const __half* p) {
    return __ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ __half2 glimmer_ldcs_half2(const __half2* p) {
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(p));
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ char4 glimmer_ldcs_char4(const int8_t* p) {
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(p));
    char4 c;
    memcpy(&c, &u, sizeof(c));
    return c;
}

// Single-launch Q8_1 quantizer for arbitrary T (eliminates 2x8 split at T=16, cutting ~209 graph nodes/round).
// Matches native_quantize_q8_1_kernel (with div.full.f32 matching fast-math division) bit-for-bit.
struct __align__(4) Q81BlockRaw {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36, "Q81BlockRaw must be 36 bytes");

__device__ __forceinline__ float q81_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float q81_div_full(float a, float b) {
    return a / b;
}

template <bool MatchSub4 = false>
__device__ __forceinline__ void q81_quant_warp_write(
    float v, int lane, Q81BlockRaw* dst_blk) {
    const float amax = hip_dev::wmax32(fabsf(v));
    const float sum  = MatchSub4 ? hip_dev::wsum32_sub4(v) : hip_dev::wsum32(v);
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(v * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst_blk->qs[lane] = q;
    if (lane == 0) {
        dst_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// 8-lane sub-warp Q8_1 quantizer for float4-vectorized norm kernels (4 floats/lane = 32 elems/sub-warp).
// Writes 1 coalesced aligned uint32_t per lane (qs is at offset +4 in 4B-aligned 36B Q81BlockRaw).
// MatchWarp=true uses off=1,2,4 (= elem xor 1,2,4,8,16) for 0-ULP parity with q81_quant_warp_write<false>.
template <bool MatchWarp = false>
__device__ __forceinline__ void q81_quant_subwarp4_write(
    float4 v, int lane, Q81BlockRaw* dst_blk) {
    const int sublane = lane & 7;
    const int src_lane = lane & ~7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum = (v.x + v.y) + (v.z + v.w);
    if constexpr (MatchWarp) {
#pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
    } else {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (sublane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, src_lane);
    uint32_t packed = 0u;
    if (amax != 0.0f) {
        const float q0 = roundf(v.x * inv_d);
        const float q1 = roundf(v.y * inv_d);
        const float q2 = roundf(v.z * inv_d);
        const float q3 = roundf(v.w * inv_d);
        const int8_t b0 = static_cast<int8_t>(q0 > 127.0f ? 127.0f : (q0 < -127.0f ? -127.0f : q0));
        const int8_t b1 = static_cast<int8_t>(q1 > 127.0f ? 127.0f : (q1 < -127.0f ? -127.0f : q1));
        const int8_t b2 = static_cast<int8_t>(q2 > 127.0f ? 127.0f : (q2 < -127.0f ? -127.0f : q2));
        const int8_t b3 = static_cast<int8_t>(q3 > 127.0f ? 127.0f : (q3 < -127.0f ? -127.0f : q3));
        packed = static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
    }
    reinterpret_cast<uint32_t*>(dst_blk->qs)[sublane] = packed;
    if (sublane == 0) {
        dst_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

__global__ void __launch_bounds__(256) k_quantize_q8_1(
    const float* GLIMMER_PDL_RESTRICT x, Q81BlockRaw* GLIMMER_PDL_RESTRICT y, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    const float xi = (i < n_total) ? pdl::ld_act(x + i) : 0.0f;
    q81_quant_warp_write(xi, i & 31, y + (i >> 5));
}

// Fused attn_out * sigmoid(gate) + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_attn_gate_quant_q8_1(
    const float* GLIMMER_PDL_RESTRICT attn_out, const float* GLIMMER_PDL_RESTRICT gate,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    float v = 0.0f;
    if (i < n_total) {
        const float g = pdl::ld_act(gate + i);
        v = pdl::ld_act(attn_out + i) * (1.0f / (1.0f + expf(-g)));
    }
    q81_quant_warp_write(v, i & 31, y_q8 + (i >> 5));
}

// Fused SwiGLU + Q8_1 quantization (1 warp = 32 contiguous elements).
__global__ void __launch_bounds__(256) k_swiglu_quant_q8_1(
    float* GLIMMER_PDL_RESTRICT gate_io, const float* GLIMMER_PDL_RESTRICT up,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total, bool write_f32) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if ((i & ~31) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    float v = 0.0f;
    if (i < n_total) {
        const float g = pdl::ld_act(gate_io + i);
        v = (g / (1.0f + expf(-g))) * pdl::ld_act(up + i);
        if (write_f32) gate_io[i] = v;
    }
    q81_quant_warp_write(v, i & 31, y_q8 + (i >> 5));
}

// Vectorized 4-float/thread (128 elems/warp = 4 Q81BlockRaw/warp) PDL-enabled attn_gate -> Q8_1.
__global__ void __launch_bounds__(256) k_attn_gate_quant_q8_1_vec4(
    const float* GLIMMER_PDL_RESTRICT attn_out, const float* GLIMMER_PDL_RESTRICT gate,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total) {
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n4 = n_total >> 2;
    if (idx4 >= n4) return;
    pdl::wait();
    pdl::trigger();
    const float4 a4 = pdl::ld_act(reinterpret_cast<const float4*>(attn_out) + idx4);
    const float4 g4 = pdl::ld_act(reinterpret_cast<const float4*>(gate) + idx4);
    float4 v4;
    v4.x = a4.x * (1.0f / (1.0f + expf(-g4.x)));
    v4.y = a4.y * (1.0f / (1.0f + expf(-g4.y)));
    v4.z = a4.z * (1.0f / (1.0f + expf(-g4.z)));
    v4.w = a4.w * (1.0f / (1.0f + expf(-g4.w)));
    q81_quant_subwarp4_write(v4, static_cast<int>(threadIdx.x) & 31, y_q8 + (idx4 >> 3));
}

inline void launch_quantize_q8_1(
    const float* x, Q81BlockRaw* y, int n_total, cudaStream_t s) {
    if (n_total <= 0) return;
    pdl::launch(k_quantize_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                dim3(256), 0, s, x, y, n_total);
}

inline void launch_attn_gate_quant_q8_1(
    const float* attn_out, const float* gate, Q81BlockRaw* y_q8, int n_total, cudaStream_t s) {
    if (n_total <= 0) return;
    if ((n_total & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(attn_out) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u)) {
        const int n4 = n_total >> 2;
        pdl::launch(k_attn_gate_quant_q8_1_vec4, dim3(static_cast<unsigned>((n4 + 255) / 256)),
                    dim3(256), 0, s, attn_out, gate, y_q8, n_total);
    } else {
        pdl::launch(k_attn_gate_quant_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                    dim3(256), 0, s, attn_out, gate, y_q8, n_total);
    }
}

// Vectorized 4-float/thread (128 elems/warp = 4 Q81BlockRaw/warp) SwiGLU -> Q8_1.
__global__ void __launch_bounds__(256) k_swiglu_quant_q8_1_vec4(
    float* GLIMMER_PDL_RESTRICT gate_io, const float* GLIMMER_PDL_RESTRICT up,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT y_q8, int n_total, bool write_f32) {
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n4 = n_total >> 2;
    if (idx4 >= n4) return;
    pdl::wait();
    pdl::trigger();
    const float4 g4 = pdl::ld_act(reinterpret_cast<const float4*>(gate_io) + idx4);
    const float4 u4 = pdl::ld_act(reinterpret_cast<const float4*>(up) + idx4);
    float4 v4;
    v4.x = (g4.x / (1.0f + expf(-g4.x))) * u4.x;
    v4.y = (g4.y / (1.0f + expf(-g4.y))) * u4.y;
    v4.z = (g4.z / (1.0f + expf(-g4.z))) * u4.z;
    v4.w = (g4.w / (1.0f + expf(-g4.w))) * u4.w;
    if (write_f32) reinterpret_cast<float4*>(gate_io)[idx4] = v4;
    q81_quant_subwarp4_write<true>(v4, static_cast<int>(threadIdx.x) & 31, y_q8 + (idx4 >> 3));
}

inline void launch_swiglu_quant_q8_1(
    float* gate_io, const float* up, Q81BlockRaw* y_q8, int n_total, bool write_f32, cudaStream_t s) {
    if (n_total <= 0) return;
    static const bool use_vec4 = []() {
        const char* e = std::getenv("GLIMMER_SWIGLU_VEC4");
        return !(e && e[0] == '0');
    }();
    if (use_vec4 && (n_total & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(gate_io) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u)) {
        const int n4 = n_total >> 2;
        pdl::launch(k_swiglu_quant_q8_1_vec4, dim3(static_cast<unsigned>((n4 + 255) / 256)),
                    dim3(256), 0, s, gate_io, up, y_q8, n_total, write_f32);
    } else {
        pdl::launch(k_swiglu_quant_q8_1, dim3(static_cast<unsigned>((n_total + 255) / 256)),
                    dim3(256), 0, s, gate_io, up, y_q8, n_total, write_f32);
    }
}

static __device__ const float c_rope_inv_freq_500k[64] = {
    0x1.0000000000000p+0f, 0x1.a115820000000p-1f, 0x1.53c38a0000000p-1f, 0x1.14c7080000000p-1f,
    0x1.c2ef760000000p-2f, 0x1.6f56fa0000000p-2f, 0x1.2b3dc60000000p-2f, 0x1.e788c20000000p-3f,
    0x1.8d275e0000000p-3f, 0x1.4387400000000p-3f, 0x1.078d3e0000000p-3f, 0x1.ad63380000000p-4f,
    0x1.5dc95a0000000p-4f, 0x1.1cf1300000000p-4f, 0x1.d03cd00000000p-5f, 0x1.7a2d080000000p-5f,
    0x1.3411900000000p-5f, 0x1.f5ea7e0000000p-6f, 0x1.98de920000000p-6f, 0x1.4d12740000000p-6f,
    0x1.0f53860000000p-6f, 0x1.ba0dd80000000p-7f, 0x1.681ad80000000p-7f, 0x1.2558fe0000000p-7f,
    0x1.ddee9c0000000p-8f, 0x1.8554ea0000000p-8f, 0x1.3d28040000000p-8f, 0x1.025c6a0000000p-8f,
    0x1.a4ee400000000p-9f, 0x1.56e5ba0000000p-9f, 0x1.1754820000000p-9f, 0x1.c718200000000p-10f,
    0x1.72ba440000000p-10f, 0x1.2e00480000000p-10f, 0x1.ec07d40000000p-11f, 0x1.90d10c0000000p-11f,
    0x1.46831a0000000p-11f, 0x1.09fb7e0000000p-11f, 0x1.b159020000000p-12f, 0x1.6103320000000p-12f,
    0x1.1f91f00000000p-12f, 0x1.d484e00000000p-13f, 0x1.7da9e80000000p-13f, 0x1.36e8ea0000000p-13f,
    0x1.fa8b840000000p-14f, 0x1.9ca3ea0000000p-14f, 0x1.5024d60000000p-14f, 0x1.11d4200000000p-14f,
    0x1.be21880000000p-15f, 0x1.6b6d0e0000000p-15f, 0x1.280d960000000p-15f, 0x1.e257020000000p-16f,
    0x1.88ec220000000p-16f, 0x1.4014d20000000p-16f, 0x1.04be680000000p-16f, 0x1.a8d0100000000p-17f,
    0x1.5a0f4e0000000p-17f, 0x1.19e8020000000p-17f, 0x1.cb4a9a0000000p-18f, 0x1.76258e0000000p-18f,
    0x1.30c94e0000000p-18f, 0x1.f091840000000p-19f, 0x1.9483600000000p-19f, 0x1.4985fe0000000p-19f,
};

__device__ __forceinline__ float rope_inv_freq(int tid, int head_dim, float rope_base) {
    if (rope_base == 500000.0f && head_dim == 128) {
        return __ldg(&c_rope_inv_freq_500k[tid]);
    }
    return 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
}

__device__ __forceinline__ void rope_sincos(int abs_pos, float freq, float& sn, float& cs) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double ang = static_cast<double>(abs_pos) * static_cast<double>(freq);
    const double k   = rint(ang * kInvTwoPi);
    const float red  = static_cast<float>(fma(-k, kTwoPi, ang));
    __sincosf(red, &sn, &cs);
}

// Compact modulo SWA ring addressing: fast bitmask path for power-of-two ring_cap,
// exact unsigned modulo for compact non-power-of-two rings (e.g., 2304 target / 2064 draft),
// and linear addressing when ring_cap <= 0.
__host__ __device__ __forceinline__ int sw_pow2_mask(int ring_cap) {
    if (ring_cap <= 0) return -1;
    return ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
}

__host__ __device__ __forceinline__ int sw_slot_fast(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return (abs_pos >= 0)
        ? static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap))
        : ((abs_pos % ring_cap) + ring_cap) % ring_cap;
}

__device__ __forceinline__ float attn_exp2(float x, bool fast_ex2) {
    (void)fast_ex2;
    return exp2f(x);
}

__global__ void k_set_int(int* dst, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}
__global__ void k_add_int(int* dst, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst += delta;
}

// Fills contiguous paged prefill metadata (d_slot_ids[i] = slot, d_slot_pos[i] = pos0 + i) directly on GPU,
// eliminating two unpinned host-to-device cudaMemcpyAsync calls per prefill chunk.
__global__ void k_fill_paged_prefill_meta(
    int32_t* __restrict__ d_slot_ids,
    int32_t* __restrict__ d_slot_pos,
    int slot, int pos0, int T) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < T) {
        d_slot_ids[i] = slot;
        d_slot_pos[i] = pos0 + i;
    }
}

// Fills per-token & 4-row-grouped Split-KV metadata from device *d_pos inside a captured HIP Graph
// for solo GEN decode/verify on paged (--parallel > 1) servers.
__global__ void k_fill_solo_paged_meta(
    const int* __restrict__ d_pos,
    int32_t* __restrict__ d_slot_ids,
    int32_t* __restrict__ d_slot_pos,
    int32_t* __restrict__ d_group_slots,
    int32_t* __restrict__ d_group_pos0,
    int32_t* __restrict__ d_group_row0,
    int32_t* __restrict__ d_group_len,
    int slot, int T, int group_sz = 4,
    const int32_t* __restrict__ d_slot_override = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const int pos0 = *d_pos;
    const int s = (d_slot_override != nullptr) ? *d_slot_override : slot;
    if (tid < T) {
        d_slot_ids[tid] = s;
        d_slot_pos[tid] = pos0 + tid;
    }
    const int gsz = (group_sz > 0) ? group_sz : 4;
    const int n_groups = (T + gsz - 1) / gsz;
    if (tid < n_groups) {
        const int v0 = tid * gsz;
        d_group_slots[tid] = s;
        d_group_pos0[tid]  = pos0 + v0;
        d_group_row0[tid]  = v0;
        d_group_len[tid]   = min(gsz, T - v0);
    }
}

// Per-head RMSNorm on Q and K + interleaved (NORM) RoPE on sliding layers, plus append K/V to FP16 cache.
// Grid: (n_head + n_kv, T), Block: 64 threads (each thread handles 2 elements: pair (2*tid, 2*tid+1) for head_dim=128)
__global__ void k_qk_norm_rope_kv(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k, __half* __restrict__ cache_v,
                                  const int* __restrict__ d_pos, int max_seq, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int sw_win,
                                  bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(pos0 + row, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        cache_k[dst_off + i0] = __float2half_rn(x0);
        cache_k[dst_off + i1] = __float2half_rn(x1);
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        cache_v[dst_off + i0] = __float2half_rn(vr[i0]);
        cache_v[dst_off + i1] = __float2half_rn(vr[i1]);
    }
}

// Batched per-slot DFlash-2 QK-norm + RoPE + FP16 KV ring write.
// Handles BOTH batched proposal (q != nullptr, T_rows = B*M) AND variable-length batched tap ingest (q == nullptr).
// Grid: ((q ? n_head : 0) + n_kv, T_rows), Block: head_dim / 2 (64 threads for head_dim=128).
__global__ void k_qk_norm_rope_kv_batched_df(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    __half* __restrict__ cache_k, __half* __restrict__ cache_v,
    const int32_t* __restrict__ d_row_slots,
    const int32_t* __restrict__ d_row_pos,
    size_t df_slot_stride_elems,
    int n_head, int n_kv, int head_dim,
    float eps, float rope_base, int dcap,
    bool interleaved_rope = true) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int slot = d_row_slots[row];
    const int abs_pos = d_row_pos[row];
    if (slot < 0 || abs_pos < 0) return;

    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    const float freq = rope_inv_freq(tid, head_dim, rope_base);
    float sn, cs;
    rope_sincos(abs_pos, freq, sn, cs);
    const float rx0 = x0 * cs - x1 * sn;
    const float rx1 = x0 * sn + x1 * cs;

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = rx0;
        qr[i1] = rx1;
    } else {
        const int rslot = sw_slot_fast(abs_pos, dcap, sw_pow2_mask(dcap));
        const size_t dst_off = static_cast<size_t>(slot) * df_slot_stride_elems +
                               (static_cast<size_t>(rslot) * n_kv + kv_h) * head_dim;
        cache_k[dst_off + i0] = __float2half_rn(rx0);
        cache_k[dst_off + i1] = __float2half_rn(rx1);
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        cache_v[dst_off + i0] = __float2half_rn(vr[i0]);
        cache_v[dst_off + i1] = __float2half_rn(vr[i1]);
    }
}

// Causal (or non-causal) GQA attention: 1 warp (32 threads) per (head, row), 4 dims per thread (head_dim=128)
// Grid: (n_head, T), Block: 32
__global__ void k_gqa_attention(const float* __restrict__ q,
                                const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
                                float* __restrict__ out,
                                const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
                                int sw_win, int kv_cap, bool causal, float scale) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = h / (n_head / n_kv);

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float q0 = qr[lane];
    const float q1 = qr[lane + 32];
    const float q2 = qr[lane + 64];
    const float q3 = qr[lane + 96];

    const int q_pos = pos0 + row;
    const int k_end = causal ? (q_pos + 1) : pos0; // for non-causal draft, pos0 holds total ctx+block len
    const int k_beg = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int t = k_beg; t < k_end; ++t) {
        const int slot = sw_slot_fast(t, kv_cap, kv_mask);
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        const float k0 = __half2float(cache_k[kv_off + lane]);
        const float k1 = __half2float(cache_k[kv_off + lane + 32]);
        const float k2 = __half2float(cache_k[kv_off + lane + 64]);
        const float k3 = __half2float(cache_k[kv_off + lane + 96]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float s = dot * scale;

        const float m_new = fmaxf(m_max, s);
        const float alpha = expf(m_max - m_new);
        const float p = expf(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float v0 = __half2float(cache_v[kv_off + lane]);
        const float v1 = __half2float(cache_v[kv_off + lane + 32]);
        const float v2 = __half2float(cache_v[kv_off + lane + 64]);
        const float v3 = __half2float(cache_v[kv_off + lane + 96]);

        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + (static_cast<size_t>(row) * n_head + h) * head_dim;
    orow[lane]      = o0 * inv_l;
    orow[lane + 32] = o1 * inv_l;
    orow[lane + 64] = o2 * inv_l;
    orow[lane + 96] = o3 * inv_l;
}

// Warp-parallel FP16 GQA attention (8 warps / 256 threads + vectorized half2 loads).
// Replaces the 1-warp serial k_gqa_attention for decode/verify T<=16 and draft attention.
// Grid: (n_head, T), Block: 256. head_dim=128 (32 lanes x 4 values = 2 half2 per lane).
__global__ void __launch_bounds__(256) k_gqa_attention_fp16_w(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale,
    const int* __restrict__ d_min_pos = nullptr) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int q_pos = pos0 + row;
    const int end_p = causal ? (q_pos + 1) : pos0;
    int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (!causal && d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const int n_pos = end_p - p0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane;
    const float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

    const int kv_mask = sw_pow2_mask(kv_cap);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p = warp; p < n_pos; p += kWarps) {
        const int slot = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + 4 * lane;
        const __half2 kh0 = *reinterpret_cast<const __half2*>(cache_k + kv_off);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(cache_k + kv_off + 2);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float s = dot * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;

        const __half2 vh0 = *reinterpret_cast<const __half2*>(cache_v + kv_off);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(cache_v + kv_off + 2);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);
        a0 = a0 * corr + e * vf0.x;
        a1 = a1 * corr + e * vf0.y;
        a2 = a2 * corr + e * vf1.x;
        a3 = a3 * corr + e * vf1.y;
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[(static_cast<size_t>(row) * n_head + h) * head_dim + d] = v * sl[0];
    }
}

// GQA-tiled causal FlashAttention prefill for head_dim=128, n_head=32, n_kv=2 (group=16).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
// Stages 32 KV tokens into shared memory once and reuses across 4 rows x 8 heads = 32 Q vectors.
template <bool RegisterQ = false>
__global__ void __launch_bounds__(256, 1) k_gqa_flash_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv; // 16
    const int h_base = kv_h * group + h_half;

    const int w_row = warp >> 1;
    const int row = row_base + w_row;
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    // The register specialization removes the 16 KiB query tile from LDS.
    __shared__ float s_q[4][8][128];
    float q_reg[4][4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int idx = lane + d * 32;
                if constexpr (RegisterQ) q_reg[j][d] = qr[idx];
                else s_q[w_row][h_sub + j][idx] = qr[idx];
            }
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 4;
            *reinterpret_cast<uint2*>(&s_k[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_k + kv_off);
            *reinterpret_cast<uint2*>(&s_v[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
#pragma unroll 1
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = RegisterQ ? q_reg[j][0] : s_q[w_row][h_sub + j][lane];
                    const float q1 = RegisterQ ? q_reg[j][1] : s_q[w_row][h_sub + j][lane + 32];
                    const float q2 = RegisterQ ? q_reg[j][2] : s_q[w_row][h_sub + j][lane + 64];
                    const float q3 = RegisterQ ? q_reg[j][3] : s_q[w_row][h_sub + j][lane + 96];
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    d[0] = d[1] = d[2] = d[3] = 0.0f;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t pack_h2_raw(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

// ---- Q8 KV cache (--kv q8): int8 values with one fp16 scale per 32 elements.
// Cell layout: q[n_kv * head_dim] followed by half scales[n_kv * head_dim / 32].
// 272 bytes/token at n_kv=2, head_dim=128 (vs 512 bytes for FP16).
__host__ __device__ __forceinline__ int kv8_stride(int n_kv, int head_dim) {
    return n_kv * head_dim + (n_kv * head_dim / 32) * 2;
}

__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Per-head RMSNorm on Q and K + interleaved/split RoPE on sliding layers, plus append K/V to Q8 cache.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (pair (i0, i1) for head_dim=128).
__global__ void k_qk_norm_rope_kv8(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ cache_k8, int8_t* __restrict__ cache_v8,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(pos0 + row, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        // Store quantized K/V into Q8 cell (32-element groups -> 16 threads per group).
        // Compute max abs over each 32-element group using shared memory for both interleaved and split layouts.
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0;
        s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0];
        s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
        int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
        const int base = kv_h * head_dim;
        // 64 threads handle 4 groups of 32 elements: 16 threads/group * 2 elements/thread = 32 elements/group.
        const int grp = tid >> 4;        // 0..3 within head_dim=128
        const int gl = tid & 15;         // 0..15
        const int k0 = grp * 32 + gl * 2;
        const int k1 = k0 + 1;
        const float kx0 = s_kbuf[k0], kx1 = s_kbuf[k1];
        const float vx0 = s_vbuf[k0], vx1 = s_vbuf[k1];
        float ak = fmaxf(fabsf(kx0), fabsf(kx1));
        float av = fmaxf(fabsf(vx0), fabsf(vx1));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        }
        const float dk = fmaxf(ak, 1e-8f) / 127.0f;
        const float dv = fmaxf(av, 1e-8f) / 127.0f;
        const float idk = 1.0f / dk;
        const float idv = 1.0f / dv;
        kcell[base + k0] = static_cast<int8_t>(lrintf(kx0 * idk));
        kcell[base + k1] = static_cast<int8_t>(lrintf(kx1 * idk));
        vcell[base + k0] = static_cast<int8_t>(lrintf(vx0 * idv));
        vcell[base + k1] = static_cast<int8_t>(lrintf(vx1 * idv));
        if (gl == 0) {
            const int g_abs = (base >> 5) + grp;
            reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
            reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
        }
    }
}

// Warp-parallel Q8 GQA attention (ported from muse_impl.cuh k_attn8_w).
// Grid: (n_head, T), Block: 256 (8 warps). head_dim=128 (32 lanes x 4 values).
// Applies per-32 Q8 scale BEFORE cross-lane reduction. Outputs raw attn_out (gated later by k_attn_gate).
__global__ void k_gqa_attention_q8_w(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int g = (kvh * head_dim + 4 * lane) >> 5;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
        const int8_t* kp = kcell + kvh * head_dim;
        const char4 kq = *reinterpret_cast<const char4*>(kp + 4 * lane);
        const float d = qv[0] * static_cast<float>(kq.x) + qv[1] * static_cast<float>(kq.y) +
                        qv[2] * static_cast<float>(kq.z) + qv[3] * static_cast<float>(kq.w);
        const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[g]);
        const float s = lane_sum(d * ks) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
        const int8_t* vp = vcell + kvh * head_dim;
        const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[g]);
        const float ev = e * vs;
        const char4 vq = *reinterpret_cast<const char4*>(vp + 4 * lane);
        a[0] = a[0] * corr + ev * static_cast<float>(vq.x);
        a[1] = a[1] * corr + ev * static_cast<float>(vq.y);
        a[2] = a[2] * corr + ev * static_cast<float>(vq.z);
        a[3] = a[3] * corr + ev * static_cast<float>(vq.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Split-KV + GQA-16 Q8_0 attention (Stage 1).
// Grid:  (n_kv, (T + kRowTile - 1) / kRowTile, num_splits)   Block: 256 (8 warps)
// kRowTile=2 halves per-thread register footprint (125 -> <=64 regs -> 67% SM120 occupancy).
// Default FAST_EX2=false keeps exact IEEE exp2f; FAST_EX2=true is opt-in reduced precision (GLIMMER_FAST_EXP2=1).
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void __launch_bounds__(256, 2) k_gqa_attention_q8_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int nv = n_kv * head_dim; // 256
    const int stride = kv8_stride(n_kv, head_dim); // 272 (16-B aligned)
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    // Empty split fast-exit (CUDA Graph safe): publish -INF / 0 for Stage 2.
    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    // 16 KiB total SMEM (no bank conflicts on float4 loads across lanes).
    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];

    const int ld_warp = tid >> 5;
    const int ld_lane = tid & 31;
    const int ld_grp  = (kvh * kWidth + 4 * ld_lane) >> 5;
    const int k_base  = kvh * kWidth + 4 * ld_lane;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + ld_warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
                const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
                const char4 kq = glimmer_ldcs_char4(kcell + k_base);
                const char4 vq = glimmer_ldcs_char4(vcell + k_base);
                const float ks = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(kcell + nv) + ld_grp));
                const float vs = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(vcell + nv) + ld_grp));
                float4 kf, vf;
                kf.x = static_cast<float>(kq.x) * ks; kf.y = static_cast<float>(kq.y) * ks;
                kf.z = static_cast<float>(kq.z) * ks; kf.w = static_cast<float>(kq.w) * ks;
                vf.x = static_cast<float>(vq.x) * vs; vf.y = static_cast<float>(vq.y) * vs;
                vf.z = static_cast<float>(vq.z) * vs; vf.w = static_cast<float>(vq.w) * vs;
                *reinterpret_cast<float4*>(&s_k[tp][4 * ld_lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * ld_lane]) = vf;
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV online-softmax merge (Stage 2).
// Grid: (n_head, T)   Block: 128 (1 thread per output dim d). Supports num_splits <= 64.
__global__ void __launch_bounds__(128) k_gqa_attention_q8_split_s2(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, float* __restrict__ out,
    int n_head, int head_dim, int num_splits) {
    const int h   = blockIdx.x;
    const int row = blockIdx.y;
    const int d   = threadIdx.x;
    const size_t base = (static_cast<size_t>(row) * n_head + h) * num_splits;

    __shared__ float sm[64], sl[64], sw[64], inv_denom;
    if (d < num_splits) {
        sm[d] = part_m[base + d];
        sl[d] = part_l[base + d];
    }
    __syncthreads();
    if (d == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, sm[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = (mx > -INFINITY && sm[s] > -INFINITY) ? expf(sm[s] - mx) : 0.0f;
            sw[s] = ws;
            denom += sl[s] * ws;
        }
        inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    float v = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (sw[s] != 0.0f) v += part_o[(base + s) * head_dim + d] * sw[s];
    }
    out[(static_cast<size_t>(row) * n_head + h) * head_dim + d] = v * inv_denom;
}

// Phase 3: Parallel 2-wave FP32 natural-log Split-KV reducer (eliminates 64 serial expf() calls on thread 0!)
// Uses active-split uint64_t bitmask (__ballot_sync + __ffsll) to visit ONLY non-empty splits in ascending order.
// Grid: (n_head, T)   Block: 128 (head_dim == 128).
template <bool MatchSub4 = false>
__global__ void __launch_bounds__(128) k_gqa_split_reduce(
    const float* __restrict__ part_o, // [T, n_head, split_stride, head_dim]
    const float* __restrict__ part_m, // [T, n_head, split_stride]
    const float* __restrict__ part_l, // [T, n_head, split_stride]
    float* __restrict__ out,          // [T, n_head, head_dim]
    int n_head, int head_dim,
    int n_gpu_splits, int split_stride,
    const float* __restrict__ ext_o,  // [T, n_head, head_dim] or nullptr (u_ext)
    const float* __restrict__ ext_m,  // [T, n_head] or nullptr (m_ext, natural log)
    const float* __restrict__ ext_l,  // [T, n_head] or nullptr (l_ext)
    const float* __restrict__ attn_gate = nullptr, // [T, n_head, head_dim] or nullptr (fused sigmoid gate)
    Q81BlockRaw* __restrict__ out_q8_1 = nullptr,  // [T, (n_head*head_dim)/32] or nullptr (fused direct Q8_1 epilogue!)
    const int32_t* __restrict__ d_slot_ids = nullptr) // [T] optional paged slot IDs; <0 rows emit clean zero without reading part_m/l/o
{
    const int h    = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x);
    const int wave = d >> 5;
    const int lane = d & 31;
    const int n_sp = min(n_gpu_splits, 64);
    const size_t rh = static_cast<size_t>(row) * n_head + h;
    if (d_slot_ids != nullptr && d_slot_ids[row] < 0) {
        if (d < head_dim) {
            if (out_q8_1 != nullptr) {
                Q81BlockRaw* dst_blk = out_q8_1 + ((rh * head_dim + d) >> 5);
                dst_blk->qs[lane] = 0;
                if (lane == 0) dst_blk->ds = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            } else {
                out[rh * head_dim + d] = 0.0f;
            }
        }
        return;
    }
    const size_t base = rh * static_cast<size_t>(split_stride);
    const bool has_ext = (ext_o != nullptr && ext_m != nullptr && ext_l != nullptr);

    __shared__ float sw[64], sl[64], s_wmx[2], s_me, s_le, s_wext, s_inv_denom;
    __shared__ uint32_t s_mask[2];
    __shared__ int s_ext_valid;

    bool ok = false;
    float ms = -INFINITY;
    float ls = 0.0f;
    if (d < n_sp) {
        ms = part_m[base + d];
        ls = part_l[base + d];
        sl[d] = ls;
        ok = (isfinite(ms) && isfinite(ls) && ls > 0.0f);
    }
    if (wave < 2) {
        float wmx = ok ? ms : -INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, off));
        }
        if (lane == 0) s_wmx[wave] = wmx;
    }
    if (d == 0) {
        float me = -INFINITY, le = 0.0f;
        int ev = 0;
        if (has_ext) {
            me = ext_m[rh];
            le = ext_l[rh];
            if (isfinite(me) && isfinite(le) && le > 0.0f) ev = 1;
        }
        s_me = me;
        s_le = le;
        s_ext_valid = ev;
    }
    __syncthreads();

    float mx = fmaxf(s_wmx[0], s_wmx[1]);
    if (has_ext && s_ext_valid) mx = fmaxf(mx, s_me);

    if (wave < 2) {
        const float ws = (ok && mx > -INFINITY) ? expf(ms - mx) : 0.0f;
        if (d < n_sp) sw[d] = ws;
        const uint32_t bmask = __ballot_sync(0xffffffffu, (d < n_sp) && (ws != 0.0f));
        if (lane == 0) s_mask[wave] = bmask;
    }
    __syncthreads();

    if (d == 0) {
        // Exact ascending FMA accumulation over ONLY active splits (0-ULP identical to sequential denom,
        // while keeping all 64 expf() + fmaxf parallel and skipping all empty splits!).
        uint64_t act0 = static_cast<uint64_t>(s_mask[0]) | (static_cast<uint64_t>(s_mask[1]) << 32);
        float denom = 0.0f;
        while (act0 != 0ULL) {
            const int s = __ffsll(static_cast<long long>(act0)) - 1;
            act0 &= (act0 - 1ULL);
            denom = fmaf(sl[s], sw[s], denom);
        }
        const float w_ext = (has_ext && s_ext_valid && mx > -INFINITY) ? expf(s_me - mx) : 0.0f;
        s_wext = w_ext;
        if (w_ext != 0.0f) denom = fmaf(s_le, w_ext, denom);
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    if (d < head_dim) {
        const float w_ext = s_wext;
        const float inv_denom = s_inv_denom;
        uint64_t act = static_cast<uint64_t>(s_mask[0]) | (static_cast<uint64_t>(s_mask[1]) << 32);
        float v = 0.0f;
        while (act != 0ULL) {
            const int s = __ffsll(static_cast<long long>(act)) - 1;
            act &= (act - 1ULL);
            v = fmaf(part_o[(base + s) * head_dim + d], sw[s], v);
        }
        if (w_ext != 0.0f) {
            v = fmaf(ext_o[rh * head_dim + d], w_ext, v);
        }
        float res = v * inv_denom;
        if (attn_gate != nullptr) {
            const float g = attn_gate[rh * head_dim + d];
            res *= 1.0f / (1.0f + expf(-g));
        }
        if (out_q8_1 != nullptr) {
            q81_quant_warp_write<MatchSub4>(res, d & 31, out_q8_1 + ((rh * head_dim + d) >> 5));
        } else {
            out[rh * head_dim + d] = res;
        }
    }
}

inline void launch_gqa_split_reduce(
    const float* part_o, const float* part_m, const float* part_l,
    float* out, int T, int n_head, int head_dim,
    int n_gpu_splits, int split_stride, cudaStream_t stream,
    const float* ext_o = nullptr, const float* ext_m = nullptr, const float* ext_l = nullptr,
    const float* attn_gate = nullptr,
    Q81BlockRaw* out_q8_1 = nullptr,
    const int32_t* d_slot_ids = nullptr) {
    if (T <= 0 || n_head <= 0 || head_dim <= 0) return;
    const int sp_stride = (split_stride > 0) ? split_stride : n_gpu_splits;
    Q81BlockRaw* q8_dst = ((head_dim & 31) == 0 && head_dim <= 128) ? out_q8_1 : nullptr;
    if (T == 1 && q8_dst != nullptr) {
        k_gqa_split_reduce<true><<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 128, 0, stream>>>(
            part_o, part_m, part_l, out, n_head, head_dim,
            n_gpu_splits, sp_stride, ext_o, ext_m, ext_l, attn_gate, q8_dst, d_slot_ids);
    } else {
        k_gqa_split_reduce<false><<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 128, 0, stream>>>(
            part_o, part_m, part_l, out, n_head, head_dim,
            n_gpu_splits, sp_stride, ext_o, ext_m, ext_l, attn_gate, q8_dst, d_slot_ids);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#define GLIMMER_GQA_SPLIT_LB __launch_bounds__(256, 2)
#else
#define GLIMMER_GQA_SPLIT_LB __launch_bounds__(256)
#endif

// Split-KV + GQA-16 FP16 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2.
// Uses FP16 SMEM staging (kTileP=32), kRowTile=2 (<=64 regs -> 67% SM120 occupancy, 512 CTAs),
// base-2 exp2f (default IEEE exact; opt-in FAST_EX2=true via GLIMMER_FAST_EXP2=1), and lazy rescaling.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
            const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf0.x,
                                    fmaf(qv[hq][r][1], kf0.y,
                                    fmaf(qv[hq][r][2], kf1.x, qv[hq][r][3] * kf1.y)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf0.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf0.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf1.x);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf1.y);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf0.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf0.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf1.x, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf1.y, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV + GQA-4 non-causal FP16 attention (Stage 1) for DFlash-2 drafter (n_head=32, n_kv=8, head_dim=128).
// Grid: (n_kv=8, (M+1)/2=8, num_splits=8) = 512 CTAs, Block: 256 (8 warps = 4 heads x 2 rows = 1 vector/warp).
// Reuses k_gqa_attention_q8_split_s2 / launch_gqa_split_reduce and w.kv_part_o/m/l with zero extra VRAM.
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa4_attention_fp16_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_kv_len, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits,
    int split_stride = 0, const int* __restrict__ d_min_pos = nullptr) {
    constexpr int kWarps = 8, kWidth = 128, kRowTile = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int end_p = *d_kv_len;
    const int kvh   = blockIdx.x;
    const int row0  = blockIdx.y * kRowTile;
    const int sp    = blockIdx.z;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hq    = warp & 3;  // 0..3 within GQA-4 group
    const int r     = warp >> 2; // 0..1 row
    const int row   = row0 + r;
    const int h     = kvh * 4 + hq;
    const bool row_ok = (row < T);
    const int kv_mask = sw_pow2_mask(kv_cap);

    int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (lane == 0 && row_ok) {
            const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
            part_m[ml_off] = -INFINITY;
            part_l[ml_off] = 0.0f;
        }
        return;
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (row_ok) {
        const float* qp = q + (static_cast<size_t>(row) * n_head + h) * kWidth + 4 * lane;
        const float4 qf = *reinterpret_cast<const float4*>(qp);
        q0 = qf.x * scale2; q1 = qf.y * scale2; q2 = qf.z * scale2; q3 = qf.w * scale2;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float cur_m = -INFINITY;
    float cur_l = 0.0f;

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_k + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cache_v + off));
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int tp = 0; tp < tile_n; ++tp) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                const float d = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
                const float s = lane_sum(d);
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    cur_l = cur_l * corr + 1.0f;
                    cur_m = s;
                    a0 = fmaf(a0, corr, vf0.x);
                    a1 = fmaf(a1, corr, vf0.y);
                    a2 = fmaf(a2, corr, vf1.x);
                    a3 = fmaf(a3, corr, vf1.y);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    cur_l += e;
                    a0 = fmaf(e, vf0.x, a0);
                    a1 = fmaf(e, vf0.y, a1);
                    a2 = fmaf(e, vf1.x, a2);
                    a3 = fmaf(e, vf1.y, a3);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
        if (lane == 0) {
            part_m[ml_off] = (cur_m > -INFINITY) ? (cur_m * kLn2) : -INFINITY;
            part_l[ml_off] = cur_l;
        }
        *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = make_float4(a0, a1, a2, a3);
    }
}

// Batched Split-KV + GQA-4 non-causal FP16 attention (Stage 1) for Batched DFlash-2 (B slots x M=16 rows).
// Grid: (n_kv=8, B * (M/2), num_splits), Block: 256 (8 warps = 4 heads x 2 rows).
// Pairs directly with launch_gqa_split_reduce(..., B * M, n_head, head_dim, num_splits, num_splits).
template <bool FAST_EX2 = false>
__global__ void __launch_bounds__(256) k_gqa4_attention_fp16_split_batched_df_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int32_t* __restrict__ d_batch_slots,
    const int32_t* __restrict__ d_batch_kv_len,
    size_t df_slot_stride_elems,
    int M, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kRowTile = 2, kTileP = 32;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int kvh   = static_cast<int>(blockIdx.x);
    const int pairs_per_slot = (M + kRowTile - 1) / kRowTile;
    const int b_idx = static_cast<int>(blockIdx.y) / pairs_per_slot;
    const int local_row0 = (static_cast<int>(blockIdx.y) % pairs_per_slot) * kRowTile;
    const int sp    = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hq    = warp & 3;
    const int r     = warp >> 2;
    const int local_row = local_row0 + r;
    const int row   = b_idx * M + local_row;
    const int h     = kvh * 4 + hq;
    const bool row_ok = (local_row < M);

    const int slot = d_batch_slots[b_idx];
    const int end_p = (slot >= 0) ? d_batch_kv_len[b_idx] : 0;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (slot < 0 || sp_start >= sp_end) {
        if (lane == 0 && row_ok) {
            const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
            part_m[ml_off] = -INFINITY;
            part_l[ml_off] = 0.0f;
        }
        return;
    }

    const __half* ck_slot = cache_k + static_cast<size_t>(slot) * df_slot_stride_elems;
    const __half* cv_slot = cache_v + static_cast<size_t>(slot) * df_slot_stride_elems;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (row_ok) {
        const float* qp = q + (static_cast<size_t>(row) * n_head + h) * kWidth + 4 * lane;
        const float4 qf = *reinterpret_cast<const float4*>(qp);
        q0 = qf.x * scale2; q1 = qf.y * scale2; q2 = qf.z * scale2; q3 = qf.w * scale2;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float cur_m = -INFINITY;
    float cur_l = 0.0f;

    __shared__ __align__(16) __half s_k[kTileP][kWidth];
    __shared__ __align__(16) __half s_v[kTileP][kWidth];

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * kWidth + 4 * lane;
                *reinterpret_cast<uint2*>(&s_k[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(ck_slot + off));
                *reinterpret_cast<uint2*>(&s_v[tp][4 * lane]) = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cv_slot + off));
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int tp = 0; tp < tile_n; ++tp) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[tp][4 * lane]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[tp][4 * lane]);
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                const float d = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
                const float s = lane_sum(d);
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    cur_l = cur_l * corr + 1.0f;
                    cur_m = s;
                    a0 = fmaf(a0, corr, vf0.x);
                    a1 = fmaf(a1, corr, vf0.y);
                    a2 = fmaf(a2, corr, vf1.x);
                    a3 = fmaf(a3, corr, vf1.y);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    cur_l += e;
                    a0 = fmaf(e, vf0.x, a0);
                    a1 = fmaf(e, vf0.y, a1);
                    a2 = fmaf(e, vf1.x, a2);
                    a3 = fmaf(e, vf1.y, a3);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const size_t ml_off = (static_cast<size_t>(row) * n_head + h) * sp_stride + sp;
        if (lane == 0) {
            part_m[ml_off] = (cur_m > -INFINITY) ? (cur_m * kLn2) : -INFINITY;
            part_l[ml_off] = cur_l;
        }
        *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = make_float4(a0, a1, a2, a3);
    }
}

// Forward declarations for block-32 Q5_0/Q4_0 helpers defined below.
__host__ __device__ __forceinline__ int kvq_stride(int n_kv, int head_dim, bool is_q5);
__device__ __forceinline__ float kvq_ld_elem(const uint8_t* blk, int j, bool is_q5);
__device__ __forceinline__ float kvq_ld_elem_cs(const uint8_t* blk, int j, bool is_q5);

// Split-KV + GQA-16 Q5_0 / Q4_0 attention (Stage 1). Reuses k_gqa_attention_q8_split_s2 / launch_gqa_split_reduce.
template <bool IS_Q5, int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_kvq_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int blk_base = kvh * (head_dim >> 5);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 5;
    const int elem0 = (4 * lane) & 31;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * BLK_BYTES;
                float4 kf, vf;
                kf.x = kvq_ld_elem_cs(kblk, elem0 + 0, IS_Q5); kf.y = kvq_ld_elem_cs(kblk, elem0 + 1, IS_Q5);
                kf.z = kvq_ld_elem_cs(kblk, elem0 + 2, IS_Q5); kf.w = kvq_ld_elem_cs(kblk, elem0 + 3, IS_Q5);
                vf.x = kvq_ld_elem_cs(vblk, elem0 + 0, IS_Q5); vf.y = kvq_ld_elem_cs(vblk, elem0 + 1, IS_Q5);
                vf.z = kvq_ld_elem_cs(vblk, elem0 + 2, IS_Q5); vf.w = kvq_ld_elem_cs(vblk, elem0 + 3, IS_Q5);
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = vf;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x, fmaf(qv[hq][r][1], kf.y, fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// FP32 online-softmax tiled GQA prefill for Q8_0 KV cache (pre-Ampere fallback; no TC).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps). Matches k_gqa_flash_prefill tiling.
__global__ void __launch_bounds__(256) k_gqa_flash_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k, const int8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ float s_k[32][128];
    __shared__ float s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
            const int8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;
            const int elem0 = kv_h * head_dim + lc * 4;
            const int grp = elem0 >> 5;
            const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
            const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
            const char4 kv4 = *reinterpret_cast<const char4*>(kcell + elem0);
            const char4 vv4 = *reinterpret_cast<const char4*>(vcell + elem0);
            s_k[lt][lc * 4 + 0] = static_cast<float>(kv4.x) * ks;
            s_k[lt][lc * 4 + 1] = static_cast<float>(kv4.y) * ks;
            s_k[lt][lc * 4 + 2] = static_cast<float>(kv4.z) * ks;
            s_k[lt][lc * 4 + 3] = static_cast<float>(kv4.w) * ks;
            s_v[lt][lc * 4 + 0] = static_cast<float>(vv4.x) * vs;
            s_v[lt][lc * 4 + 1] = static_cast<float>(vv4.y) * vs;
            s_v[lt][lc * 4 + 2] = static_cast<float>(vv4.z) * vs;
            s_v[lt][lc * 4 + 3] = static_cast<float>(vv4.w) * vs;
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = s_k[lt][lane];
                const float k1 = s_k[lt][lane + 32];
                const float k2 = s_k[lt][lane + 64];
                const float k3 = s_k[lt][lane + 96];
                const float v0 = s_v[lt][lane];
                const float v1 = s_v[lt][lane + 32];
                const float v2 = s_v[lt][lane + 64];
                const float v3 = s_v[lt][lane + 96];

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

// FP32 online-softmax tiled GQA prefill for Q5_0/Q4_0 KV cache (pre-Ampere fallback; no TC).
template <bool IS_Q5>
__global__ void __launch_bounds__(256) k_gqa_flash_prefill_kvq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kv_h * (head_dim >> 5);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ float s_k[32][128];
    __shared__ float s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
            const uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;
            const int d0 = lc * 4;
            const int blk = b_base + (d0 >> 5);
            const int jj0 = d0 & 31;
            const uint8_t* kblk = kcell + blk * BLK_BYTES;
            const uint8_t* vblk = vcell + blk * BLK_BYTES;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_k[lt][d0 + j] = kvq_ld_elem(kblk, jj0 + j, IS_Q5);
                s_v[lt][d0 + j] = kvq_ld_elem(vblk, jj0 + j, IS_Q5);
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = s_k[lt][lane];
                const float k1 = s_k[lt][lane + 32];
                const float k2 = s_k[lt][lane + 64];
                const float k3 = s_k[lt][lane + 96];
                const float v0 = s_v[lt][lane];
                const float v1 = s_v[lt][lane + 32];
                const float v2 = s_v[lt][lane + 64];
                const float v3 = s_v[lt][lane + 96];

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}


// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Q8 variant loads int8 KV + fp16 per-32 scale and dequantizes into SMEM halfs.
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int nv = n_kv * head_dim;
    const int stride = kv8_stride(n_kv, head_dim);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int8_t* kcell = cache_k8 + static_cast<size_t>(slot) * stride;
            const int8_t* vcell = cache_v8 + static_cast<size_t>(slot) * stride;
            const int elem0 = kv_h * head_dim + lc * 8;
            const int grp = elem0 >> 5;
            const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[grp]);
            const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[grp]);
            const int8_t* kp = kcell + elem0;
            const int8_t* vp = vcell + elem0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(kp[j]) * ks);
                s_v[lt][lc * 8 + j] = __float2half_rn(static_cast<float>(vp[j]) * vs);
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k8; (void)cache_v8; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ---- Block-32 Q5_0 (22 B/blk, 176 B/tok) & Q4_0 (18 B/blk, 144 B/tok) KV cache (native block-32 layout).
__host__ __device__ __forceinline__ int kvq_stride(int n_kv, int head_dim, bool is_q5) {
    return (n_kv * head_dim / 32) * (is_q5 ? 22 : 18);
}

__device__ __forceinline__ float kvq_ld_elem(const uint8_t* blk, int j, bool is_q5) {
    const float d = __half2float(__ushort_as_half(
        static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
    if (is_q5) {
        const uint32_t qh = static_cast<uint32_t>(blk[2]) |
                            (static_cast<uint32_t>(blk[3]) << 8) |
                            (static_cast<uint32_t>(blk[4]) << 16) |
                            (static_cast<uint32_t>(blk[5]) << 24);
        const uint8_t qb = blk[6 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        const int hi = static_cast<int>((qh >> j) & 1u) << 4;
        return static_cast<float>((nib | hi) - 16) * d;
    } else {
        const uint8_t qb = blk[2 + (j & 15)];
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        return static_cast<float>(nib - 8) * d;
    }
}

__device__ __forceinline__ float kvq_ld_elem_cs(const uint8_t* blk, int j, bool is_q5) {
    const float d = __half2float(__ushort_as_half(
        static_cast<uint16_t>(glimmer_ldcs_u8(blk + 0)) |
        (static_cast<uint16_t>(glimmer_ldcs_u8(blk + 1)) << 8)));
    if (is_q5) {
        const uint32_t qh = static_cast<uint32_t>(glimmer_ldcs_u8(blk + 2)) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 3)) << 8) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 4)) << 16) |
                            (static_cast<uint32_t>(glimmer_ldcs_u8(blk + 5)) << 24);
        const uint8_t qb = glimmer_ldcs_u8(blk + 6 + (j & 15));
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        const int hi = static_cast<int>((qh >> j) & 1u) << 4;
        return static_cast<float>((nib | hi) - 16) * d;
    } else {
        const uint8_t qb = glimmer_ldcs_u8(blk + 2 + (j & 15));
        const int nib = (j < 16) ? (qb & 0xF) : (qb >> 4);
        return static_cast<float>(nib - 8) * d;
    }
}

template <bool IS_Q5>
__global__ void k_qk_norm_rope_kvq(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(pos0 + row, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int b_base = kv_h * (head_dim >> 5);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

        // 2 warps (64 threads) encode 4 blocks of 32 elements (2 blocks per warp, sequential)
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3 within head_dim=128
            const int j = lane;              // 0..31
            auto quant_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + j];
                float vmax = xf;
                int vidx = j;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, vidx, off);
                    if (IS_Q5) {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && oi < vidx)) { vmax = o; vidx = oi; }
                    } else {
                        if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) { vmax = o; vidx = oi; }
                    }
                }
                const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                const float id = (d != 0.0f) ? __frcp_rn(d) : 0.0f;
                int xi;
                if (IS_Q5) {
                    xi = min(31, max(0, static_cast<int>(__fadd_rn(__fmul_rn(xf, id), 16.5f))));
                } else {
                    xi = min(15, max(0, __float2int_rn(xf * id + 8.0f)));
                }
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                if (j == 0) {
                    const uint16_t dh = __half_as_ushort(__float2half_rn(d));
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>(dh >> 8);
                }
                if (IS_Q5) {
                    uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << j;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) qh |= __shfl_xor_sync(0xffffffffu, qh, off);
                    if (j < 4) dst[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
                    if (j < 16) dst[6 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                } else {
                    if (j < 16) dst[2 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_blk(s_kbuf, kcell);
            quant_blk(s_vbuf, vcell);
        }
    }
}

template <bool IS_Q5>
__global__ void k_gqa_attention_kvq_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = h / (n_head / n_kv);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kvh * (head_dim >> 5);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];

    float l = 0.0f, m = -INFINITY, a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int blk_idx = b_base + ((4 * lane) >> 5);
    const int j0 = (4 * lane) & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d += qv[j] * kvq_ld_elem(kblk, j0 + j, IS_Q5);
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * BLK_BYTES;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a[j] * corr + e * kvq_ld_elem(vblk, j0 + j, IS_Q5);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

template <bool IS_Q5>
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_kvq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
    const int b_base = kv_h * (head_dim >> 5);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 8;
            const int blk_idx = b_base + (elem0 >> 5);
            const int j0 = elem0 & 31;
            const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
            const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * BLK_BYTES;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(kblk, j0 + j, IS_Q5));
                s_v[lt][elem0 + j] = __float2half_rn(kvq_ld_elem(vblk, j0 + j, IS_Q5));
            }
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ---- Meta QAD-Native Q4_1 Global KV Cache (group size 32, 20 B/blk, 160 B/tok for K or V) ----
// Layout per 32 elements: half d (scale), half m (min), uint8_t qs[16] (lo nibble 0..15, hi nibble 16..31).
// Dequant: val = d * nibble + m.
struct __align__(4) KvQ41Block {
    __half2 dm;      // .x = d (scale), .y = m (min)
    uint32_t qs[4];  // 16 bytes packed nibbles
};
static_assert(sizeof(KvQ41Block) == 20, "KvQ41Block must be 20 bytes");

__host__ __device__ __forceinline__ int kv_q4_1_stride(int n_kv, int head_dim) {
    return (n_kv * head_dim / 32) * 20;
}

// Fast 4-element Q4_1 dequantizer (elem0 must be a multiple of 4 in 0..28).
__device__ __forceinline__ float4 kv_q4_1_ld4(const uint8_t* blk, int elem0) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(blk));
    const int w_idx = (elem0 & 15) >> 2;
    const uint32_t qword = reinterpret_cast<const uint32_t*>(blk + 4)[w_idx];
    const uint32_t q = (elem0 >= 16) ? (qword >> 4) : qword;
    return make_float4(
        fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
}

// Cache-streaming 4-element Q4_1 dequantizer (evict-first in L1/L2).
__device__ __forceinline__ float4 kv_q4_1_ld4_cs(const uint8_t* blk, int elem0) {
    const float2 dm = __half22float2(glimmer_ldcs_half2(reinterpret_cast<const __half2*>(blk)));
    const int w_idx = (elem0 & 15) >> 2;
    const uint32_t qword = glimmer_ldcs_u32(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
    const uint32_t q = (elem0 >= 16) ? (qword >> 4) : qword;
    return make_float4(
        fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
        fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
}

// ---- Meta QAD-Native Blackwell NVFP4 Global KV Cache (1x16 blocks, NO global tensor scale) ----
// Layout per 16 elements (9 B/blk, 72 B/128-dim head, 144 B/tok for K or V):
//   byte 0: uint8_t e4m3_scale (positive OCP FP8 E4M3FN, 0x00..0x7E -> [0, 448], no Inf/NaN emitted)
//   bytes 1..8: uint8_t e2m1_nibbles[8] (contiguous pairs: lo=elem 2*b, hi=elem 2*b+1)
// Exact IEEE E2M1 table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit (bit 3).
__host__ __device__ __forceinline__ int kv_nvfp4_stride(int n_kv, int head_dim) {
    return (n_kv * head_dim / 16) * 9;
}

__host__ __device__ __forceinline__ float nvfp4_e4m3_to_f32(uint8_t raw) {
    const uint32_t u = static_cast<uint32_t>(raw & 0x7Fu);
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t man = u & 0x7u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 512.0f);
    }
    const uint32_t fbits = ((exp + 120u) << 23) | (man << 20);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(fbits);
#else
    float f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
#endif
}

__device__ __forceinline__ uint8_t nvfp4_f32_to_e4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < 0.015625f) {
        const int q = __float2int_rn(v * 512.0f);
        return static_cast<uint8_t>(min(8, max(0, q)));
    }
    const uint32_t bits = __float_as_uint(v);
    const int f_exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t f_man = bits & 0x7FFFFFu;
    int e = f_exp - 120;
    uint32_t m_top = f_man >> 20;
    const uint32_t rem = f_man & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m_top & 1u))) {
        ++m_top;
        if (m_top == 8u) {
            m_top = 0u;
            ++e;
        }
    }
    const uint32_t raw = (static_cast<uint32_t>(e) << 3) | m_top;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
}

__host__ __device__ __forceinline__ float nvfp4_e2m1_to_f32(uint32_t nib) {
    // 2 * {0, 0.5, 1, 1.5, 2, 3, 4, 6} = {0, 1, 2, 3, 4, 6, 8, 12} packed in 0xC8643210u.
    const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float nvfp4_e2m1_deq(uint32_t nib, float half_scale) {
    const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(mag2) * half_scale;
    return (nib & 8u) ? -v : v;
}

// Round-to-nearest-even FP32 -> FP4 E2M1 nibble (exact match to Blackwell cvt.rn.satfinite.e2m1).
__host__ __device__ __forceinline__ uint8_t nvfp4_f32_to_e2m1(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag;
    if (ax <= 0.25f)      mag = 0u;
    else if (ax < 0.75f)  mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f)  mag = 3u;
    else if (ax <= 2.50f) mag = 4u;
    else if (ax < 3.50f)  mag = 5u;
    else if (ax <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

// Fast 4-element NVFP4 dequantizer (elem0 must be a multiple of 4 in {0, 4, 8, 12}).
__device__ __forceinline__ float4 kv_nvfp4_ld4(const uint8_t* blk, int elem0) {
    const float half_s = 0.5f * nvfp4_e4m3_to_f32(blk[0]);
    const uint8_t b0 = blk[1 + (elem0 >> 1)];
    const uint8_t b1 = blk[2 + (elem0 >> 1)];
    return make_float4(
        nvfp4_e2m1_deq(b0 & 0xFu, half_s),
        nvfp4_e2m1_deq(b0 >> 4,   half_s),
        nvfp4_e2m1_deq(b1 & 0xFu, half_s),
        nvfp4_e2m1_deq(b1 >> 4,   half_s));
}

// Cache-streaming 4-element NVFP4 dequantizer (evict-first in L1/L2, 1-byte alignment safe).
__device__ __forceinline__ float4 kv_nvfp4_ld4_cs(const uint8_t* blk, int elem0) {
    const float half_s = 0.5f * nvfp4_e4m3_to_f32(glimmer_ldcs_u8(blk));
    const uint8_t b0 = glimmer_ldcs_u8(blk + 1 + (elem0 >> 1));
    const uint8_t b1 = glimmer_ldcs_u8(blk + 2 + (elem0 >> 1));
    return make_float4(
        nvfp4_e2m1_deq(b0 & 0xFu, half_s),
        nvfp4_e2m1_deq(b0 >> 4,   half_s),
        nvfp4_e2m1_deq(b1 & 0xFu, half_s),
        nvfp4_e2m1_deq(b1 >> 4,   half_s));
}

// Per-head QK-norm + conditional RoPE + Q4_1 KV cache writer.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_q4_1(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(pos0 + row, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int b_base = kv_h * (head_dim >> 5);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3 within head_dim=128
            const int j = lane;              // 0..31
            auto quant_q4_1_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + j];
                float vmin = xf;
                float vmax = xf;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                const __half m_h = __float2half_rn(q81_finite_clamp(vmin));
                const float m_f = __half2float(m_h);
                const float range = fmaxf(0.0f, vmax - m_f);
                const __half d_h = __float2half_rn(q81_finite_clamp(range * (1.0f / 15.0f)));
                const float d_f = __half2float(d_h);
                const float id = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
                const int xi = (d_f > 0.0f) ? min(15, max(0, __float2int_rn((xf - m_f) * id))) : 0;
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * 20;
                if (j == 0) {
                    *reinterpret_cast<__half2*>(dst) = __halves2half2(d_h, m_h);
                }
                if (j < 16) {
                    dst[4 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_q4_1_blk(s_kbuf, kcell);
            quant_q4_1_blk(s_vbuf, vcell);
        }
    }
}

// Per-head QK-norm + conditional RoPE + NVFP4 (1x16 E4M3FN + E2M1) KV cache writer.
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_nvfp4(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    uint8_t* __restrict__ cache_k, uint8_t* __restrict__ cache_v,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sw_win,
    bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0]; x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0]; x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(pos0 + row, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0; x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0; qr[i1] = x1;
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        const int abs_pos = pos0 + row;
        const int slot = sw_slot_fast(abs_pos, sw_win, sw_pow2_mask(sw_win));
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int b_base = kv_h * (head_dim >> 4);
        uint8_t* kcell = cache_k + static_cast<size_t>(slot) * stride;
        uint8_t* vcell = cache_v + static_cast<size_t>(slot) * stride;

        // 64 threads = 4 half-warps of 16 threads -> 8 blocks of 16 elements in 2 passes.
        const int hw = tid >> 4; // 0..3
        const int gl = tid & 15; // 0..15
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = hw * 2 + pass; // 0..7 within head_dim=128
            auto quant_nvfp4_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 16 + gl];
                float amax = fabsf(xf);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                }
                uint8_t s_raw = nvfp4_f32_to_e4m3(amax * (1.0f / 6.0f));
                if (amax > 0.0f && s_raw == 0u) s_raw = 1u;
                const float sf = nvfp4_e4m3_to_f32(s_raw);
                const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                const uint32_t nib = (sf > 0.0f) ? static_cast<uint32_t>(nvfp4_f32_to_e2m1(xf * inv_s)) : 0u;
                const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
                uint8_t* dst = cell + (b_base + grp) * 9;
                if (gl == 0) dst[0] = s_raw;
                if ((gl & 1) == 0) {
                    dst[1 + (gl >> 1)] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                }
            };
            quant_nvfp4_blk(s_kbuf, kcell);
            quant_nvfp4_blk(s_vbuf, vcell);
        }
    }
}

// Warp-parallel Q4_1 GQA attention fallback. Grid: (n_head, T), Block: 256.
__global__ void __launch_bounds__(256) k_gqa_attention_q4_1_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int kvh = h / (n_head / n_kv);
    const int stride = kv_q4_1_stride(n_kv, head_dim);
    const int b_base = kvh * (head_dim >> 5);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int blk_idx = b_base + ((4 * lane) >> 5);
    const int j0 = (4 * lane) & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * 20;
        const float4 kf = kv_q4_1_ld4(kblk, j0);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * 20;
        const float4 vf = kv_q4_1_ld4(vblk, j0);
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = static_cast<int>(threadIdx.x);
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Warp-parallel NVFP4 GQA attention fallback. Grid: (n_head, T), Block: 256.
__global__ void __launch_bounds__(256) k_gqa_attention_nvfp4_w(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int kvh = h / (n_head / n_kv);
    const int stride = kv_nvfp4_stride(n_kv, head_dim);
    const int b_base = kvh * (head_dim >> 4);
    const int pos = pos0 + row;
    const int end_p = causal ? (pos + 1) : pos0;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = end_p - p0;
    const size_t qoff = (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float* qh = q + qoff;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int blk_idx = b_base + ((4 * lane) >> 4);
    const int j0 = (4 * lane) & 15;
    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = sw_slot_fast(p0 + p, kv_cap, kv_mask);
        const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + blk_idx * 9;
        const float4 kf = kv_nvfp4_ld4(kblk, j0);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + blk_idx * 9;
        const float4 vf = kv_nvfp4_ld4(vblk, j0);
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = static_cast<int>(threadIdx.x);
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v * sl[0];
    }
}

// Split-KV + GQA-16 Q4_1 decode/verify attention (Stage 1, T=1..16).
// Loads each packed Q4_1 tile ONCE into SMEM and reuses across all 16 query heads per KV head.
// Grid: (n_kv, (T + kRowTile - 1) / kRowTile, num_splits), Block: 256.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_q4_1_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp   = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kv_q4_1_stride(n_kv, head_dim);
    const int blk_base = kvh * (head_dim >> 5);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 5;
    const int elem0 = (4 * lane) & 31;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * 20;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * 20;
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kv_q4_1_ld4_cs(kblk, elem0);
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = kv_q4_1_ld4_cs(vblk, elem0);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV + GQA-16 NVFP4 decode/verify attention (Stage 1, T=1..16).
// Loads each packed NVFP4 tile ONCE into SMEM and reuses across all 16 query heads per KV head.
// Grid: (n_kv, (T + kRowTile - 1) / kRowTile, num_splits), Block: 256.
template <int kRowTile = 2, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa_attention_nvfp4_split_s1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, bool causal, float scale, int num_splits,
    int split_stride = 0) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;
    const float scale2 = scale * kLog2e;
    const int pos0 = *d_pos;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp   = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int stride = kv_nvfp4_stride(n_kv, head_dim);
    const int blk_base = kvh * (head_dim >> 4);
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? (q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j] * scale2)
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    const int grp = (4 * lane) >> 4;
    const int elem0 = (4 * lane) & 15;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = sw_slot_fast(abs_k, kv_cap, kv_mask);
                const uint8_t* kblk = cache_k + static_cast<size_t>(c) * stride + (blk_base + grp) * 9;
                const uint8_t* vblk = cache_v + static_cast<size_t>(c) * stride + (blk_base + grp) * 9;
                *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kv_nvfp4_ld4_cs(kblk, elem0);
                *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = kv_nvfp4_ld4_cs(vblk, elem0);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = fmaf(qv[hq][r][0], kf.x,
                                    fmaf(qv[hq][r][1], kf.y,
                                    fmaf(qv[hq][r][2], kf.z, qv[hq][r][3] * kf.w)));
                    const float s = lane_sum(d);
                    const float cur_m = m[hq][r];
                    if (s > cur_m) {
                        const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                        ls[hq][r] = ls[hq][r] * corr + 1.0f;
                        m[hq][r]  = s;
                        acc[hq][r][0] = fmaf(acc[hq][r][0], corr, vf.x);
                        acc[hq][r][1] = fmaf(acc[hq][r][1], corr, vf.y);
                        acc[hq][r][2] = fmaf(acc[hq][r][2], corr, vf.z);
                        acc[hq][r][3] = fmaf(acc[hq][r][3], corr, vf.w);
                    } else {
                        const float e = attn_exp2(s - cur_m, FAST_EX2);
                        ls[hq][r] += e;
                        acc[hq][r][0] = fmaf(e, vf.x, acc[hq][r][0]);
                        acc[hq][r][1] = fmaf(e, vf.y, acc[hq][r][1]);
                        acc[hq][r][2] = fmaf(e, vf.z, acc[hq][r][2]);
                        acc[hq][r][3] = fmaf(e, vf.w, acc[hq][r][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * sp_stride + sp;
            if (lane == 0) {
                part_m[ml_off] = (m[hq][r] > -INFINITY) ? (m[hq][r] * kLn2) : -INFINITY;
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Tensor Core (mma.m16n8k16, SM80+) FlashAttention-2 prefill for Q4_1 (IS_NVFP4=false) and NVFP4 (IS_NVFP4=true).
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
template <bool IS_NVFP4>
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill_qad(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const bool row_ok = (row < T);
    const int stride = IS_NVFP4 ? kv_nvfp4_stride(n_kv, head_dim) : kv_q4_1_stride(n_kv, head_dim);
    const int b_base = IS_NVFP4 ? (kv_h * (head_dim >> 4)) : (kv_h * (head_dim >> 5));

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;
            const int lc = idx & 15;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 8;
            float4 kf0, kf1, vf0, vf1;
            if constexpr (IS_NVFP4) {
                const int blk_idx = b_base + (elem0 >> 4);
                const int j0 = elem0 & 15;
                const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * 9;
                const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * 9;
                kf0 = kv_nvfp4_ld4(kblk, j0);
                kf1 = kv_nvfp4_ld4(kblk, j0 + 4);
                vf0 = kv_nvfp4_ld4(vblk, j0);
                vf1 = kv_nvfp4_ld4(vblk, j0 + 4);
            } else {
                const int blk_idx = b_base + (elem0 >> 5);
                const int j0 = elem0 & 31;
                const uint8_t* kblk = cache_k + static_cast<size_t>(slot) * stride + blk_idx * 20;
                const uint8_t* vblk = cache_v + static_cast<size_t>(slot) * stride + blk_idx * 20;
                kf0 = kv_q4_1_ld4(kblk, j0);
                kf1 = kv_q4_1_ld4(kblk, j0 + 4);
                vf0 = kv_q4_1_ld4(vblk, j0);
                vf1 = kv_q4_1_ld4(vblk, j0 + 4);
            }
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 0]) = __floats2half2_rn(kf0.x, kf0.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 2]) = __floats2half2_rn(kf0.z, kf0.w);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 4]) = __floats2half2_rn(kf1.x, kf1.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 6]) = __floats2half2_rn(kf1.z, kf1.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 0]) = __floats2half2_rn(vf0.x, vf0.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 2]) = __floats2half2_rn(vf0.z, vf0.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 4]) = __floats2half2_rn(vf1.x, vf1.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 6]) = __floats2half2_rn(vf1.z, vf1.w);
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base < kt_len) {
                    const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                    const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                    const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                    const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                    const int kv0 = k_base + tig * 2;
                    const int kv1 = kv0 + 8;
                    const bool ok_kv0 = (kv0 + 1 < kt_len);
                    const bool ok_kv0_single = (kv0 < kt_len);
                    const bool ok_kv1 = (kv1 + 1 < kt_len);
                    const bool ok_kv1_single = (kv1 < kt_len);
                    const __half zero_h = __float2half(0.0f);
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const int d_col = dt * 8 + g;
                        const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                                   : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                        const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                                   : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                        mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// Non-TC FlashAttention prefill for Q4_1 / NVFP4 (SM70/SM75 compatible).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
template <bool IS_NVFP4, bool RegisterQ = false>
__global__ void __launch_bounds__(256, 1) k_gqa_flash_prefill_qad(
    const float* __restrict__ q,
    const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv;
    const int h_base = kv_h * group + h_half;

    const int w_row = warp >> 1;
    const int row = row_base + w_row;
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);
    const int stride = IS_NVFP4 ? kv_nvfp4_stride(n_kv, head_dim) : kv_q4_1_stride(n_kv, head_dim);
    const int b_base = IS_NVFP4 ? (kv_h * (head_dim >> 4)) : (kv_h * (head_dim >> 5));

    // The register specialization removes the 16 KiB query tile from LDS.
    __shared__ float s_q[4][8][128];
    float q_reg[4][4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int idx = lane + d * 32;
                if constexpr (RegisterQ) q_reg[j][d] = qr[idx];
                else s_q[w_row][h_sub + j][idx] = qr[idx];
            }
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const int elem0 = lc * 4;
            float4 kf, vf;
            if constexpr (IS_NVFP4) {
                const int blk_idx = b_base + (elem0 >> 4);
                const int j0 = elem0 & 15;
                kf = kv_nvfp4_ld4(cache_k + static_cast<size_t>(slot) * stride + blk_idx * 9, j0);
                vf = kv_nvfp4_ld4(cache_v + static_cast<size_t>(slot) * stride + blk_idx * 9, j0);
            } else {
                const int blk_idx = b_base + (elem0 >> 5);
                const int j0 = elem0 & 31;
                kf = kv_q4_1_ld4(cache_k + static_cast<size_t>(slot) * stride + blk_idx * 20, j0);
                vf = kv_q4_1_ld4(cache_v + static_cast<size_t>(slot) * stride + blk_idx * 20, j0);
            }
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 0]) = __floats2half2_rn(kf.x, kf.y);
            *reinterpret_cast<__half2*>(&s_k[lt][elem0 + 2]) = __floats2half2_rn(kf.z, kf.w);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 0]) = __floats2half2_rn(vf.x, vf.y);
            *reinterpret_cast<__half2*>(&s_v[lt][elem0 + 2]) = __floats2half2_rn(vf.z, vf.w);
        }
        __syncthreads();

        if (row_ok) {
#pragma unroll 1
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = RegisterQ ? q_reg[j][0] : s_q[w_row][h_sub + j][lane];
                    const float q1 = RegisterQ ? q_reg[j][1] : s_q[w_row][h_sub + j][lane + 32];
                    const float q2 = RegisterQ ? q_reg[j][2] : s_q[w_row][h_sub + j][lane + 64];
                    const float q3 = RegisterQ ? q_reg[j][3] : s_q[w_row][h_sub + j][lane + 96];
                    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = fmaf(o0[j], alpha, p * v0);
                    o1[j] = fmaf(o1[j], alpha, p * v1);
                    o2[j] = fmaf(o2[j], alpha, p * v2);
                    o3[j] = fmaf(o3[j], alpha, p * v3);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

inline void launch_gqa_flash_prefill_q4_1(
    const float* q, const uint8_t* cache_k, const uint8_t* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, cudaStream_t stream) {
    if (sm_major >= 8 && n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_tc_prefill_qad<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv)), 128, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else if (n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_prefill_qad<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * n_kv)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else {
        k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale);
    }
}

inline void launch_gqa_flash_prefill_nvfp4(
    const float* q, const uint8_t* cache_k, const uint8_t* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int sm_major, cudaStream_t stream) {
    if (sm_major >= 8 && n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_tc_prefill_qad<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv)), 128, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else if (n_head == 32 && n_kv == 2 && head_dim == 128) {
        k_gqa_flash_prefill_qad<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * n_kv)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale);
    } else {
        k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, n_head, n_kv, head_dim, sw_win, kv_cap, true, scale);
    }
}

// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Each warp handles 1 query token across all 16 query heads (M=16) simultaneously, keeping Q and P in registers.
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int tig = lane & 3;  // 0..3

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const int row = row_base + warp;
    const bool row_ok = (row < T);

    // Load Q[16 heads, 128 dims] into packed half2 registers: 8 K-chunks of 16, 4 regs/chunk
    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f; // m0 for head g, m1 for head g+8
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    const int kv_mask = sw_pow2_mask(kv_cap);
    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;   // 0..31
            const int lc = idx & 15;   // 0..15 -> 8 halfs each = 128
            const int t_abs = kt0 + lt;
            const int slot = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8;
            *reinterpret_cast<uint4*>(&s_k[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_k + kv_off);
            *reinterpret_cast<uint4*>(&s_v[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            // Compute S = Q * K^T for up to 32 KV tokens (4 N-tiles of 8)
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            // Apply scale + causal/sliding mask and find row-wise max across all 32 tokens
            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulators
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            // Compute O += P * V for 2 K-chunks of 16 KV tokens (kt=0..15, kt=16..31)
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

__global__ void k_attn_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                         float* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_swiglu_inplace(float* __restrict__ gate_io, const float* __restrict__ up, int total) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total >> 2;
    if (idx4 < n4) {
        float4 g = reinterpret_cast<const float4*>(gate_io)[idx4];
        const float4 u = reinterpret_cast<const float4*>(up)[idx4];
        g.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        g.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        g.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        g.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        reinterpret_cast<float4*>(gate_io)[idx4] = g;
    } else if (idx4 == n4) {
        for (int i = n4 << 2; i < total; ++i) {
            const float g = gate_io[i];
            gate_io[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}

__global__ void k_fill_mask_rows(float* __restrict__ df_x, const float* __restrict__ mask_emb, int M, int H) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int h4 = H >> 2;
    if (idx4 < h4) {
        const float4 mv = __ldg(reinterpret_cast<const float4*>(mask_emb) + idx4);
        for (int r = 1; r < M; ++r) {
            reinterpret_cast<float4*>(df_x + static_cast<size_t>(r) * H)[idx4] = mv;
        }
    }
}

// Scatter B anchor embeddings [B, H] into df_x[b * M + 0, H] and fill df_x[b * M + 1..M-1, H] with mask_emb.
// Grid: ((H/4 + 255) / 256, B), Block: 256.
__global__ void k_init_df_x_batched(
    const float* __restrict__ anchors_f32, // [B, H]
    const float* __restrict__ mask_emb,    // [H]
    float* __restrict__ df_x,              // [B * M, H]
    int M, int H) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    const int h4 = H >> 2;
    if (idx4 < h4) {
        const float4 av = reinterpret_cast<const float4*>(anchors_f32 + static_cast<size_t>(b) * H)[idx4];
        const float4 mv = __ldg(reinterpret_cast<const float4*>(mask_emb) + idx4);
        const size_t base = static_cast<size_t>(b) * static_cast<size_t>(M) * static_cast<size_t>(H);
        reinterpret_cast<float4*>(df_x + base)[idx4] = av;
        for (int r = 1; r < M; ++r) {
            reinterpret_cast<float4*>(df_x + base + static_cast<size_t>(r) * H)[idx4] = mv;
        }
    }
}

// Compact arbitrary selected rows [src_rows[i]] of width row_floats into contiguous dst[i].
// Grid: ((row_floats/4 + 255) / 256, count), Block: 256.
__global__ void k_compact_f32_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ d_src_rows,
    int row_floats) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_r = blockIdx.y;
    const int n4 = row_floats >> 2;
    if (idx4 < n4) {
        const int src_r = d_src_rows[out_r];
        if (src_r >= 0) {
            reinterpret_cast<float4*>(dst + static_cast<size_t>(out_r) * row_floats)[idx4] =
                reinterpret_cast<const float4*>(src + static_cast<size_t>(src_r) * row_floats)[idx4];
        }
    }
}

// Phase 3: Fused row compaction + exact 0-ULP Q8_1 quantization directly from w.taps -> w.q8_1!
// Eliminates 2.13 MiB write + 2.13 MiB read round-trip of compact_taps in ingest_draft_taps_batched!
// Grid: ((n_blks + 7) / 8, count), Block: 256 (8 warps = 8 x 32-elem Q8_1 blocks per CTA).
__global__ void __launch_bounds__(256) k_compact_f32_to_q8_1(
    const float* __restrict__ src,
    Q81BlockRaw* __restrict__ dst_q8_1,
    const int32_t* __restrict__ d_src_rows,
    int row_floats) {
    const int n_blks = row_floats >> 5;
    const int out_r = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int blk   = static_cast<int>(blockIdx.x) * 8 + warp;
    if (blk >= n_blks) return;
    const int src_r = d_src_rows[out_r];
    Q81BlockRaw* out_blk = dst_q8_1 + static_cast<size_t>(out_r) * n_blks + blk;
    if (src_r < 0) {
        out_blk->qs[lane] = 0;
        if (lane == 0) out_blk->ds = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        return;
    }
    const float v = __ldg(src + static_cast<size_t>(src_r) * row_floats + (blk << 5) + lane);
    float amax = fabsf(v);
    float sum  = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(v * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    out_blk->qs[lane] = q;
    if (lane == 0) {
        out_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = glimmer_f32_to_bf16(src[i]);
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

// Greedy argmax over vocab for T rows. Grid: (T), Block: 256
__global__ void k_argmax(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
    }
}

__global__ void k_dflash_conv(const float* __restrict__ x, const float* __restrict__ delta,
                              const float* __restrict__ base, float* __restrict__ y,
                              int rows, int H, int side) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= rows || c >= H) return;
    const size_t i = static_cast<size_t>(b) * H + c;
    const float* d = delta + static_cast<size_t>(b) * 1664 + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    y[i] = a + p;
}

// Parallel GPU temperature sampling per row (eliminates 13 MB D2H copy + CPU sort in DFlash-2 verify).
// Grid: (count), Block: 256
__global__ void k_sample_logits(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                int vocab, float inv_temp, float min_p, uint64_t seed) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_buf[8];

    // 1) Exact row max
    float mx = -1e30f;
    for (int i = tid; i < vocab; i += blockDim.x) mx = fmaxf(mx, lr[i]);
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_buf[0] = fm;
    }
    __syncthreads();
    const float row_max = s_buf[0];
    __syncthreads();
    const float min_logit = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -1e30f;

    // 2) Exact sum of exp((v - max) * inv_temp)
    float sum = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v >= min_logit) sum += expf((v - row_max) * inv_temp);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float fs = 0.0f;
        for (int w = 0; w < 8; ++w) fs += s_buf[w];
        s_buf[0] = fs;
    }
    __syncthreads();
    const float total_sum = s_buf[0];

    // 3) Deterministic SplitMix64 uniform draw in [0, total_sum)
    if (tid == 0) {
        uint64_t z = seed + static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        s_buf[1] = u * total_sum;
        s_buf[2] = 0.0f; // running prefix
    }
    __syncthreads();
    const float target = s_buf[1];

    // 4) Block-level chunked CDF scan (256 elements per step)
    __shared__ float s_chunk[256];
    __shared__ int s_done;
    __shared__ int s_last_pos;
    if (tid == 0) {
        s_done = 0;
        s_last_pos = -1;
    }
    __syncthreads();

    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        float w = 0.0f;
        if (i < vocab) {
            const float v = lr[i];
            if (v >= min_logit) w = expf((v - row_max) * inv_temp);
        }
        s_chunk[tid] = w;
        __syncthreads();
        if (tid == 0) {
            float acc = s_buf[2];
            for (int k = 0; k < 256; ++k) {
                const int idx = base + k;
                if (idx >= vocab) break;
                const float wk = s_chunk[k];
                if (wk > 0.0f) {
                    s_last_pos = idx;
                    acc += wk;
                    if (acc > target) {
                        out_ids[row] = idx;
                        s_done = 1;
                        break;
                    }
                }
            }
            s_buf[2] = acc;
        }
        __syncthreads();
        if (s_done) return;
    }
    if (tid == 0) out_ids[row] = (s_last_pos >= 0) ? s_last_pos : 0;
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i];
}

struct DraftCand {
    float score;
    int32_t id;
};

// 2-stage vectorized exact argmax over vocab for T rows.
// Stage 1: Grid (splits, T), Block 256 (float4 LDG.128 across 256..320 CTAs).
// Stage 2: Grid (T), Block 32 (single-warp exact reduction, bitwise identical tie-breaking).
__global__ void __launch_bounds__(256) k_argmax_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part, int vocab, int splits) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
        const float4 v = __ldg(lr4 + i4);
        const int base = i4 << 2;
        if (!isnan(v.x) && (v.x > best_v || (v.x == best_v && base < best_i))) { best_v = v.x; best_i = base; }
        if (!isnan(v.y) && (v.y > best_v || (v.y == best_v && base + 1 < best_i))) { best_v = v.y; best_i = base + 1; }
        if (!isnan(v.z) && (v.z > best_v || (v.z == best_v && base + 2 < best_i))) { best_v = v.z; best_i = base + 2; }
        if (!isnan(v.w) && (v.w > best_v || (v.w == best_v && base + 3 < best_i))) { best_v = v.w; best_i = base + 3; }
    }
    if (sp == splits - 1) {
        for (int i = (v4 << 2) + tid; i < vocab; i += 256) {
            const float v = lr[i];
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? s_val[lane] : -INFINITY;
        int fi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            part[row * splits + sp] = {fv, fi};
        }
    }
}

__global__ void __launch_bounds__(32) k_argmax_s2(
    const DraftCand* __restrict__ part, int32_t* __restrict__ out_ids, int splits, int vocab) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float fv = (lane < splits) ? part[row * splits + lane].score : -INFINITY;
    int fi = (lane < splits) ? part[row * splits + lane].id : 0x7fffffff;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
        const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
}

// 2-stage vectorized exact Top-16 over vocab for 15 draft rows.
// Stage 1: Grid (16, 15) = 240 CTAs, Block 256. float4 LDG.128 + ballot-gated warp Top-16.
// Stage 2: Grid (15), Block 32. 16-way parallel warp merge of 16 sorted lists -> exact global Top-16.
// Validity is tracked via per-split candidate counts (part_cnt) so empty/all-NaN slots use {-INFINITY, 0}
// and never emit invalid sentinel token IDs.
__global__ void __launch_bounds__(256) k_topk16_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    uint8_t* __restrict__ part_cnt, int vocab, int splits) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    auto insert_cand = [&](float cv, int ci, float& thresh, int& last_id, uint8_t& cnt) {
        if (isnan(cv)) return;
        const bool enters = (cnt < 16) || (cv > thresh) || (cv == thresh && ci < last_id);
        if (enters) {
            if (lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) {
                    w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                } else {
                    pos = 16;
                }
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    };

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);
    const float4* lr4 = reinterpret_cast<const float4*>(lr);

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base4 = s4; base4 < e4; base4 += 256) {
        const int i4 = base4 + tid;
        float4 v = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (i4 < e4) v = __ldg(lr4 + i4);
        const bool not_full = (cnt < 16);
        const int id0 = i4 << 2;
        const bool ok0 = !isnan(v.x) && (not_full || v.x > thresh || (v.x == thresh && id0 < last_id));
        const bool ok1 = !isnan(v.y) && (not_full || v.y > thresh || (v.y == thresh && (id0 + 1) < last_id));
        const bool ok2 = !isnan(v.z) && (not_full || v.z > thresh || (v.z == thresh && (id0 + 2) < last_id));
        const bool ok3 = !isnan(v.w) && (not_full || v.w > thresh || (v.w == thresh && (id0 + 3) < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, (i4 < e4) && (ok0 || ok1 || ok2 || ok3));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int ci0 = (base4 + warp * 32 + src) << 2;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float lane_v = (j == 0) ? v.x : ((j == 1) ? v.y : ((j == 2) ? v.z : v.w));
                const float cv = __shfl_sync(0xffffffffu, lane_v, src);
                insert_cand(cv, ci0 + j, thresh, last_id, cnt);
            }
        }
    }
    if (sp == splits - 1 && (vocab & 3) != 0) {
        const int i = (v4 << 2) + tid;
        const float v = (i < vocab) ? lr[i] : -INFINITY;
        const bool not_full = (cnt < 16);
        unsigned int mask = __ballot_sync(
            0xffffffffu, (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id)));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = (v4 << 2) + warp * 32 + src;
            insert_cand(cv, ci, thresh, last_id, cnt);
        }
    }
    __syncthreads();

    // 8-lane parallel warp merge of 8 sorted top-16 lists into part[(row * splits + sp) * 16 + 0..15]
    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        DraftCand* dst = part + (row * splits + sp) * 16;
        uint8_t merged_cnt = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                if (bval) {
                    dst[k] = {bv, bi};
                    ++merged_cnt;
                } else {
                    dst[k] = {-INFINITY, 0};
                }
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0) part_cnt[row * splits + sp] = merged_cnt;
    }
}

__global__ void __launch_bounds__(32) k_topk16_s2(
    const DraftCand* __restrict__ part, const uint8_t* __restrict__ part_cnt,
    DraftCand* __restrict__ out, int splits, int vocab, uint8_t* __restrict__ out_cnt = nullptr) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const DraftCand* my_list = (lane < splits) ? (part + (row * splits + lane) * 16) : nullptr;
    const int my_cnt = (lane < splits) ? static_cast<int>(part_cnt[row * splits + lane]) : 0;
    int ptr = 0;
    bool cur_valid = (my_list != nullptr) && (ptr < my_cnt);
    DraftCand cur = cur_valid ? my_list[0] : DraftCand{-INFINITY, 0};
    uint8_t valid_n = 0;
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        int bval = cur_valid ? 1 : 0;
        float bv = cur.score;
        int bi = cur.id;
        int bs = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                bval = oval; bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) {
            const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
            out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
            if (valid) ++valid_n;
        }
        if (bval && cur_valid && lane == bs) {
            ++ptr;
            cur_valid = (ptr < my_cnt);
            cur = cur_valid ? my_list[ptr] : DraftCand{-INFINITY, 0};
        }
    }
    if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
}

// Single-pass exact Top-16 per row over vocab for 15 draft rows (rows 0..14 of logits[15, vocab]).
// Uses warp-ballot threshold gating: 99.98%+ of logits skip insertion, collapsing 16 scans into 1.
// Grid: (15), Block: 256
__global__ void k_topk16(const float* __restrict__ logits, DraftCand* __restrict__ out,
                         int vocab, uint8_t* __restrict__ out_cnt = nullptr) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base = 0; base < vocab; base += blockDim.x) {
        const int i = base + tid;
        const float v = (i < vocab) ? lr[i] : -INFINITY;
        const bool not_full = (cnt < 16);
        const bool hit = (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            // Drain all lanes above current warp threshold in deterministic lane order
            while (mask) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float cv = __shfl_sync(0xffffffffu, v, src);
                const int ci = base + warp * 32 + src;
                if ((cnt < 16 || cv > thresh || (cv == thresh && ci < last_id)) && lane == 0) {
                    DraftCand* wc = w_cand[warp];
                    const int cur_n = static_cast<int>(w_cnt[warp]);
                    int pos = cur_n;
                    if (cur_n < 16) {
                        w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                    } else {
                        pos = 16;
                    }
                    while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                        if (pos < 16) wc[pos] = wc[pos - 1];
                        --pos;
                    }
                    if (pos < 16) wc[pos] = {cv, ci};
                }
                __syncwarp();
                cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
                if (cnt == 16) {
                    thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                    last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
                }
            }
        }
    }
    __syncthreads();

    // 8-lane parallel warp merge of 8 sorted top-16 lists into out[row * 16 + 0..15] (zero local memory).
    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        uint8_t valid_n = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
                out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
                if (valid) ++valid_n;
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
    }
}

// Bilinear selector scoring: Grid: (32, 15), Block: 256 (8 warps per block, 256 pairs per row)
__global__ void k_dflash_pairs(const __nv_bfloat16* __restrict__ pred_cb,
                               const __nv_bfloat16* __restrict__ succ_cb,
                               const DraftCand* __restrict__ cand,
                               const float* __restrict__ gate,
                               float* __restrict__ scores,
                               int anchor_id, int rank) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int pred_id = row ? cand[(row - 1) * 16 + (j >> 4)].id : anchor_id;
    const DraftCand succ = cand[row * 16 + (j & 15)];

    float v = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        const float a = glimmer_bf16_to_f32(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[row * rank + k];
        v = fmaf(a, glimmer_bf16_to_f32(succ_cb[static_cast<size_t>(succ.id) * rank + k]), v);
    }
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) scores[row * 256 + j] = succ.score + v;
}

// Parallel 16-lane argmax across each of the 15 draft rows (launch with <<<1, 32>>>).
__global__ void k_dflash_choose(const DraftCand* __restrict__ cand, const float* __restrict__ scores,
                                int32_t* __restrict__ out_ids, int anchor_id) {
    const int lane = threadIdx.x & 31;
    int last = 0;
    if (lane == 0) out_ids[0] = anchor_id;
    for (int r = 0; r < 15; ++r) {
        const float* a = scores + 256 * r + 16 * last;
        const DraftCand* c = cand + 16 * r;
        float bv = (lane < 16) ? a[lane] : -1e30f;
        int bi = (lane < 16) ? lane : 0;
        int bid = (lane < 16) ? c[lane].id : 0x7fffffff;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov; bi = oi; bid = oid;
            }
        }
        if (lane == 0) out_ids[r + 1] = bid;
        last = __shfl_sync(0xffffffffu, bi, 0);
    }
}

// Inline Philox-4x32-10 PRNG (zero extra headers).
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, ctr.x), lo0 = M0 * ctr.x;
        const uint32_t hi1 = __umulhi(M1, ctr.z), lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0; key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u01_from_u32(uint32_t x) {
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f); // [0, 1)
}

// Parallel 32-lane insertion into a warp-owned sorted descending Top-K array (K <= 64).
__device__ __forceinline__ void warp_insert_top64(
    DraftCand* arr, int K, float cv, int cid, float& thresh, int& last_id) {
    const int lane = threadIdx.x & 31;
    if (cv < thresh || (cv == thresh && cid >= last_id)) return;

    const DraftCand a0 = arr[lane];
    const DraftCand a1 = arr[lane + 32];
    const bool bef0 = (lane < K) && (a0.score > cv || (a0.score == cv && a0.id < cid));
    const bool bef1 = (lane + 32 < K) && (a1.score > cv || (a1.score == cv && a1.id < cid));
    const int pos = __popc(__ballot_sync(0xffffffffu, bef0)) +
                    __popc(__ballot_sync(0xffffffffu, bef1));
    if (pos >= K) return;

    const float prev0_s  = __shfl_up_sync(0xffffffffu, a0.score, 1);
    const int   prev0_i  = __shfl_up_sync(0xffffffffu, a0.id, 1);
    const float prev1_s  = __shfl_up_sync(0xffffffffu, a1.score, 1);
    const int   prev1_i  = __shfl_up_sync(0xffffffffu, a1.id, 1);
    const float bridge_s = __shfl_sync(0xffffffffu, a0.score, 31);
    const int   bridge_i = __shfl_sync(0xffffffffu, a0.id, 31);

    __syncwarp();
    if (lane == pos) {
        arr[lane] = DraftCand{cv, cid};
    } else if (lane > pos && lane < K) {
        arr[lane] = DraftCand{prev0_s, prev0_i};
    }
    const int idx1 = lane + 32;
    if (idx1 == pos) {
        arr[idx1] = DraftCand{cv, cid};
    } else if (idx1 > pos && idx1 < K) {
        arr[idx1] = (lane == 0) ? DraftCand{bridge_s, bridge_i} : DraftCand{prev1_s, prev1_i};
    }
    __syncwarp();

    const DraftCand tail = arr[K - 1];
    thresh = tail.score;
    last_id = tail.id;
}

// Single-pass vectorized Top-K extraction (1 <= K <= 64) into s_wtop[0][0..K-1].
// Replaces ~50 full-vocab binary-search HBM scans with 1 coalesced LDG.128 scan.
__device__ __forceinline__ void block_extract_top64(
    const float* __restrict__ lr, int vocab, int K, DraftCand s_wtop[8][64]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    s_wtop[warp][lane] = DraftCand{-INFINITY, 0x7fffffff};
    s_wtop[warp][lane + 32] = DraftCand{-INFINITY, 0x7fffffff};
    __syncwarp();

    float thresh = -INFINITY;
    int last_id = 0x7fffffff;

    auto feed_val = [&](float v, int idx) {
        const bool hit = (idx < vocab) && !isnan(v) && ((v > thresh) || (v == thresh && idx < last_id));
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int cid = __shfl_sync(0xffffffffu, idx, src);
            warp_insert_top64(s_wtop[warp], K, cv, cid, thresh, last_id);
        }
    };

    const bool aligned4 = ((vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0);
    if (aligned4) {
        const int n4 = vocab >> 2;
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int base = 0; base < n4; base += 256) {
            const int i4 = base + tid;
            const float4 v4 = (i4 < n4)
                ? __ldg(lr4 + i4)
                : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const int id0 = i4 << 2;
            feed_val(v4.x, id0);
            feed_val(v4.y, id0 + 1);
            feed_val(v4.z, id0 + 2);
            feed_val(v4.w, id0 + 3);
        }
    } else {
        for (int base = 0; base < vocab; base += 256) {
            const int i = base + tid;
            const float v = (i < vocab) ? __ldg(lr + i) : -INFINITY;
            feed_val(v, i);
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll 1
        for (int w = 1; w < 8; ++w) {
#pragma unroll 1
            for (int j = 0; j < K; ++j) {
                const DraftCand c = s_wtop[w][j];
                if (c.score < thresh || (c.score == thresh && c.id >= last_id)) break;
                warp_insert_top64(s_wtop[0], K, c.score, c.id, thresh, last_id);
            }
        }
    }
    __syncthreads();
}

// Order-preserving IEEE-754 float <-> uint32_t mapping for exact finite/infinite bisection.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

// Positive-infinity-safe unnormalized softmax weights:
// if row_max is +inf, assign weight 1 to +inf logits and 0 elsewhere (avoiding +inf - +inf = NaN).
__device__ __forceinline__ float safe_logit_weight_f(float v, float row_max, float inv_temp) {
    if (isnan(v)) return 0.0f;
    if (isinf(row_max) && row_max > 0.0f) {
        return (isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
    }
    return expf((v - row_max) * inv_temp);
}

__device__ __forceinline__ double safe_logit_weight_d(float v, float row_max, double inv_td) {
    if (isnan(v)) return 0.0;
    if (isinf(row_max) && row_max > 0.0f) {
        return (isinf(v) && v > 0.0f) ? 1.0 : 0.0;
    }
    return exp((static_cast<double>(v) - static_cast<double>(row_max)) * inv_td);
}

// Exact 256-bit fixed-point accumulator (LSB = 2^-149) for float weights in [0, 1].
// Strictly commutative and associative across serial Top-64 and parallel fallback reductions.
// Uses 4 scalar limbs (w0..w3) with fully unrolled register ops -> 0 bytes local/stack spill.
struct ExactWeightSum {
    uint64_t w0, w1, w2, w3;
};

__device__ __forceinline__ ExactWeightSum exact_weight_zero() {
    return ExactWeightSum{0ULL, 0ULL, 0ULL, 0ULL};
}

__device__ __forceinline__ bool exact_weight_nonzero(const ExactWeightSum& a) {
    return (a.w0 | a.w1 | a.w2 | a.w3) != 0ULL;
}

__device__ __forceinline__ void exact_weight_add_acc(ExactWeightSum& dst, const ExactWeightSum& src) {
    const uint64_t s0 = dst.w0 + src.w0;
    const uint64_t c0 = (s0 < dst.w0) ? 1ULL : 0ULL;
    dst.w0 = s0;

    const uint64_t t1 = dst.w1 + src.w1;
    const uint64_t c1a = (t1 < dst.w1) ? 1ULL : 0ULL;
    const uint64_t s1 = t1 + c0;
    const uint64_t c1b = (s1 < t1) ? 1ULL : 0ULL;
    dst.w1 = s1;
    const uint64_t c1 = c1a + c1b;

    const uint64_t t2 = dst.w2 + src.w2;
    const uint64_t c2a = (t2 < dst.w2) ? 1ULL : 0ULL;
    const uint64_t s2 = t2 + c1;
    const uint64_t c2b = (s2 < t2) ? 1ULL : 0ULL;
    dst.w2 = s2;
    const uint64_t c2 = c2a + c2b;

    dst.w3 = dst.w3 + src.w3 + c2;
}

__device__ __forceinline__ void exact_weight_add_f(ExactWeightSum& dst, float val) {
    if (!(val > 0.0f)) return;
    if (val >= 1.0f) {
        // 1.0f = 2^149 * 2^-149 -> limb 2, bit 21 (149 = 2 * 64 + 21).
        const uint64_t s2 = dst.w2 + (1ULL << 21);
        const uint64_t c2 = (s2 < dst.w2) ? 1ULL : 0ULL;
        dst.w2 = s2;
        dst.w3 += c2;
        return;
    }
    const uint32_t bits = __float_as_uint(val);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint64_t sig = (exp == 0) ? static_cast<uint64_t>(mant) : static_cast<uint64_t>(0x800000u | mant);
    const int bit = (exp == 0) ? 0 : (exp - 1);
    const int idx = bit >> 6; // strictly 0 or 1 for 0 < val < 1.0f
    const int sh = bit & 63;
    const uint64_t lo = sig << sh;
    const uint64_t hi = (sh > 40) ? (sig >> (64 - sh)) : 0ULL;

    const uint64_t a0 = (idx == 0) ? lo : 0ULL;
    const uint64_t a1 = (idx == 1) ? lo : ((idx == 0) ? hi : 0ULL);
    const uint64_t a2 = (idx == 2) ? lo : ((idx == 1) ? hi : 0ULL);
    const uint64_t a3 = (idx == 3) ? lo : ((idx == 2) ? hi : 0ULL);

    const uint64_t s0 = dst.w0 + a0;
    const uint64_t c0 = (s0 < dst.w0) ? 1ULL : 0ULL;
    dst.w0 = s0;

    const uint64_t t1 = dst.w1 + a1;
    const uint64_t c1a = (t1 < dst.w1) ? 1ULL : 0ULL;
    const uint64_t s1 = t1 + c0;
    const uint64_t c1b = (s1 < t1) ? 1ULL : 0ULL;
    dst.w1 = s1;
    const uint64_t c1 = c1a + c1b;

    const uint64_t t2 = dst.w2 + a2;
    const uint64_t c2a = (t2 < dst.w2) ? 1ULL : 0ULL;
    const uint64_t s2 = t2 + c1;
    const uint64_t c2b = (s2 < t2) ? 1ULL : 0ULL;
    dst.w2 = s2;
    const uint64_t c2 = c2a + c2b;

    dst.w3 = dst.w3 + a3 + c2;
}

__device__ __forceinline__ bool exact_weight_ge_top_p(
    const ExactWeightSum& cum, const ExactWeightSum& z, float top_p) {
    const float tp = fmaxf(1e-6f, top_p);
    if (tp >= 1.0f) {
        if (cum.w3 != z.w3) return cum.w3 > z.w3;
        if (cum.w2 != z.w2) return cum.w2 > z.w2;
        if (cum.w1 != z.w1) return cum.w1 > z.w1;
        return cum.w0 >= z.w0;
    }
    const uint32_t bits = __float_as_uint(tp);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu); // [107, 126] since 1e-6f <= tp < 1.0f
    const uint64_t tp_sig = static_cast<uint64_t>(0x800000u | (bits & 0x7FFFFFu));
    const int lsh = 150 - exp; // [24, 43]: no shift-by-64 UB
    const int rsh = 64 - lsh;

    const uint64_t l0 = cum.w0 << lsh;
    const uint64_t l1 = (cum.w1 << lsh) | (cum.w0 >> rsh);
    const uint64_t l2 = (cum.w2 << lsh) | (cum.w1 >> rsh);
    const uint64_t l3 = (cum.w3 << lsh) | (cum.w2 >> rsh);
    const uint64_t l4 = cum.w3 >> rsh;

    const uint64_t r0 = z.w0 * tp_sig;
    uint64_t rcarry = __umul64hi(z.w0, tp_sig);

    const uint64_t p1 = z.w1 * tp_sig;
    const uint64_t h1 = __umul64hi(z.w1, tp_sig);
    const uint64_t r1 = p1 + rcarry;
    rcarry = h1 + ((r1 < p1) ? 1ULL : 0ULL);

    const uint64_t p2 = z.w2 * tp_sig;
    const uint64_t h2 = __umul64hi(z.w2, tp_sig);
    const uint64_t r2 = p2 + rcarry;
    rcarry = h2 + ((r2 < p2) ? 1ULL : 0ULL);

    const uint64_t p3 = z.w3 * tp_sig;
    const uint64_t h3 = __umul64hi(z.w3, tp_sig);
    const uint64_t r3 = p3 + rcarry;
    const uint64_t r4 = h3 + ((r3 < p3) ? 1ULL : 0ULL);

    if (l4 != r4) return l4 > r4;
    if (l3 != r3) return l3 > r3;
    if (l2 != r2) return l2 > r2;
    if (l1 != r1) return l1 > r1;
    return l0 >= r0;
}

__device__ __forceinline__ double exact_weight_to_double(const ExactWeightSum& a) {
    return static_cast<double>(a.w3) * 0x1p43 +
           static_cast<double>(a.w2) * 0x1p-21 +
           static_cast<double>(a.w1) * 0x1p-85 +
           static_cast<double>(a.w0) * 0x1p-149;
}

// Per-row parameters for k_sample_batch_gpu (supports mixed greedy + sampled batches in 1 launch).
struct alignas(8) BatchSampleParam {
    float inv_temp;   // <= 0.0f => greedy argmax; > 0.0f => 1.0f / temperature
    float top_p;
    float min_p;
    int top_k;
    uint64_t seed;
};

// Per-row parameters for k_verify_batch_spec_gpu (heterogeneous batched speculative verify:
// supports greedy, one-hot suffix/DFlash, AND full 16-candidate stochastic Leviathan DFlash-2).
struct alignas(8) BatchSpecVerifyParam {
    float inv_temp;      // <= 0.0f => greedy argmax; > 0.0f => 1.0f / temperature
    float top_p;
    float min_p;
    int top_k;
    int32_t draft_tok;   // >= 0 => draft token to verify; < 0 => pure sample (bonus/last row)
    uint64_t seed;
    int32_t cand_row = -1; // >= 0 => index into cand_ids/cand_q [cand_row*16..+15]; < 0 => one-hot
};

// Device-resident sampling parameters for stochastic temperature-matched DFlash-2 proposal
// inside CUDA/HIP Graph graph_draft (updated via 24-byte H2D async copy before replay).
struct alignas(8) DraftSampleState {
    uint64_t seed;
    uint32_t step_idx;
    float inv_temp;      // <= 0.0f => deterministic argmax + one-hot (unchanged greedy)
    float top_p;         // (0, 1] optional top-p truncation over the <=16 candidates
    float min_p;         // [0, 1) optional min-p truncation over the <=16 candidates
};

struct LeviathanSmem {
    float s_buf[8];
    float s_res;
    int s_ires;
    double s_dbuf[8];
    double s_dres;
    ExactWeightSum s_ewbuf[8];
    ExactWeightSum s_ewres;
    double s_acc;
    int s_ihit[8];
    int s_ipos[8];
    int32_t s_hit_id;
    int32_t s_last_pos;
    int32_t s_q_id[16];
    float s_q_val[16];
    DraftCand s_wtop[8][64];
    float s_prob[64];
};

// Phase 4A: Online Full-Information DFlash temp_scale Calibration (exact Rao-Blackwellized E[accept] = sum min(p, q_theta)).
static constexpr int kOnlineCalN = 8;
__host__ __device__ __forceinline__ constexpr float online_cal_scale(int k) noexcept {
    switch (k) {
        case 0: return 0.45f;
        case 1: return 0.58f;
        case 2: return 0.70f;
        case 3: return 0.85f;
        case 4: return 1.00f;
        case 5: return 1.15f;
        case 6: return 1.35f;
        case 7: return 1.60f;
        default: return 1.00f;
    }
}

__device__ __forceinline__ void eval_online_cal_top64(
    const LeviathanSmem& sm,
    int n_keep, float inv_z,
    float s_tgt_p[16], float s_sc[16],
    bool valid_draft, float inv_temp, float top_p, float min_p,
    const float* __restrict__ cand_scores, int cand_row,
    int vocab, float* __restrict__ out_row) {
    const int tid = static_cast<int>(threadIdx.x);
    if (!valid_draft || cand_scores == nullptr || cand_row < 0 ||
        !(inv_temp > 0.0f && isfinite(inv_temp)) || n_keep <= 0 ||
        !(inv_z > 0.0f && isfinite(inv_z))) {
        if (tid < kOnlineCalN) out_row[tid] = -1.0f;
        return;
    }
    if (tid < 16) {
        const int32_t cid = sm.s_q_id[tid];
        float tp = 0.0f;
        if (cid >= 0 && cid < vocab) {
#pragma unroll 1
            for (int j = 0; j < n_keep; ++j) {
                if (sm.s_wtop[0][j].id == cid) {
                    tp = sm.s_prob[j] * inv_z;
                    break;
                }
            }
        }
        s_tgt_p[tid] = tp;
        s_sc[tid] = cand_scores[static_cast<size_t>(cand_row) * 16u + static_cast<size_t>(tid)];
    }
    __syncthreads();
    if (tid < kOnlineCalN) {
        const float theta = online_cal_scale(tid);
        const float inv_t_k = inv_temp / theta;
        float max_s = -INFINITY;
        int argmax_c = -1;
        int argmax_id = 0x7fffffff;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int32_t cid = sm.s_q_id[c];
            const float sc = s_sc[c];
            if (cid >= 0 && cid < vocab && !isnan(sc)) {
                if (argmax_c < 0 || sc > max_s || (sc == max_s && cid < argmax_id)) {
                    max_s = sc;
                    argmax_c = c;
                    argmax_id = cid;
                }
            }
        }
        if (argmax_c < 0 || max_s == -INFINITY) {
            out_row[tid] = -1.0f;
            return;
        }
        if (!isfinite(max_s)) {
            // +INFINITY score: matches select_cand16_step one-hot fallback on lowest-ID argmax_c.
            out_row[tid] = fminf(s_tgt_p[argmax_c], 1.0f);
            return;
        }
        const float min_cut = (min_p > 0.0f) ? (max_s + logf(min_p) / inv_t_k) : -INFINITY;
        float w[16];
        float tot_w = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int32_t cid = sm.s_q_id[c];
            const float sc = s_sc[c];
            const bool ok = (cid >= 0 && cid < vocab && isfinite(sc) && (sc >= min_cut || c == argmax_c));
            const float wc = ok ? safe_logit_weight_f(sc, max_s, inv_t_k) : 0.0f;
            w[c] = wc;
            tot_w += wc;
        }
        if (top_p > 0.0f && top_p < 1.0f && tot_w > 0.0f) {
            uint8_t ord[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) ord[c] = static_cast<uint8_t>(c);
#pragma unroll 1
            for (int i = 1; i < 16; ++i) {
                const uint8_t key = ord[i];
                const float kw = w[key];
                int j = i - 1;
                while (j >= 0 && (w[ord[j]] < kw || (w[ord[j]] == kw && ord[j] > key))) {
                    ord[j + 1] = ord[j];
                    --j;
                }
                ord[j + 1] = key;
            }
            float cum = 0.0f;
            const float cut = top_p * tot_w;
#pragma unroll 1
            for (int j = 0; j < 16; ++j) {
                const uint8_t idx = ord[j];
                const float wj = w[idx];
                const bool keep = (j == 0) || (wj > 0.0f && cum < cut);
                cum += wj;
                if (!keep) w[idx] = 0.0f;
            }
        }
        float z = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) z += w[c];
        float overlap = 0.0f;
        if (z > 0.0f) {
            const float inv_zk = 1.0f / z;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                overlap += fminf(s_tgt_p[c], w[c] * inv_zk);
            }
        } else {
            overlap = fminf(s_tgt_p[argmax_c], 1.0f);
        }
        out_row[tid] = overlap;
    }
}

__device__ __forceinline__ void verify_or_sample_leviathan_top64_finish(
    LeviathanSmem& sm,
    int row, bool has_draft, int32_t draft_x,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_accept,
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx,
    int* out_n_keep = nullptr, float* out_inv_z = nullptr) {
    auto& s_q_id = sm.s_q_id;
    auto& s_q_val = sm.s_q_val;
    auto& s_wtop = sm.s_wtop;
    auto& s_prob = sm.s_prob;

    auto lookup_q = [&](int32_t tok) {
        if (!has_draft) return 0.0f;
        float q_sum = 0.0f;
        for (int j = 0; j < 16; ++j) if (s_q_id[j] == tok) q_sum += s_q_val[j];
        return q_sum;
    };

    const float row_max = s_wtop[0][0].score;
    if (isnan(row_max) || row_max <= -INFINITY) {
        if (out_accept) out_accept[row] = 0;
        out_ids[row] = 0;
        return;
    }
    const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -INFINITY;
    int n_keep = 0;
    ExactWeightSum z = exact_weight_zero();
#pragma unroll 1
    for (int j = 0; j < top_k; ++j) {
        const DraftCand c = s_wtop[0][j];
        if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
        if (j > 0 && c.score < min_cut) break;
        const float pw = safe_logit_weight_f(c.score, row_max, inv_temp);
        s_prob[j] = pw;
        exact_weight_add_f(z, pw);
        ++n_keep;
    }
    if (top_p < 1.0f && exact_weight_nonzero(z) && n_keep > 1) {
        ExactWeightSum cum = exact_weight_zero();
        int keep_p = 0;
#pragma unroll 1
        for (int j = 0; j < n_keep; ++j) {
            exact_weight_add_f(cum, s_prob[j]);
            keep_p = j + 1;
            if (exact_weight_ge_top_p(cum, z, top_p)) break;
        }
        n_keep = keep_p;
        z = exact_weight_zero();
#pragma unroll 1
        for (int j = 0; j < n_keep; ++j) exact_weight_add_f(z, s_prob[j]);
    }
    const double z_d = exact_weight_to_double(z);
    const double inv_z = (z_d > 0.0) ? (1.0 / z_d) : 0.0;
    if (out_n_keep) *out_n_keep = n_keep;
    if (out_inv_z)  *out_inv_z  = static_cast<float>(inv_z);

    const uint4 r4 = philox4x32_10(
        make_uint4(static_cast<uint32_t>(row), step_idx, 0u, 0u),
        make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
    const float u_acc = u01_from_u32(r4.x);
    const float u_res = u01_from_u32(r4.y);

    const int32_t x = has_draft ? draft_x : -1;
    const float q_x = has_draft ? lookup_q(x) : 0.0f;
    float p_x = 0.0f;
    if (has_draft && x >= 0 && x < vocab) {
#pragma unroll 1
        for (int j = 0; j < n_keep; ++j) {
            if (s_wtop[0][j].id == x) { p_x = static_cast<float>(static_cast<double>(s_prob[j]) * inv_z); break; }
        }
    }
    const bool accepted = (has_draft && q_x > 0.0f && p_x > 0.0f && u_acc * q_x < p_x);
    if (out_accept) out_accept[row] = accepted ? 1 : 0;
    if (accepted) {
        out_ids[row] = x;
    } else {
        // Sort retained <=64 candidates by ascending token ID so residual CDF matches token-ID scan order.
#pragma unroll 1
        for (int a = 1; a < n_keep; ++a) {
            const DraftCand kc = s_wtop[0][a];
            const float kp = s_prob[a];
            int b = a - 1;
            while (b >= 0 && s_wtop[0][b].id > kc.id) {
                s_wtop[0][b + 1] = s_wtop[0][b];
                s_prob[b + 1] = s_prob[b];
                --b;
            }
            s_wtop[0][b + 1] = kc;
            s_prob[b + 1] = kp;
        }
        double z_res = 0.0;
        double z_tgt = 0.0;
#pragma unroll 1
        for (int j = 0; j < n_keep; ++j) {
            const double pv = static_cast<double>(s_prob[j]) * inv_z;
            z_tgt += pv;
            z_res += has_draft ? fmax(0.0, pv - static_cast<double>(lookup_q(s_wtop[0][j].id))) : pv;
        }
        const bool use_res = (has_draft && z_res > 1e-12);
        const double target = static_cast<double>(u_res) * (use_res ? z_res : z_tgt);
        double acc = 0.0;
        int32_t chosen = -1;
#pragma unroll 1
        for (int j = 0; j < n_keep; ++j) {
            const double pv = static_cast<double>(s_prob[j]) * inv_z;
            const double w = use_res ? fmax(0.0, pv - static_cast<double>(lookup_q(s_wtop[0][j].id))) : pv;
            if (w > 0.0) {
                chosen = s_wtop[0][j].id;
                acc += w;
                if (acc > target) break;
            }
        }
        out_ids[row] = (chosen >= 0) ? chosen : 0;
    }
}

__device__ __forceinline__ void verify_or_sample_leviathan_row(
    LeviathanSmem& sm,
    const float* __restrict__ logits,       // [count, vocab]
    const int32_t* __restrict__ draft_ids,  // [count] or nullptr
    const DraftCand* __restrict__ cand_ids, // [15, 16] or [K_tot, 16] or nullptr
    const float* __restrict__ cand_q,       // [15, 16] or [K_tot, 16] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count] or nullptr
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx,
    int32_t onehot_draft_tok = -1,
    int32_t cand_row_override = -1) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    auto& s_buf = sm.s_buf;
    auto& s_res = sm.s_res;
    auto& s_ires = sm.s_ires;
    auto& s_dbuf = sm.s_dbuf;
    auto& s_dres = sm.s_dres;
    auto& s_ewbuf = sm.s_ewbuf;
    auto& s_ewres = sm.s_ewres;
    auto& s_acc = sm.s_acc;
    auto& s_ihit = sm.s_ihit;
    auto& s_ipos = sm.s_ipos;
    auto& s_hit_id = sm.s_hit_id;
    auto& s_last_pos = sm.s_last_pos;
    auto& s_q_id = sm.s_q_id;
    auto& s_q_val = sm.s_q_val;
    auto& s_wtop = sm.s_wtop;

    const bool batch_multi_mode = (onehot_draft_tok >= 0 && cand_row_override >= 0 &&
                                   cand_ids != nullptr && cand_q != nullptr);
    const bool onehot_mode = (onehot_draft_tok >= 0 && !batch_multi_mode);
    const bool solo_suffix_onehot = (!onehot_mode && !batch_multi_mode &&
                                     draft_ids != nullptr && cand_ids == nullptr && cand_q == nullptr &&
                                     row < static_cast<int>(gridDim.x) - 1);
    const bool solo_multi_mode = (!onehot_mode && !batch_multi_mode &&
                                  draft_ids != nullptr && cand_ids != nullptr && cand_q != nullptr &&
                                  row < static_cast<int>(gridDim.x) - 1);
    const bool has_draft = batch_multi_mode || onehot_mode || solo_suffix_onehot || solo_multi_mode;
    const int32_t draft_x = (onehot_draft_tok >= 0) ? onehot_draft_tok
                          : (has_draft ? draft_ids[row + 1] : -1);
    if (tid < 16) {
        if (onehot_mode || solo_suffix_onehot) {
            s_q_id[tid]  = (tid == 0) ? draft_x : -1;
            s_q_val[tid] = (tid == 0) ? 1.0f    : 0.0f;
        } else if (batch_multi_mode) {
            s_q_id[tid]  = cand_ids[cand_row_override * 16 + tid].id;
            s_q_val[tid] = cand_q[cand_row_override * 16 + tid];
        } else if (solo_multi_mode) {
            s_q_id[tid]  = cand_ids[row * 16 + tid].id;
            s_q_val[tid] = cand_q[row * 16 + tid];
        } else {
            s_q_id[tid]  = -1;
            s_q_val[tid] = 0.0f;
        }
    }
    __syncthreads();

    auto lookup_q = [&](int32_t tok) {
        if (!has_draft) return 0.0f;
        float q_sum = 0.0f;
        for (int j = 0; j < 16; ++j) if (s_q_id[j] == tok) q_sum += s_q_val[j];
        return q_sum;
    };

    if (top_k > 0 && top_k <= 64 && top_k < vocab) {
        block_extract_top64(lr, vocab, top_k, s_wtop);
        if (tid == 0) {
            verify_or_sample_leviathan_top64_finish(
                sm, row, has_draft, draft_x, out_ids, out_accept,
                vocab, inv_temp, top_k, top_p, min_p, seed, step_idx);
        }
        return;
    }

    float mx = -INFINITY;
    float mn = INFINITY;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v)) {
            mx = fmaxf(mx, v);
            mn = fminf(mn, v);
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    }
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_res = fm;
    }
    __syncthreads();
    const float row_max = s_res;
    if (lane == 0) s_buf[warp] = mn;
    __syncthreads();
    if (tid == 0) {
        float fn = s_buf[0];
        for (int w = 1; w < 8; ++w) fn = fminf(fn, s_buf[w]);
        s_res = fn;
    }
    __syncthreads();
    const float row_min = s_res;
    if (row_max <= -INFINITY) {
        if (tid == 0) {
            if (out_accept) out_accept[row] = 0;
            out_ids[row] = 0;
        }
        return;
    }
    const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : row_min;
    float cutoff = fmaxf(min_cut, row_min);

    auto reduce_sum_d = [&](double val) {
        for (int d = 16; d > 0; d >>= 1) val += __shfl_xor_sync(0xffffffffu, val, d);
        if (lane == 0) s_dbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            double t = 0.0;
            for (int w = 0; w < 8; ++w) t += s_dbuf[w];
            s_dres = t;
        }
        __syncthreads();
        const double out_v = s_dres;
        __syncthreads();
        return out_v;
    };

    auto reduce_int_sum = [&](int cnt) {
        for (int d = 16; d > 0; d >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, d);
        if (lane == 0) s_buf[warp] = static_cast<float>(cnt);
        __syncthreads();
        if (tid == 0) {
            int t = 0;
            for (int w = 0; w < 8; ++w) t += static_cast<int>(s_buf[w]);
            s_ires = t;
        }
        __syncthreads();
        const int out_v = s_ires;
        __syncthreads();
        return out_v;
    };

    auto count_above = [&](float c, bool strict_gt) {
        int cnt = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            cnt += (!isnan(v) && (strict_gt ? (v > c) : (v >= c)));
        }
        return reduce_int_sum(cnt);
    };

    // Global tie-breaking: token i is retained iff (v > cutoff) || (v == cutoff && i < k_eq_id_lim).
    int k_eq_id_lim = vocab;
    if (top_k > 0 && top_k < vocab && count_above(cutoff, false) > top_k) {
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            if (count_above(mid, false) >= top_k) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        cutoff = ordered_u32_to_float(lo_u);
        const int n_gt = count_above(cutoff, true);
        const int n_ge = count_above(cutoff, false);
        const int need_eq = max(0, top_k - n_gt);
        if (n_ge > top_k) {
            int id_lo = 0, id_hi = vocab;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                int ceq = 0;
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    ceq += (!isnan(v) && v == cutoff);
                }
                if (reduce_int_sum(ceq) >= need_eq) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            k_eq_id_lim = id_hi;
        }
    }

    auto is_kept = [&](int i, float v, float c, int eq_lim) {
        return !isnan(v) && ((v > c) || (v == c && i < eq_lim));
    };

    auto reduce_sum_exact = [&](ExactWeightSum val) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            ExactWeightSum other;
            other.w0 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w0), d));
            other.w1 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w1), d));
            other.w2 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w2), d));
            other.w3 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w3), d));
            exact_weight_add_acc(val, other);
        }
        if (lane == 0) s_ewbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            ExactWeightSum t = exact_weight_zero();
            for (int w = 0; w < 8; ++w) exact_weight_add_acc(t, s_ewbuf[w]);
            s_ewres = t;
        }
        __syncthreads();
        const ExactWeightSum out_v = s_ewres;
        __syncthreads();
        return out_v;
    };

    auto sum_filtered = [&](float c, int eq_lim) {
        ExactWeightSum s = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (is_kept(i, v, c, eq_lim)) exact_weight_add_f(s, safe_logit_weight_f(v, row_max, inv_temp));
        }
        return reduce_sum_exact(s);
    };
    ExactWeightSum z = sum_filtered(cutoff, k_eq_id_lim);
    if (top_p < 1.0f && exact_weight_nonzero(z)) {
        const float base_cut = cutoff;
        const int base_lim = k_eq_id_lim;
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            const int mid_lim = (mid > base_cut) ? vocab : base_lim;
            if (exact_weight_ge_top_p(sum_filtered(mid, mid_lim), z, top_p)) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        const float new_cut = ordered_u32_to_float(lo_u);
        const int max_eq_lim = (new_cut > base_cut) ? vocab : base_lim;
        ExactWeightSum s_gt_local = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (!isnan(v) && v > new_cut) exact_weight_add_f(s_gt_local, safe_logit_weight_f(v, row_max, inv_temp));
        }
        const ExactWeightSum s_gt = reduce_sum_exact(s_gt_local);
        int id_lo = 0, id_hi = max_eq_lim;
        while (id_lo < id_hi) {
            const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
            ExactWeightSum s_eq_local = exact_weight_zero();
            for (int i = tid; i < id_mid; i += blockDim.x) {
                const float v = lr[i];
                if (!isnan(v) && v == new_cut) exact_weight_add_f(s_eq_local, safe_logit_weight_f(v, row_max, inv_temp));
            }
            ExactWeightSum s_tot = s_gt;
            exact_weight_add_acc(s_tot, reduce_sum_exact(s_eq_local));
            if (exact_weight_ge_top_p(s_tot, z, top_p)) id_hi = id_mid; else id_lo = id_mid + 1;
        }
        cutoff = new_cut;
        k_eq_id_lim = id_hi;
        z = sum_filtered(cutoff, k_eq_id_lim);
    }
    const double z_d = exact_weight_to_double(z);
    const double inv_z = (z_d > 0.0) ? (1.0 / z_d) : 0.0;

    const uint4 r4 = philox4x32_10(
        make_uint4(static_cast<uint32_t>(row), step_idx, 0u, 0u),
        make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
    const float u_acc = u01_from_u32(r4.x);
    const float u_res = u01_from_u32(r4.y);

    const int32_t x = draft_x;
    const float q_x = has_draft ? lookup_q(x) : 0.0f;
    const float p_x = (has_draft && x >= 0 && x < vocab && is_kept(x, lr[x], cutoff, k_eq_id_lim))
        ? static_cast<float>(static_cast<double>(safe_logit_weight_f(lr[x], row_max, inv_temp)) * inv_z) : 0.0f;
    const bool accepted = (has_draft && q_x > 0.0f && p_x > 0.0f && u_acc * q_x < p_x);
    if (tid == 0 && out_accept) out_accept[row] = accepted ? 1 : 0;
    if (accepted) { if (tid == 0) out_ids[row] = x; return; }

    auto token_p = [&](int i) {
        const float v = lr[i];
        return is_kept(i, v, cutoff, k_eq_id_lim) ? (static_cast<double>(safe_logit_weight_f(v, row_max, inv_temp)) * inv_z) : 0.0;
    };
    double res_local = 0.0;
    double tgt_local = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const double pv = token_p(i);
        tgt_local += pv;
        res_local += has_draft ? fmax(0.0, pv - static_cast<double>(lookup_q(i))) : pv;
    }
    const double z_res_d = reduce_sum_d(res_local);
    const double z_tgt_d = reduce_sum_d(tgt_local);
    const bool use_res = (has_draft && z_res_d > 1e-12);
    const double target = static_cast<double>(u_res) * (use_res ? z_res_d : z_tgt_d);

    if (tid == 0) {
        s_acc = 0.0;
        s_hit_id = vocab;
        s_last_pos = -1;
    }
    __syncthreads();
    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        double w = 0.0;
        if (i < vocab) {
            const double pv = token_p(i);
            w = use_res ? fmax(0.0, pv - static_cast<double>(lookup_q(i))) : pv;
        }
        double wp = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane == 31) s_dbuf[warp] = wp;
        __syncthreads();
        if (warp == 0) {
            double ws = (lane < 8) ? s_dbuf[lane] : 0.0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const double n = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += n;
            }
            __syncwarp();
            if (lane < 8) s_dbuf[lane] = ws;
        }
        __syncthreads();
        const double tile_sum = s_dbuf[7];
        const double prev_acc = s_acc;
        const double my_inc = prev_acc + ((warp > 0) ? s_dbuf[warp - 1] : 0.0) + wp;

        int hit_i = (i < vocab && w > 0.0 && my_inc > target) ? i : vocab;
        int pos_i = (i < vocab && w > 0.0) ? i : -1;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            hit_i = min(hit_i, __shfl_xor_sync(0xffffffffu, hit_i, d));
            pos_i = max(pos_i, __shfl_xor_sync(0xffffffffu, pos_i, d));
        }
        if (lane == 0) {
            s_ihit[warp] = hit_i;
            s_ipos[warp] = pos_i;
        }
        __syncthreads();
        if (tid == 0) {
            int tile_hit = vocab;
            int tile_pos = -1;
            for (int ww = 0; ww < 8; ++ww) {
                if (s_ihit[ww] < tile_hit) tile_hit = s_ihit[ww];
                if (s_ipos[ww] > tile_pos) tile_pos = s_ipos[ww];
            }
            if (tile_pos >= 0) s_last_pos = tile_pos;
            if (tile_hit < vocab) {
                s_hit_id = tile_hit;
                out_ids[row] = tile_hit;
            }
            s_acc = prev_acc + tile_sum;
        }
        __syncthreads();
        if (s_hit_id < vocab) return;
    }
    if (tid == 0) {
        if (s_last_pos >= 0) {
            out_ids[row] = s_last_pos;
        } else {
            out_ids[row] = (has_draft && s_q_id[0] >= 0 && s_q_id[0] < vocab) ? s_q_id[0] : 0;
        }
    }
}

// Exact GPU top_k/top_p/min_p + Leviathan speculative verify kernel (eliminates 12.9 MB D2H copy).
// Global deterministic tie-breaking policy across both Top-64 and fallback paths:
//   - Ranks tokens strictly by (logit desc, token_id asc).
//   - Strict acceptance test (p_x > 0 && u_acc * q_x < p_x) prevents accepting zero-probability tokens.
//   - Residual CDF scan always traverses retained candidates in ascending token-ID order.
// Grid: (count), Block: 256, Dynamic SMEM: 0.
__global__ void k_verify_leviathan(
    const float* __restrict__ logits,       // [count, vocab]
    const int32_t* __restrict__ draft_ids,  // [count]
    const DraftCand* __restrict__ cand_ids, // [15, 16] or nullptr
    const float* __restrict__ cand_q,       // [15, 16] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count]
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx) {
    __shared__ LeviathanSmem sm;
    verify_or_sample_leviathan_row(
        sm, logits, draft_ids, cand_ids, cand_q, out_ids, out_accept,
        vocab, inv_temp, top_k, top_p, min_p, seed, step_idx);
}

// Zero-D2H batched GPU sampler supporting heterogeneous per-slot greedy + top_k/top_p/min_p rows.
// Eliminates B x vocab FP32 logit D2H copies and host sorting on sampled batched decode.
// Grid: (B_run), Block: 256, Dynamic SMEM: 0.
__global__ void k_sample_batch_gpu(
    const float* __restrict__ logits,
    const BatchSampleParam* __restrict__ params,
    int32_t* __restrict__ out_ids,
    int vocab, uint32_t step_idx) {
    __shared__ LeviathanSmem sm;
    const int row = blockIdx.x;
    const BatchSampleParam p = params[row];
    if (p.inv_temp <= 0.0f) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const float* lr = logits + static_cast<size_t>(row) * vocab;
        float bv = -INFINITY;
        int bi = vocab;
        for (int i = tid; i < vocab; i += 256) {
            const float v = lr[i];
            if (!isnan(v) && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm.s_buf[warp] = bv;
            sm.s_ihit[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY;
            int fi = vocab;
            for (int w = 0; w < 8; ++w) {
                const float wv = sm.s_buf[w];
                const int wi = sm.s_ihit[w];
                if (wv > fv || (wv == fv && wi < fi)) {
                    fv = wv;
                    fi = wi;
                }
            }
            out_ids[row] = (fi < vocab) ? fi : 0;
        }
        return;
    }
    verify_or_sample_leviathan_row(
        sm, logits, nullptr, nullptr, nullptr, out_ids, nullptr,
        vocab, p.inv_temp, p.top_k, p.top_p, p.min_p, p.seed, step_idx);
}

// 2-Stage Split-Vocab Exact Top-K (1 <= K <= 64, splits <= 8) for high-CU occupancy on RDNA3/Blackwell.
// Stage 1: Grid (splits, count), Block 256 -> 128 CTAs for count=16 (8x higher occupancy than 1-stage!).
// Produces bit-for-bit identical Top-K ordering (score desc, token_id asc) to block_extract_top64.
// Optional fused (logit_scale, logit_softcap) eliminates the 26 MiB k_softcap_scale HBM pass + 3.23M tanhf calls
// on penalty-free runs, with an automatic in-CTA exact fallback whenever any |v * scale| >= 3 * softcap OR when the
// maximum rejected raw score collapses onto the same FP32 tanhf bucket as the rank-K survivor.
__global__ void __launch_bounds__(256) k_top64_s1(
    const float* __restrict__ logits,       // [count, vocab]
    DraftCand* __restrict__ part,           // [count * splits * 64]
    int vocab, int K, int splits,
    float logit_scale = 1.0f, float logit_softcap = 0.0f) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const bool do_scale = (logit_scale != 1.0f || logit_softcap > 0.0f);
    const bool do_cap   = (logit_softcap > 0.0f);
    const float sat_lim = do_cap ? (3.0f * logit_softcap) : 0.0f;

    __shared__ DraftCand s_wtop[8][64];
    __shared__ float s_rej_warp[8];
    s_wtop[warp][lane] = DraftCand{-INFINITY, 0x7fffffff};
    s_wtop[warp][lane + 32] = DraftCand{-INFINITY, 0x7fffffff};
    __syncwarp();

    float thresh = -INFINITY;
    int last_id = 0x7fffffff;
    int any_sat = 0;
    float lane_rej_max = -INFINITY;
    auto feed_val = [&](float v, int idx) {
        const bool valid = (idx < vocab) && !isnan(v);
        const bool hit = valid && ((v > thresh) || (v == thresh && idx < last_id));
        if (valid && !hit) lane_rej_max = fmaxf(lane_rej_max, v);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (mask == 0u) return;
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int cid = __shfl_sync(0xffffffffu, idx, src);
            const float old_th = thresh;
            const int old_id = last_id;
            warp_insert_top64(s_wtop[warp], K, cv, cid, thresh, last_id);
            if (lane == 0 && old_id < vocab && !isnan(old_th)) {
                lane_rej_max = fmaxf(lane_rej_max, old_th);
            }
        }
    };

    const bool aligned4 = ((vocab & 3) == 0) && ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0);
    auto run_scan = [&](bool exact_tanh) {
        if (aligned4) {
            const int n4 = vocab >> 2;
            const int lo4 = (n4 * sp) / splits;
            const int hi4 = (n4 * (sp + 1)) / splits;
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            for (int base = lo4; base < hi4; base += 256) {
                const int i4 = base + tid;
                const bool in_range = (i4 < hi4);
                float4 v4 = in_range
                    ? __ldg(lr4 + i4)
                    : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                if (in_range && do_scale) {
                    v4.x *= logit_scale; v4.y *= logit_scale;
                    v4.z *= logit_scale; v4.w *= logit_scale;
                    if (exact_tanh) {
                        v4.x = logit_softcap * tanhf(v4.x / logit_softcap);
                        v4.y = logit_softcap * tanhf(v4.y / logit_softcap);
                        v4.z = logit_softcap * tanhf(v4.z / logit_softcap);
                        v4.w = logit_softcap * tanhf(v4.w / logit_softcap);
                    } else if (do_cap) {
                        if (fabsf(v4.x) >= sat_lim || fabsf(v4.y) >= sat_lim ||
                            fabsf(v4.z) >= sat_lim || fabsf(v4.w) >= sat_lim) {
                            any_sat = 1;
                        }
                    }
                }
                const int id0 = in_range ? (i4 << 2) : vocab;
                feed_val(v4.x, id0);
                feed_val(v4.y, id0 + 1);
                feed_val(v4.z, id0 + 2);
                feed_val(v4.w, id0 + 3);
            }
        } else {
            const int lo = (vocab * sp) / splits;
            const int hi = (vocab * (sp + 1)) / splits;
            for (int base = lo; base < hi; base += 256) {
                const int i = base + tid;
                const bool in_range = (i < hi);
                float v = in_range ? __ldg(lr + i) : -INFINITY;
                if (in_range && do_scale) {
                    v *= logit_scale;
                    if (exact_tanh) {
                        v = logit_softcap * tanhf(v / logit_softcap);
                    } else if (do_cap && fabsf(v) >= sat_lim) {
                        any_sat = 1;
                    }
                }
                feed_val(v, in_range ? i : vocab);
            }
        }
    };

    auto merge_warps_to_0 = [&](bool track_rej) {
        if (warp == 0) {
#pragma unroll 1
            for (int w = 1; w < 8; ++w) {
#pragma unroll 1
                for (int j = 0; j < K; ++j) {
                    const DraftCand c = s_wtop[w][j];
                    if (c.score < thresh || (c.score == thresh && c.id >= last_id)) {
                        if (track_rej && lane == 0 && c.id < vocab && !isnan(c.score)) {
                            lane_rej_max = fmaxf(lane_rej_max, c.score);
                        }
                        break;
                    }
                    const float old_th = thresh;
                    const int old_id = last_id;
                    warp_insert_top64(s_wtop[0], K, c.score, c.id, thresh, last_id);
                    if (track_rej && lane == 0 && old_id < vocab && !isnan(old_th)) {
                        lane_rej_max = fmaxf(lane_rej_max, old_th);
                    }
                }
            }
        }
    };

    run_scan(/*exact_tanh=*/false);
    int need_exact = do_cap ? (__syncthreads_or(any_sat) != 0 ? 1 : 0) : 0;
    if (!need_exact) {
        __syncthreads();
        merge_warps_to_0(/*track_rej=*/do_cap);
        if (do_cap) {
            const float w_rej = hip_dev::wmax32(lane_rej_max);
            if (lane == 0) s_rej_warp[warp] = w_rej;
            __syncthreads();
            float cta_rej = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w) cta_rej = fmaxf(cta_rej, s_rej_warp[w]);
            const DraftCand kth = s_wtop[0][K - 1];
            if (kth.id < vocab && !isnan(kth.score) && isfinite(cta_rej) && isfinite(kth.score)) {
                const float cap_rej = logit_softcap * tanhf(cta_rej / logit_softcap);
                const float cap_kth = logit_softcap * tanhf(kth.score / logit_softcap);
                if (cap_rej == cap_kth) need_exact = 1;
            }
            __syncthreads();
        }
    }
    if (need_exact) {
        s_wtop[warp][lane] = DraftCand{-INFINITY, 0x7fffffff};
        s_wtop[warp][lane + 32] = DraftCand{-INFINITY, 0x7fffffff};
        __syncwarp();
        thresh = -INFINITY;
        last_id = 0x7fffffff;
        run_scan(/*exact_tanh=*/true);
        __syncthreads();
        merge_warps_to_0(/*track_rej=*/false);
    }
    __syncthreads();

    if (do_cap && !need_exact) {
        // Apply exact softcap to top-K survivors and fix up any equal-score tie runs to (score desc, id asc)
        // so merge_split_top64's sortedness invariant holds unconditionally even on FP32 tanhf collisions.
        if (tid < K) {
            DraftCand c = s_wtop[0][tid];
            if (c.id >= 0 && c.id < vocab && !isnan(c.score)) {
                c.score = logit_softcap * tanhf(c.score / logit_softcap);
            }
            s_wtop[0][tid] = c;
        }
        __syncthreads();
        if (tid == 0) {
            for (int i = 1; i < K; ++i) {
                const DraftCand cur = s_wtop[0][i];
                int j = i - 1;
                while (j >= 0 && (s_wtop[0][j].score < cur.score ||
                                  (s_wtop[0][j].score == cur.score && s_wtop[0][j].id > cur.id))) {
                    s_wtop[0][j + 1] = s_wtop[0][j];
                    --j;
                }
                s_wtop[0][j + 1] = cur;
            }
        }
        __syncthreads();
    }

    if (tid < 64) {
        const DraftCand out_c = (tid < K) ? s_wtop[0][tid] : DraftCand{-INFINITY, 0x7fffffff};
        part[(static_cast<size_t>(row) * static_cast<size_t>(splits) + static_cast<size_t>(sp)) * 64u + tid] = out_c;
    }
}

__device__ __forceinline__ void merge_split_top64(
    const DraftCand* __restrict__ part, int row, int K, int splits, DraftCand s_wtop[8][64]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (warp < splits) {
        const DraftCand* src = part + (static_cast<size_t>(row) * static_cast<size_t>(splits) + static_cast<size_t>(warp)) * 64u;
        s_wtop[warp][lane] = (lane < K) ? src[lane] : DraftCand{-INFINITY, 0x7fffffff};
        s_wtop[warp][lane + 32] = (lane + 32 < K) ? src[lane + 32] : DraftCand{-INFINITY, 0x7fffffff};
    } else {
        s_wtop[warp][lane] = DraftCand{-INFINITY, 0x7fffffff};
        s_wtop[warp][lane + 32] = DraftCand{-INFINITY, 0x7fffffff};
    }
    __syncthreads();
    if (warp == 0) {
        float thresh = s_wtop[0][K - 1].score;
        int last_id = s_wtop[0][K - 1].id;
#pragma unroll 1
        for (int w = 1; w < splits; ++w) {
#pragma unroll 1
            for (int j = 0; j < K; ++j) {
                const DraftCand c = s_wtop[w][j];
                if (c.score < thresh || (c.score == thresh && c.id >= last_id)) break;
                warp_insert_top64(s_wtop[0], K, c.score, c.id, thresh, last_id);
            }
        }
    }
    __syncthreads();
}

// Stage 2 of 2-stage Split-Vocab Leviathan Verify (requires 1 <= top_k <= 64, 1 <= splits <= 8).
// Bit-for-bit identical output to k_verify_leviathan.
// Grid: (count), Block: 256, Dynamic SMEM: 0.
__global__ void __launch_bounds__(256) k_verify_leviathan_s2(
    const DraftCand* __restrict__ part,     // [count * splits * 64]
    const int32_t* __restrict__ draft_ids,  // [count] or nullptr
    const DraftCand* __restrict__ cand_ids, // [15, 16] or nullptr
    const float* __restrict__ cand_q,       // [15, 16] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count] or nullptr
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx, int splits,
    const float* __restrict__ cand_scores = nullptr, // [15, 16] optional post-bilinear scores for online calibration
    float* __restrict__ out_cal_acc = nullptr) {     // [count * 8] optional expected acceptance per temp_scale
    __shared__ LeviathanSmem sm;
    __shared__ int s_cal_nkeep;
    __shared__ float s_cal_invz;
    __shared__ float s_cal_tgt_p[16];
    __shared__ float s_cal_sc[16];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const bool solo_suffix_onehot = (draft_ids != nullptr && cand_ids == nullptr && cand_q == nullptr &&
                                     row < static_cast<int>(gridDim.x) - 1);
    const bool solo_multi_mode = (draft_ids != nullptr && cand_ids != nullptr && cand_q != nullptr &&
                                  row < static_cast<int>(gridDim.x) - 1);
    const bool has_draft = solo_suffix_onehot || solo_multi_mode;
    const int32_t draft_x = has_draft ? draft_ids[row + 1] : -1;
    if (tid < 16) {
        if (solo_suffix_onehot) {
            sm.s_q_id[tid]  = (tid == 0) ? draft_x : -1;
            sm.s_q_val[tid] = (tid == 0) ? 1.0f    : 0.0f;
        } else if (solo_multi_mode) {
            sm.s_q_id[tid]  = cand_ids[row * 16 + tid].id;
            sm.s_q_val[tid] = cand_q[row * 16 + tid];
        } else {
            sm.s_q_id[tid]  = -1;
            sm.s_q_val[tid] = 0.0f;
        }
    }
    merge_split_top64(part, row, top_k, splits, sm.s_wtop);
    if (tid == 0) {
        s_cal_nkeep = 0;
        s_cal_invz = 0.0f;
        verify_or_sample_leviathan_top64_finish(
            sm, row, has_draft, draft_x, out_ids, out_accept,
            vocab, inv_temp, top_k, top_p, min_p, seed, step_idx,
            out_cal_acc ? &s_cal_nkeep : nullptr,
            out_cal_acc ? &s_cal_invz : nullptr);
    }
    if (out_cal_acc != nullptr) {
        __syncthreads();
        eval_online_cal_top64(
            sm, s_cal_nkeep, s_cal_invz, s_cal_tgt_p, s_cal_sc,
            solo_multi_mode, inv_temp, top_p, min_p,
            cand_scores, solo_multi_mode ? row : -1,
            vocab, out_cal_acc + static_cast<size_t>(row) * kOnlineCalN);
    }
}

// Zero-D2H batched speculative verify kernel (heterogeneous greedy + one-hot OR full 16-cand Leviathan).
// Works identically for deterministic Batched SAM Suffix AND stochastic Batched DFlash-2 in ONE launch.
// Grid: (T_tot), Block: 256, Dynamic SMEM: 0.
__global__ void k_verify_batch_spec_gpu(
    const float* __restrict__ logits,
    const BatchSpecVerifyParam* __restrict__ params,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_accept,
    int vocab, uint32_t step_idx,
    const DraftCand* __restrict__ cand_ids = nullptr,
    const float* __restrict__ cand_q = nullptr) {
    __shared__ LeviathanSmem sm;
    const int row = blockIdx.x;
    const BatchSpecVerifyParam p = params[row];
    if (p.inv_temp <= 0.0f) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const float* lr = logits + static_cast<size_t>(row) * vocab;
        float bv = -INFINITY;
        int bi = vocab;
        for (int i = tid; i < vocab; i += 256) {
            const float v = lr[i];
            if (!isnan(v) && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm.s_buf[warp] = bv;
            sm.s_ihit[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY;
            int fi = vocab;
            for (int w = 0; w < 8; ++w) {
                const float wv = sm.s_buf[w];
                const int wi = sm.s_ihit[w];
                if (wv > fv || (wv == fv && wi < fi)) {
                    fv = wv;
                    fi = wi;
                }
            }
            const int32_t winner = (fi < vocab) ? fi : 0;
            out_ids[row] = winner;
            if (out_accept) {
                out_accept[row] = (p.draft_tok >= 0 && winner == p.draft_tok) ? 1 : 0;
            }
        }
        return;
    }
    verify_or_sample_leviathan_row(
        sm, logits, nullptr, cand_ids, cand_q, out_ids, out_accept,
        vocab, p.inv_temp, p.top_k, p.top_p, p.min_p, p.seed, step_idx,
        p.draft_tok, p.cand_row);
}

// Stage 2 of 2-stage Split-Vocab Batched Speculative Verify (when all rows share uniform 1 <= top_k <= 64).
// Optional d_step_idx allows HIP-Graph-captured replay with a fresh per-round step_idx!
__global__ void __launch_bounds__(256) k_verify_batch_spec_gpu_s2(
    const DraftCand* __restrict__ part,
    const BatchSpecVerifyParam* __restrict__ params,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_accept,
    int vocab, uint32_t step_idx, int top_k, int splits,
    const DraftCand* __restrict__ cand_ids = nullptr,
    const float* __restrict__ cand_q = nullptr,
    const uint32_t* __restrict__ d_step_idx = nullptr,
    const float* __restrict__ cand_scores = nullptr,
    float* __restrict__ out_cal_acc = nullptr) {
    __shared__ LeviathanSmem sm;
    __shared__ int s_cal_nkeep;
    __shared__ float s_cal_invz;
    __shared__ float s_cal_tgt_p[16];
    __shared__ float s_cal_sc[16];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t eff_step = (d_step_idx != nullptr) ? (*d_step_idx) : step_idx;
    const BatchSpecVerifyParam p = params[row];
    const bool batch_multi = (p.draft_tok >= 0 && p.cand_row >= 0 && cand_ids != nullptr && cand_q != nullptr);
    const bool has_draft = (p.draft_tok >= 0);
    if (tid < 16) {
        if (batch_multi) {
            sm.s_q_id[tid]  = cand_ids[p.cand_row * 16 + tid].id;
            sm.s_q_val[tid] = cand_q[p.cand_row * 16 + tid];
        } else if (has_draft) {
            sm.s_q_id[tid]  = (tid == 0) ? p.draft_tok : -1;
            sm.s_q_val[tid] = (tid == 0) ? 1.0f : 0.0f;
        } else {
            sm.s_q_id[tid]  = -1;
            sm.s_q_val[tid] = 0.0f;
        }
    }
    merge_split_top64(part, row, top_k, splits, sm.s_wtop);
    if (tid == 0) {
        s_cal_nkeep = 0;
        s_cal_invz = 0.0f;
        if (p.inv_temp <= 0.0f) {
            const int32_t winner = (sm.s_wtop[0][0].id >= 0 && sm.s_wtop[0][0].id < vocab &&
                                    !isnan(sm.s_wtop[0][0].score))
                                       ? sm.s_wtop[0][0].id
                                       : 0;
            out_ids[row] = winner;
            if (out_accept) out_accept[row] = (p.draft_tok >= 0 && winner == p.draft_tok) ? 1 : 0;
        } else {
            verify_or_sample_leviathan_top64_finish(
                sm, row, has_draft, p.draft_tok, out_ids, out_accept,
                vocab, p.inv_temp, p.top_k, p.top_p, p.min_p, p.seed, eff_step,
                out_cal_acc ? &s_cal_nkeep : nullptr,
                out_cal_acc ? &s_cal_invz : nullptr);
        }
    }
    if (out_cal_acc != nullptr) {
        __syncthreads();
        eval_online_cal_top64(
            sm, s_cal_nkeep, s_cal_invz, s_cal_tgt_p, s_cal_sc,
            batch_multi && (p.inv_temp > 0.0f), p.inv_temp, p.top_p, p.min_p,
            cand_scores, p.cand_row,
            vocab, out_cal_acc + static_cast<size_t>(row) * kOnlineCalN);
    }
}

// Phase 3B + 4C + Sprint G: Packed Batch-1..8 Zero-Sync Super-Graph metadata & GPU glue kernels (T=16 or T=32, 1 Sync!).
struct BatchZeroSyncMeta {
    int32_t df_anchors[8];
    int32_t df_batch_slots[8];
    int32_t df_batch_kv_len[8];
    int32_t df_row_slots[32];
    int32_t df_row_pos[32];
    DraftSampleState df_sample_state[8];
    int32_t slot_ids[32];
    int32_t slot_pos[32];
    int32_t group_slots[16];
    int32_t group_pos0[16];
    int32_t group_row0[16];
    int32_t group_len[16];
    int32_t row_df_src[32];          // index in w.df_ids for d_tok_ids[r], or -1 -> -1
    int32_t row_draft_next_src[32];  // index in w.df_ids for spec_params[r].draft_tok, or -1 -> -1
    BatchSpecVerifyParam spec_params[32];
    // Phase 4C: Unbiased GPU-side dynamic k_i knapsack inputs (used only by k_batch_zs_knapsack_scatter).
    int32_t adapt_slot_id[8];
    int32_t adapt_slot_pos0[8];
    int32_t adapt_max_v[8];          // max pre-prepared V_b in [1, propose_k + 1]
    int32_t adapt_use_stoch[8];      // 1 if slot uses stochastic multi-cand Leviathan, 0 if greedy
    float   adapt_conf_inv_t[8];     // fallback softmax inv_temp for greedy confidence peak
    BatchSpecVerifyParam adapt_slot_param[8]; // base verify param + pre-drawn RNG seed per slot
    float   adapt_min_p;             // optional confidence cutoff (0.0f = fill full verify_rows budget)
    int32_t propose_k;               // drafts proposed per slot (1..15)
    int32_t adapt_grp_sz;            // 4 (w4) or 16 (w16)
    int32_t adapt_uni_topk;          // fallback top_k for padded rows
    uint32_t step_idx;
    int32_t B_df;
    int32_t T_df;
    int32_t n_groups_exec;
    int32_t n_df_ids;                // B_df * (offer_k + 1) <= 32
    int32_t verify_rows;             // target verify width: 16 (default) or 32 (GLIMMER_BATCH_SPEC_MAX_T=32)
};

struct BatchZeroSyncOut {
    int32_t tokens[32];
    int32_t accept[32];
    int32_t df_ids[32];
    int32_t slot_v[8];               // Phase 4C: GPU-chosen V_b per slot (1..adapt_max_v[b])
    int32_t slot_row0[8];            // Phase 4C: GPU-chosen starting row in [0..verify_rows-1]
    float   cal_acc[32 * kOnlineCalN]; // Phase 4A: optional per-row expected acceptance across 8 temp_scales
};

__global__ void __launch_bounds__(32) k_unpack_batch_zs_meta(
    const BatchZeroSyncMeta* __restrict__ meta,
    int32_t* __restrict__ df_anchor,
    DraftSampleState* __restrict__ df_sample_state,
    int32_t* __restrict__ d_df_batch_slots,
    int32_t* __restrict__ d_df_batch_kv_len,
    int32_t* __restrict__ d_df_row_slots,
    int32_t* __restrict__ d_df_row_pos,
    int32_t* __restrict__ d_slot_ids,
    int32_t* __restrict__ d_slot_pos,
    int32_t* __restrict__ d_group_slots,
    int32_t* __restrict__ d_group_pos0,
    int32_t* __restrict__ d_group_row0,
    int32_t* __restrict__ d_group_len,
    BatchSpecVerifyParam* __restrict__ d_spec_params) {
    const int i = static_cast<int>(threadIdx.x);
    const int n_b  = min(meta->B_df, 8);
    const int n_t  = min(meta->T_df, 32);
    const int n_vr = (meta->verify_rows > 0) ? min(meta->verify_rows, 32) : 16;
    const int n_ge = min(meta->n_groups_exec, 16);
    if (i < n_b) {
        df_anchor[i] = meta->df_anchors[i];
        if (df_sample_state) df_sample_state[i] = meta->df_sample_state[i];
        d_df_batch_slots[i] = meta->df_batch_slots[i];
        d_df_batch_kv_len[i] = meta->df_batch_kv_len[i];
    }
    if (i < n_t) {
        d_df_row_slots[i] = meta->df_row_slots[i];
        d_df_row_pos[i] = meta->df_row_pos[i];
    }
    if (i < n_vr) {
        d_slot_ids[i] = meta->slot_ids[i];
        d_slot_pos[i] = meta->slot_pos[i];
        d_spec_params[i] = meta->spec_params[i];
    }
    if (i < n_ge) {
        d_group_slots[i] = meta->group_slots[i];
        d_group_pos0[i]  = meta->group_pos0[i];
        d_group_row0[i]  = meta->group_row0[i];
        d_group_len[i]   = meta->group_len[i];
    }
}

__global__ void __launch_bounds__(32) k_scatter_df_to_batch_verify(
    const BatchZeroSyncMeta* __restrict__ meta,
    const int32_t* __restrict__ df_ids,
    int32_t* __restrict__ d_tok_ids,
    BatchSpecVerifyParam* __restrict__ d_spec_params) {
    const int r = static_cast<int>(threadIdx.x);
    const int n_vr = (meta->verify_rows > 0) ? min(meta->verify_rows, 32) : 16;
    if (r < n_vr) {
        const int src = meta->row_df_src[r];
        d_tok_ids[r] = (src >= 0) ? df_ids[src] : -1;
        const int nxt = meta->row_draft_next_src[r];
        d_spec_params[r].draft_tok = (nxt >= 0) ? df_ids[nxt] : -1;
    }
}

// Phase 4C + Sprint G: Unbiased GPU-Side Dynamic k_i Knapsack & Verify Scatter (T=16 or T=32 inside 1-sync super-graph!).
// Priority P(b, d) = prod_{j=0..d} h(q_{b,j}) with h(q) in [0,1] depending strictly on the proposal distribution q
// (NEVER on sampled token x_{b,d+1}) and strict lexicographic tie-breaking (P desc, d asc, b asc).
// Proven mathematically 0-KLD exact across all slots and depths!
// Launch: <<<1, 32>>> (1 Wave32, < 1 us).
__global__ void __launch_bounds__(32) k_batch_zs_knapsack_scatter(
    const BatchZeroSyncMeta* __restrict__ meta,
    const int32_t* __restrict__ df_ids,
    const float* __restrict__ df_cand_q,
    const float* __restrict__ df_cand_scores,
    int32_t* __restrict__ d_tok_ids,
    int32_t* __restrict__ d_slot_ids,
    int32_t* __restrict__ d_slot_pos,
    int32_t* __restrict__ d_group_slots,
    int32_t* __restrict__ d_group_pos0,
    int32_t* __restrict__ d_group_row0,
    int32_t* __restrict__ d_group_len,
    BatchSpecVerifyParam* __restrict__ d_spec_params,
    BatchZeroSyncOut* __restrict__ out) {
    const int t = static_cast<int>(threadIdx.x);
    const int B_df = min(max(meta->B_df, 0), 8);
    const int propose_k = min(max(meta->propose_k, 0), 15);
    const int K_tot = min(B_df * propose_k, 32);
    const int n_vr = (meta->verify_rows > 0) ? min(max(meta->verify_rows, 1), 32) : 16;
    const int n_ge = min(max(meta->n_groups_exec, 0), 16);
    const int grp_sz = (meta->adapt_grp_sz == 16) ? 16 : 4;

    __shared__ float s_h[32];
    __shared__ float s_cum_p[8][15];
    __shared__ int s_assigned[8];
    __shared__ int s_max_d[8];
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_sid[32];
    __shared__ int32_t s_spos[32];
    __shared__ alignas(BatchSpecVerifyParam) uint8_t s_prm_raw[32 * sizeof(BatchSpecVerifyParam)];
    BatchSpecVerifyParam* s_prm = reinterpret_cast<BatchSpecVerifyParam*>(s_prm_raw);
    __shared__ int32_t s_gs[16];
    __shared__ int32_t s_gp[16];
    __shared__ int32_t s_gr[16];
    __shared__ int32_t s_gl[16];

    float h_val = 0.0f;
    if (t < K_tot && propose_k > 0) {
        const int b = t / propose_k;
        if (meta->adapt_use_stoch[b] != 0 && df_cand_q != nullptr) {
            const float* qr = df_cand_q + static_cast<size_t>(t) * 16u;
            float mx = 0.0f;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float qv = qr[c];
                if (isfinite(qv)) mx = fmaxf(mx, qv);
            }
            h_val = fminf(fmaxf(mx, 0.0f), 1.0f);
        } else if (df_cand_scores != nullptr) {
            const float* sr = df_cand_scores + static_cast<size_t>(t) * 16u;
            const float inv_t = (meta->adapt_conf_inv_t[b] > 0.0f) ? meta->adapt_conf_inv_t[b] : 1.0f;
            float mx = -INFINITY;
            int n_pos_inf = 0;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float sc = sr[c];
                if (isinf(sc) && sc > 0.0f) {
                    ++n_pos_inf;
                } else if (isfinite(sc)) {
                    mx = fmaxf(mx, sc);
                }
            }
            if (n_pos_inf > 0) {
                h_val = 1.0f / static_cast<float>(n_pos_inf);
            } else if (isfinite(mx)) {
                float sum_e = 0.0f;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float sc = sr[c];
                    if (isfinite(sc)) sum_e += safe_logit_weight_f(sc, mx, inv_t);
                }
                h_val = (sum_e > 0.0f) ? fminf(fmaxf(1.0f / sum_e, 0.0f), 1.0f) : 0.0f;
            }
        }
    }
    s_h[t] = h_val;
    hip_dev::lds_barrier();

    if (t == 0) {
        for (int b = 0; b < B_df; ++b) {
            s_assigned[b] = 0;
            const int cap_v = max(1, min(meta->adapt_max_v[b], propose_k + 1));
            s_max_d[b] = cap_v - 1;
            float acc = 1.0f;
            for (int d = 0; d < propose_k; ++d) {
                const int idx = b * propose_k + d;
                const float hd = (idx < 32) ? s_h[idx] : 0.0f;
                acc *= hd;
                s_cum_p[b][d] = acc;
            }
        }
        int budget = max(0, n_vr - B_df);
        int cur_groups = B_df; // each slot starts with V=1 (1 group)
        const float min_p = meta->adapt_min_p;
        while (budget > 0) {
            int best_b = -1;
            int best_d = 99;
            float best_p = -1.0f;
            for (int b = 0; b < B_df; ++b) {
                const int d = s_assigned[b];
                if (d >= s_max_d[b]) continue;
                const int cur_v = 1 + d;
                const int add_g = ((cur_v % grp_sz) == 0) ? 1 : 0;
                if (cur_groups + add_g > n_ge) continue;
                const float p = s_cum_p[b][d];
                if (min_p > 0.0f && p <= min_p) continue;
                const bool better = (best_b < 0) || (p > best_p) ||
                                    (p == best_p && (d < best_d || (d == best_d && b < best_b)));
                if (better) {
                    best_b = b;
                    best_d = d;
                    best_p = p;
                }
            }
            if (best_b < 0) break;
            const int cur_v = 1 + s_assigned[best_b];
            if ((cur_v % grp_sz) == 0) ++cur_groups;
            s_assigned[best_b] += 1;
            --budget;
        }

        int cur_r = 0;
        int cur_g = 0;
        for (int b = 0; b < B_df; ++b) {
            const int vb = 1 + s_assigned[b];
            const int row0 = cur_r;
            if (out != nullptr) {
                out->slot_v[b] = vb;
                out->slot_row0[b] = row0;
            }
            const int df_base = b * (propose_k + 1);
            const int slot = meta->adapt_slot_id[b];
            const int pos0 = meta->adapt_slot_pos0[b];
            const BatchSpecVerifyParam bp = meta->adapt_slot_param[b];
            const bool use_stoch = (meta->adapt_use_stoch[b] != 0);
            for (int v = 0; v < vb && cur_r < n_vr; ++v) {
                s_tok[cur_r] = df_ids[df_base + v];
                s_sid[cur_r] = slot;
                s_spos[cur_r] = pos0 + v;
                BatchSpecVerifyParam pr = bp;
                pr.draft_tok = (v < vb - 1) ? df_ids[df_base + v + 1] : -1;
                pr.cand_row = (v < vb - 1 && use_stoch) ? (b * propose_k + v) : -1;
                s_prm[cur_r] = pr;
                ++cur_r;
            }
            for (int v0 = 0; v0 < vb && cur_g < n_ge; v0 += grp_sz) {
                s_gs[cur_g] = slot;
                s_gp[cur_g] = pos0 + v0;
                s_gr[cur_g] = row0 + v0;
                s_gl[cur_g] = min(grp_sz, vb - v0);
                ++cur_g;
            }
        }
        if (out != nullptr) {
            for (int b = B_df; b < 8; ++b) {
                out->slot_v[b] = 0;
                out->slot_row0[b] = 0;
            }
        }
        const int pad_topk = (meta->adapt_uni_topk > 0) ? meta->adapt_uni_topk : 1;
        for (int r = cur_r; r < n_vr; ++r) {
            s_tok[r] = -1;
            s_sid[r] = -1;
            s_spos[r] = -1;
            s_prm[r] = BatchSpecVerifyParam{0.0f, 1.0f, 0.0f, pad_topk, -1, 0ULL, -1};
        }
        for (int g = cur_g; g < n_ge; ++g) {
            s_gs[g] = -1;
            s_gp[g] = -1;
            s_gr[g] = 0;
            s_gl[g] = 0;
        }
    }
    hip_dev::lds_barrier();

    if (t < n_vr) {
        d_tok_ids[t] = s_tok[t];
        d_slot_ids[t] = s_sid[t];
        d_slot_pos[t] = s_spos[t];
        d_spec_params[t] = s_prm[t];
    }
    if (t < n_ge) {
        d_group_slots[t] = s_gs[t];
        d_group_pos0[t]  = s_gp[t];
        d_group_row0[t]  = s_gr[t];
        d_group_len[t]   = s_gl[t];
    }
}

__global__ void __launch_bounds__(32) k_pack_batch_zs_out(
    const BatchZeroSyncMeta* __restrict__ meta,
    const int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ out_accept,
    const BatchSpecVerifyParam* __restrict__ d_spec_params,
    const int32_t* __restrict__ df_ids,
    BatchZeroSyncOut* __restrict__ out,
    bool compute_greedy_accept,
    const float* __restrict__ d_cal_acc = nullptr) {
    const int i = static_cast<int>(threadIdx.x);
    const int n_vr = (meta->verify_rows > 0) ? min(meta->verify_rows, 32) : 16;
    if (i < n_vr) {
        const int32_t tok = out_ids[i];
        out->tokens[i] = tok;
        if (compute_greedy_accept) {
            const int32_t dt = d_spec_params[i].draft_tok;
            out->accept[i] = (dt >= 0 && tok == dt) ? 1 : 0;
        } else {
            out->accept[i] = out_accept[i];
        }
    }
    const int n_df = min(meta->n_df_ids, 32);
    if (i < n_df) {
        out->df_ids[i] = df_ids[i];
    }
    if (d_cal_acc != nullptr) {
        const int cal_n = n_vr * kOnlineCalN;
        for (int j = i; j < cal_n; j += 32) {
            out->cal_acc[j] = d_cal_acc[j];
        }
    }
}

// Opt-in Zero-Entropy Speculation (Exponential-Race, arXiv:2612.25280 Eq. 2-3) verify kernel.
// Draws argmax_j log(U(seed, abs_pos, j)) / p_j exactly under filtered top_k/top_p/min_p/T
// with unified (logit desc, token_id asc) global tie-breaking across Top-64 and fallback paths.
// Uses SplitMix64 matching glimmer_suffix.hpp::exp_race_u so target marginal is preserved exactly.
// Grid: (count), Block: 256, Dynamic SMEM: 0.
__device__ __forceinline__ double ze_exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

__global__ void k_verify_exp_race(
    const float* __restrict__ logits,       // [count, vocab]
    const int32_t* __restrict__ draft_ids,  // [count] or nullptr
    int32_t* __restrict__ out_ids,          // [count]
    int32_t* __restrict__ out_accept,       // [count] or nullptr
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint64_t pos0) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const bool has_draft = (draft_ids != nullptr && row < static_cast<int>(gridDim.x) - 1);
    __shared__ float s_buf[8];
    __shared__ float s_res;
    __shared__ int s_ires;
    __shared__ ExactWeightSum s_ewbuf[8];
    __shared__ ExactWeightSum s_ewres;
    __shared__ double s_best_sc[8];
    __shared__ int32_t s_best_id[8];
    __shared__ int s_best_val[8];
    __shared__ DraftCand s_wtop[8][64];
    __shared__ float s_prob[64];
    __shared__ int s_nkeep;

    if (top_k > 0 && top_k <= 64 && top_k < vocab) {
        block_extract_top64(lr, vocab, top_k, s_wtop);
        if (tid == 0) {
            const float row_max = s_wtop[0][0].score;
            if (isnan(row_max) || row_max <= -INFINITY) {
                s_nkeep = 0;
                s_res = -INFINITY;
            } else {
                const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -INFINITY;
                int n_keep = 0;
                ExactWeightSum z = exact_weight_zero();
#pragma unroll 1
                for (int j = 0; j < top_k; ++j) {
                    const DraftCand c = s_wtop[0][j];
                    if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
                    if (j > 0 && c.score < min_cut) break;
                    const float pw = safe_logit_weight_f(c.score, row_max, inv_temp);
                    s_prob[j] = pw;
                    exact_weight_add_f(z, pw);
                    ++n_keep;
                }
                if (top_p < 1.0f && exact_weight_nonzero(z) && n_keep > 1) {
                    ExactWeightSum cum = exact_weight_zero();
                    int keep_p = 0;
#pragma unroll 1
                    for (int j = 0; j < n_keep; ++j) {
                        exact_weight_add_f(cum, s_prob[j]);
                        keep_p = j + 1;
                        if (exact_weight_ge_top_p(cum, z, top_p)) break;
                    }
                    n_keep = keep_p;
                }
                s_nkeep = n_keep;
                s_res = row_max;
            }
        }
        __syncthreads();

        const int n_keep = s_nkeep;
        if (n_keep <= 0) {
            if (tid == 0) {
                out_ids[row] = 0;
                if (out_accept) out_accept[row] = (has_draft && draft_ids[row + 1] == 0) ? 1 : 0;
            }
            return;
        }
        const uint64_t abs_pos = pos0 + static_cast<uint64_t>(row);
        const double inv_td = static_cast<double>(inv_temp);
        int bval = 0;
        double best_sc = -INFINITY;
        int32_t best_id = s_wtop[0][0].id;
        if (tid < n_keep) {
            const DraftCand c = s_wtop[0][tid];
            const double p_unnorm = safe_logit_weight_d(c.score, s_res, inv_td);
            if (p_unnorm > 0.0) {
                const double u = ze_exp_race_u(seed, abs_pos, static_cast<uint32_t>(c.id));
                bval = 1;
                best_sc = log(u) / p_unnorm;
                best_id = c.id;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const int o_val = __shfl_xor_sync(0xffffffffu, bval, d);
            const double o_sc = __shfl_xor_sync(0xffffffffu, best_sc, d);
            const int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, d);
            if (o_val && (!bval || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
                bval = o_val;
                best_sc = o_sc;
                best_id = o_id;
            }
        }
        if (lane == 0 && warp < 2) {
            s_best_val[warp] = bval;
            s_best_sc[warp] = best_sc;
            s_best_id[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            int g_val = s_best_val[0];
            double g_sc = s_best_sc[0];
            int32_t g_id = g_val ? s_best_id[0] : s_wtop[0][0].id;
            if (n_keep > 32 && s_best_val[1] &&
                (!g_val || s_best_sc[1] > g_sc || (s_best_sc[1] == g_sc && s_best_id[1] < g_id))) {
                g_val = s_best_val[1];
                g_sc = s_best_sc[1];
                g_id = s_best_id[1];
            }
            out_ids[row] = g_id;
            if (out_accept) {
                out_accept[row] = (has_draft && g_id == draft_ids[row + 1]) ? 1 : 0;
            }
        }
        return;
    }

    float mx = -INFINITY;
    float mn = INFINITY;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!isnan(v)) {
            mx = fmaxf(mx, v);
            mn = fminf(mn, v);
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    }
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float fm = s_buf[0];
        for (int w = 1; w < 8; ++w) fm = fmaxf(fm, s_buf[w]);
        s_res = fm;
    }
    __syncthreads();
    const float row_max = s_res;
    if (lane == 0) s_buf[warp] = mn;
    __syncthreads();
    if (tid == 0) {
        float fn = s_buf[0];
        for (int w = 1; w < 8; ++w) fn = fminf(fn, s_buf[w]);
        s_res = fn;
    }
    __syncthreads();
    const float row_min = s_res;
    if (row_max <= -INFINITY) {
        if (tid == 0) {
            out_ids[row] = 0;
            if (out_accept) out_accept[row] = (has_draft && draft_ids[row + 1] == 0) ? 1 : 0;
        }
        return;
    }
    const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : row_min;
    float cutoff = fmaxf(min_cut, row_min);

    auto reduce_sum_exact = [&](ExactWeightSum val) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            ExactWeightSum other;
            other.w0 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w0), d));
            other.w1 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w1), d));
            other.w2 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w2), d));
            other.w3 = static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(val.w3), d));
            exact_weight_add_acc(val, other);
        }
        if (lane == 0) s_ewbuf[warp] = val;
        __syncthreads();
        if (tid == 0) {
            ExactWeightSum t = exact_weight_zero();
            for (int w = 0; w < 8; ++w) exact_weight_add_acc(t, s_ewbuf[w]);
            s_ewres = t;
        }
        __syncthreads();
        const ExactWeightSum out_v = s_ewres;
        __syncthreads();
        return out_v;
    };

    auto reduce_int_sum = [&](int cnt) {
        for (int d = 16; d > 0; d >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, d);
        if (lane == 0) s_buf[warp] = static_cast<float>(cnt);
        __syncthreads();
        if (tid == 0) {
            int t = 0;
            for (int w = 0; w < 8; ++w) t += static_cast<int>(s_buf[w]);
            s_ires = t;
        }
        __syncthreads();
        const int out_v = s_ires;
        __syncthreads();
        return out_v;
    };

    auto count_above = [&](float c, bool strict_gt) {
        int cnt = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            cnt += (!isnan(v) && (strict_gt ? (v > c) : (v >= c)));
        }
        return reduce_int_sum(cnt);
    };

    int k_eq_id_lim = vocab;
    if (top_k > 0 && top_k < vocab && count_above(cutoff, false) > top_k) {
        uint32_t lo_u = float_to_ordered_u32(cutoff);
        uint32_t hi_u = float_to_ordered_u32(row_max);
        while (lo_u < hi_u) {
            const uint32_t diff = hi_u - lo_u;
            const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
            const float mid = ordered_u32_to_float(mid_u);
            if (count_above(mid, false) >= top_k) lo_u = mid_u; else hi_u = mid_u - 1u;
        }
        cutoff = ordered_u32_to_float(lo_u);
        const int n_gt = count_above(cutoff, true);
        const int n_ge = count_above(cutoff, false);
        const int need_eq = max(0, top_k - n_gt);
        if (n_ge > top_k) {
            int id_lo = 0, id_hi = vocab;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                int ceq = 0;
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    ceq += (!isnan(v) && v == cutoff);
                }
                if (reduce_int_sum(ceq) >= need_eq) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            k_eq_id_lim = id_hi;
        }
    }

    auto is_kept = [&](int i, float v, float c, int eq_lim) {
        return !isnan(v) && ((v > c) || (v == c && i < eq_lim));
    };

    auto sum_filtered = [&](float c, int eq_lim) {
        ExactWeightSum s = exact_weight_zero();
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (is_kept(i, v, c, eq_lim)) exact_weight_add_f(s, safe_logit_weight_f(v, row_max, inv_temp));
        }
        return reduce_sum_exact(s);
    };
    if (top_p < 1.0f) {
        const ExactWeightSum z = sum_filtered(cutoff, k_eq_id_lim);
        if (exact_weight_nonzero(z)) {
            const float base_cut = cutoff;
            const int base_lim = k_eq_id_lim;
            uint32_t lo_u = float_to_ordered_u32(cutoff);
            uint32_t hi_u = float_to_ordered_u32(row_max);
            while (lo_u < hi_u) {
                const uint32_t diff = hi_u - lo_u;
                const uint32_t mid_u = lo_u + (diff >> 1) + (diff & 1u);
                const float mid = ordered_u32_to_float(mid_u);
                const int mid_lim = (mid > base_cut) ? vocab : base_lim;
                if (exact_weight_ge_top_p(sum_filtered(mid, mid_lim), z, top_p)) lo_u = mid_u; else hi_u = mid_u - 1u;
            }
            const float new_cut = ordered_u32_to_float(lo_u);
            const int max_eq_lim = (new_cut > base_cut) ? vocab : base_lim;
            ExactWeightSum s_gt_local = exact_weight_zero();
            for (int i = tid; i < vocab; i += blockDim.x) {
                const float v = lr[i];
                if (!isnan(v) && v > new_cut) exact_weight_add_f(s_gt_local, safe_logit_weight_f(v, row_max, inv_temp));
            }
            const ExactWeightSum s_gt = reduce_sum_exact(s_gt_local);
            int id_lo = 0, id_hi = max_eq_lim;
            while (id_lo < id_hi) {
                const int id_mid = id_lo + ((id_hi - id_lo) >> 1);
                ExactWeightSum s_eq_local = exact_weight_zero();
                for (int i = tid; i < id_mid; i += blockDim.x) {
                    const float v = lr[i];
                    if (!isnan(v) && v == new_cut) exact_weight_add_f(s_eq_local, safe_logit_weight_f(v, row_max, inv_temp));
                }
                ExactWeightSum s_tot = s_gt;
                exact_weight_add_acc(s_tot, reduce_sum_exact(s_eq_local));
                if (exact_weight_ge_top_p(s_tot, z, top_p)) id_hi = id_mid; else id_lo = id_mid + 1;
            }
            cutoff = new_cut;
            k_eq_id_lim = id_hi;
        }
    }

    const uint64_t abs_pos = pos0 + static_cast<uint64_t>(row);
    const double inv_td = static_cast<double>(inv_temp);
    int bval = 0;
    double best_sc = -INFINITY;
    int32_t best_id = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (!is_kept(i, v, cutoff, k_eq_id_lim)) continue;
        const double p_unnorm = safe_logit_weight_d(v, row_max, inv_td);
        if (p_unnorm <= 0.0) continue;
        const double u = ze_exp_race_u(seed, abs_pos, static_cast<uint32_t>(i));
        const double sc = log(u) / p_unnorm;
        if (!bval || sc > best_sc || (sc == best_sc && i < best_id)) {
            bval = 1;
            best_sc = sc;
            best_id = i;
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int o_val = __shfl_xor_sync(0xffffffffu, bval, d);
        const double o_sc = __shfl_xor_sync(0xffffffffu, best_sc, d);
        const int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, d);
        if (o_val && (!bval || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
            bval = o_val;
            best_sc = o_sc;
            best_id = o_id;
        }
    }
    if (lane == 0) {
        s_best_val[warp] = bval;
        s_best_sc[warp] = best_sc;
        s_best_id[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        int g_val = s_best_val[0];
        double g_sc = s_best_sc[0];
        int32_t g_id = g_val ? s_best_id[0] : 0;
        for (int w = 1; w < 8; ++w) {
            if (s_best_val[w] &&
                (!g_val || s_best_sc[w] > g_sc || (s_best_sc[w] == g_sc && s_best_id[w] < g_id))) {
                g_val = s_best_val[w];
                g_sc = s_best_sc[w];
                g_id = s_best_id[w];
            }
        }
        out_ids[row] = g_id;
        if (out_accept) {
            out_accept[row] = (has_draft && g_id == draft_ids[row + 1]) ? 1 : 0;
        }
    }
}

// Shared warp-register selector step for k_dflash_selector_chain15 & k_dflash_selector_chain_batched.
// - When st.inv_temp <= 0.0f: exact deterministic argmax (score desc, id asc) + one-hot q.
// - When st.inv_temp > 0.0f: exact temperature-matched stochastic proposal q over <=16 candidates
//   (with min_p + 16-lane warp-shuffle bitonic top_p) and matching out_cand_q so Leviathan verify
//   achieves optimal 1 - TV(p, q) acceptance while remaining 100% lossless to target distribution p.
// All 16 warps execute identically in registers -> ZERO extra CTA barrier!
__device__ __forceinline__ int32_t select_cand16_step(
    bool l_real, float l_score, int l_id,
    int r, int vocab, int warp, int lane,
    const DraftSampleState& st,
    float* __restrict__ out_q_row) {
    int bval = (l_real && !isnan(l_score)) ? 1 : 0;
    float bv = bval ? l_score : -INFINITY;
    int bi = bval ? lane : 0;
    int bid = bval ? l_id : 0;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
        if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
            bval = oval; bv = ov; bi = oi; bid = oid;
        }
    }
    const int win_valid = __shfl_sync(0xffffffffu, bval, 0);
    int argmax_lane = __shfl_sync(0xffffffffu, bi, 0);
    int argmax_id = __shfl_sync(0xffffffffu, bid, 0);
    const float max_s = __shfl_sync(0xffffffffu, bv, 0);
    bool has_q = (win_valid != 0);
    const uint32_t real_mask = __ballot_sync(0xffffffffu, l_real);
    if (!win_valid) {
        if (real_mask != 0u) {
            argmax_lane = __ffs(static_cast<int>(real_mask)) - 1;
            argmax_id = __shfl_sync(0xffffffffu, l_id, argmax_lane);
            has_q = true;
        } else {
            argmax_lane = -1;
            argmax_id = 0;
            has_q = false;
        }
    }

    if (!has_q || st.inv_temp <= 0.0f || !win_valid || !isfinite(max_s)) {
        const int safe_win_id = (has_q && argmax_id >= 0 && argmax_id < vocab) ? argmax_id : 0;
        if (warp == 0 && out_q_row && lane < 16) {
            out_q_row[lane] = (has_q && lane == argmax_lane) ? 1.0f : 0.0f;
        }
        return safe_win_id;
    }

    // Stochastic Leviathan proposal over the <=16 candidates (all warps deterministic via Philox).
    const float min_cut = (st.min_p > 0.0f) ? (max_s + logf(st.min_p) / st.inv_temp) : -INFINITY;
    float w = (l_real && !isnan(l_score) && (l_score >= min_cut || lane == argmax_lane))
                  ? safe_logit_weight_f(l_score, max_s, st.inv_temp)
                  : 0.0f;

    if (st.top_p > 0.0f && st.top_p < 1.0f) {
        // 16-lane descending bitonic sort on (w desc, orig_lane asc) in registers (lanes 0..15 isolated).
        float sw = (lane < 16) ? w : -1.0f;
        int oi = lane & 15;
#pragma unroll
        for (int k = 2; k <= 16; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int other = lane ^ j;
                const float osw = __shfl_xor_sync(0xffffffffu, sw, j);
                const int o_oi = __shfl_xor_sync(0xffffffffu, oi, j);
                const bool want_desc = ((lane & k) == 0);
                const bool a_better = (sw > osw) || (sw == osw && oi < o_oi);
                const bool take_other = ((lane < other) == want_desc) ? (!a_better) : a_better;
                if (lane < 16 && take_other) {
                    sw = osw;
                    oi = o_oi;
                }
            }
        }
        float sw_pos = (lane < 16 && sw > 0.0f) ? sw : 0.0f;
        float tot_w = sw_pos;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot_w += __shfl_xor_sync(0xffffffffu, tot_w, off);
        tot_w = __shfl_sync(0xffffffffu, tot_w, 0);
        float cum = sw_pos;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cum, off);
            if ((lane & 15) >= off) cum += prev;
        }
        const float prev_cum = cum - sw_pos;
        const bool kept = (lane < 16) && ((lane == 0) || (sw_pos > 0.0f && prev_cum < st.top_p * tot_w));
        uint32_t keep_mask = kept ? (1u << oi) : 0u;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) keep_mask |= __shfl_xor_sync(0xffffffffu, keep_mask, off);
        keep_mask = __shfl_sync(0xffffffffu, keep_mask, 0);
        if (lane < 16 && ((keep_mask >> lane) & 1u) == 0u) w = 0.0f;
    }

    float z = (lane < 16) ? w : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) z += __shfl_xor_sync(0xffffffffu, z, off);
    z = __shfl_sync(0xffffffffu, z, 0);

    const float q = (lane < 16)
                        ? ((z > 0.0f) ? (w / z) : ((lane == argmax_lane) ? 1.0f : 0.0f))
                        : 0.0f;

    float cdf = q;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
        if ((lane & 15) >= off) cdf += prev;
    }

    const uint4 r4 = philox4x32_10(
        make_uint4(static_cast<uint32_t>(r), st.step_idx, 0xDF1A54u, 0u),
        make_uint2(static_cast<uint32_t>(st.seed), static_cast<uint32_t>(st.seed >> 32)));
    const float u = u01_from_u32(r4.x);

    const uint32_t hit_mask = __ballot_sync(0xffffffffu, lane < 16 && q > 0.0f && cdf > u);
    const uint32_t pos_mask = __ballot_sync(0xffffffffu, lane < 16 && q > 0.0f);
    int final_lane = argmax_lane;
    if (hit_mask != 0u) {
        final_lane = __ffs(static_cast<int>(hit_mask)) - 1;
    } else if (pos_mask != 0u) {
        final_lane = 31 - __clz(pos_mask);
    }
    const int final_id = __shfl_sync(0xffffffffu, l_id, final_lane);
    const int safe_win_id = (final_id >= 0 && final_id < vocab) ? final_id : 0;

    if (warp == 0 && out_q_row && lane < 16) {
        out_q_row[lane] = q;
    }
    return safe_win_id;
}

// Single-launch 15-position fused selector (replaces k_dflash_pairs + k_dflash_choose).
// Launch: <<<1, 512, 0, w.stream>>> (16 warps, 1 warp per candidate c=0..15).
// Reads anchor & optional DraftSampleState from device pointers so it stays inside CUDA/HIP Graph graph_draft.
// Emits exact proposal distribution (one-hot when inv_temp<=0, stochastic softmax when inv_temp>0).
// Double-buffered 1-barrier selector chain with vectorized uint2 BF16 loads and cached candidates.
__global__ void k_dflash_selector_chain15(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,
    const float* __restrict__ gate,
    int32_t* GLIMMER_PDL_RESTRICT out_ids,
    float* GLIMMER_PDL_RESTRICT out_cand_q,
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt = nullptr,
    const DraftSampleState* __restrict__ d_sample = nullptr,
    float* __restrict__ out_cand_scores = nullptr) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_scores[2][16];
    __shared__ int32_t s_cand_id[2][16];
    __shared__ uint8_t s_cand_real[2][16];

    pdl::wait();
    pdl::trigger();

    const DraftSampleState st = d_sample ? *d_sample : DraftSampleState{0ULL, 0u, 0.0f, 1.0f, 0.0f};
    const bool vec4_ok = ((rank & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(pred_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(succ_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u);
    const int rank4 = rank >> 2;

    int32_t pred_id = pdl::ld_act(d_anchor);
    if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
    if (warp == 0 && lane == 0) out_ids[0] = pred_id;

    for (int r = 0; r < 15; ++r) {
        const int buf = r & 1;
        const int row_cnt = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + r)) : 16;
        const DraftCand* cp = cand + r * 16 + warp;
        const DraftCand succ{pdl::ld_act(&cp->score), pdl::ld_act(&cp->id)};
        const bool real_cand = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float v = 0.0f;
        if (real_cand) {
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(pred_id) * rank;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(succ.id) * rank;
            const float* g_row = gate + static_cast<size_t>(r) * rank;
            if (vec4_ok) {
                const uint2* p4 = reinterpret_cast<const uint2*>(p_row);
                const uint2* s4 = reinterpret_cast<const uint2*>(s_row);
                const float4* g4 = reinterpret_cast<const float4*>(g_row);
                for (int k4 = lane; k4 < rank4; k4 += 32) {
                    const uint2 pv = __ldg(p4 + k4);
                    const uint2 sv = __ldg(s4 + k4);
                    const float4 gv = __ldg(g4 + k4);
                    const float px0 = __uint_as_float((pv.x & 0xFFFFu) << 16);
                    const float px1 = __uint_as_float(pv.x & 0xFFFF0000u);
                    const float px2 = __uint_as_float((pv.y & 0xFFFFu) << 16);
                    const float px3 = __uint_as_float(pv.y & 0xFFFF0000u);
                    const float sx0 = __uint_as_float((sv.x & 0xFFFFu) << 16);
                    const float sx1 = __uint_as_float(sv.x & 0xFFFF0000u);
                    const float sx2 = __uint_as_float((sv.y & 0xFFFFu) << 16);
                    const float sx3 = __uint_as_float(sv.y & 0xFFFF0000u);
                    v = fmaf(px0 * gv.x, sx0, v);
                    v = fmaf(px1 * gv.y, sx1, v);
                    v = fmaf(px2 * gv.z, sx2, v);
                    v = fmaf(px3 * gv.w, sx3, v);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(p_row + k)))) * __ldg(g_row + k);
                    v = fmaf(a, glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(s_row + k)))), v);
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        if (lane == 0) {
            s_scores[buf][warp] = real_cand ? (succ.score + v) : -INFINITY;
            s_cand_id[buf][warp] = real_cand ? succ.id : 0;
            s_cand_real[buf][warp] = real_cand ? 1u : 0u;
        }
        // Single barrier per step (double-buffered slot buf = r & 1 is race-free across all 16 warps).
        __syncthreads();

        // All 16 warps independently reduce/sample s_scores[buf][0..15] in registers (ZERO 2nd barrier!).
        const bool l_real = (lane < 16) && (s_cand_real[buf][lane] != 0u);
        const float l_score = (lane < 16) ? s_scores[buf][lane] : -INFINITY;
        const int l_id = (lane < 16) ? s_cand_id[buf][lane] : 0;
        if (warp == 0 && out_cand_scores != nullptr && lane < 16) {
            out_cand_scores[r * 16 + lane] = l_real ? l_score : -INFINITY;
        }
        const int32_t safe_win_id = select_cand16_step(
            l_real, l_score, l_id, r, vocab, warp, lane, st,
            out_cand_q ? (out_cand_q + r * 16) : nullptr);
        if (warp == 0 && lane == 0) out_ids[r + 1] = safe_win_id;
        pred_id = safe_win_id;
    }
}

inline void launch_dflash_selector_chain15(
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const DraftCand* cand,
    const float* gate,
    int32_t* out_ids,
    float* out_cand_q,
    const int32_t* d_anchor,
    int rank, int vocab,
    const uint8_t* cand_cnt,
    cudaStream_t stream,
    const DraftSampleState* d_sample = nullptr,
    float* out_cand_scores = nullptr) {
    pdl::launch(k_dflash_selector_chain15, dim3(1), dim3(512), 0, stream,
                pred_cb, succ_cb, cand, gate, out_ids, out_cand_q, d_anchor, rank, vocab, cand_cnt, d_sample, out_cand_scores);
}

// Batched DFlash-2 rank-256 chain selector: B slots in parallel, offer_k steps each (1..15).
// Grid: (B), Block: 512 (16 warps per slot). Writes out_ids[b * (offer_k + 1) + 0..offer_k]
// and optional out_cand_q[(b * offer_k + r) * 16 + 0..15] / out_cand_scores[(b * offer_k + r) * 16 + 0..15].
__global__ void k_dflash_selector_chain_batched(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* __restrict__ cand,    // [B * offer_k, 16]
    const float* __restrict__ gate,        // [B * offer_k, rank]
    int32_t* __restrict__ out_ids,         // [B * (offer_k + 1)]
    const int32_t* __restrict__ d_anchors, // [B]
    int offer_k, int rank, int vocab,
    const uint8_t* __restrict__ cand_cnt = nullptr,
    float* __restrict__ out_cand_q = nullptr,
    const DraftSampleState* __restrict__ d_samples = nullptr,
    float* __restrict__ out_cand_scores = nullptr) {
    const int b = static_cast<int>(blockIdx.x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_scores[2][16];
    __shared__ int32_t s_cand_id[2][16];
    __shared__ uint8_t s_cand_real[2][16];

    const DraftSampleState st = d_samples ? d_samples[b] : DraftSampleState{0ULL, 0u, 0.0f, 1.0f, 0.0f};
    const bool vec4_ok = ((rank & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(pred_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(succ_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u);
    const int rank4 = rank >> 2;

    int32_t pred_id = d_anchors[b];
    if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
    int32_t* out_b = out_ids + static_cast<size_t>(b) * static_cast<size_t>(offer_k + 1);
    if (warp == 0 && lane == 0) out_b[0] = pred_id;

    const int row_base = b * offer_k;
    for (int r = 0; r < offer_k; ++r) {
        const int buf = r & 1;
        const int gr = row_base + r;
        const int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[gr]) : 16;
        const DraftCand succ = cand[gr * 16 + warp];
        const bool real_cand = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float v = 0.0f;
        if (real_cand) {
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(pred_id) * rank;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(succ.id) * rank;
            const float* g_row = gate + static_cast<size_t>(gr) * rank;
            if (vec4_ok) {
                const uint2* p4 = reinterpret_cast<const uint2*>(p_row);
                const uint2* s4 = reinterpret_cast<const uint2*>(s_row);
                const float4* g4 = reinterpret_cast<const float4*>(g_row);
                for (int k4 = lane; k4 < rank4; k4 += 32) {
                    const uint2 pv = __ldg(p4 + k4);
                    const uint2 sv = __ldg(s4 + k4);
                    const float4 gv = __ldg(g4 + k4);
                    const float px0 = __uint_as_float((pv.x & 0xFFFFu) << 16);
                    const float px1 = __uint_as_float(pv.x & 0xFFFF0000u);
                    const float px2 = __uint_as_float((pv.y & 0xFFFFu) << 16);
                    const float px3 = __uint_as_float(pv.y & 0xFFFF0000u);
                    const float sx0 = __uint_as_float((sv.x & 0xFFFFu) << 16);
                    const float sx1 = __uint_as_float(sv.x & 0xFFFF0000u);
                    const float sx2 = __uint_as_float((sv.y & 0xFFFFu) << 16);
                    const float sx3 = __uint_as_float(sv.y & 0xFFFF0000u);
                    v = fmaf(px0 * gv.x, sx0, v);
                    v = fmaf(px1 * gv.y, sx1, v);
                    v = fmaf(px2 * gv.z, sx2, v);
                    v = fmaf(px3 * gv.w, sx3, v);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(p_row + k)))) * __ldg(g_row + k);
                    v = fmaf(a, glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(s_row + k)))), v);
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        if (lane == 0) {
            s_scores[buf][warp] = real_cand ? (succ.score + v) : -INFINITY;
            s_cand_id[buf][warp] = real_cand ? succ.id : 0;
            s_cand_real[buf][warp] = real_cand ? 1u : 0u;
        }
        __syncthreads();

        const bool l_real = (lane < 16) && (s_cand_real[buf][lane] != 0u);
        const float l_score = (lane < 16) ? s_scores[buf][lane] : -INFINITY;
        const int l_id = (lane < 16) ? s_cand_id[buf][lane] : 0;
        if (warp == 0 && out_cand_scores != nullptr && lane < 16) {
            out_cand_scores[gr * 16 + lane] = l_real ? l_score : -INFINITY;
        }
        const int32_t safe_win_id = select_cand16_step(
            l_real, l_score, l_id, r, vocab, warp, lane, st,
            out_cand_q ? (out_cand_q + gr * 16) : nullptr);
        if (warp == 0 && lane == 0) out_b[r + 1] = safe_win_id;
        pred_id = safe_win_id;
    }
}

// Double-buffered cp.async + Q_TILE=8 FlashAttention-2 prefill (FP16 KV).
__device__ __forceinline__ void cp_async_cg_16b(void*, const void*, bool) {}

__device__ __forceinline__ void cp_async_commit() {}

template <int N> __device__ __forceinline__ void cp_async_wait_group() {}

__global__ void __launch_bounds__(256, 1) k_gqa_flash_tc_prefill_q8t_async(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int Q_TILE = 8;
    constexpr int K_TILE = 32;
    constexpr int D_PAD  = 136;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int row_base = static_cast<int>(blockIdx.x) * Q_TILE;
    const int kv_h     = static_cast<int>(blockIdx.y);
    const int h_base   = kv_h * 16;
    const int row      = row_base + warp;
    const bool row_ok  = (row < T);

    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos    = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + (Q_TILE - 1)) + 1;
    const int min_q_pos  = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;
    const int num_tiles  = (tile_k_end > tile_k_beg) ? ((tile_k_end - tile_k_beg + K_TILE - 1) / K_TILE) : 0;

    __shared__ __align__(16) __half s_k[2][K_TILE][D_PAD];
    __shared__ __align__(16) __half s_v[2][K_TILE][D_PAD];

    auto issue_kv_tile = [&](int stage, int kt0, int kt_len) {
        const int kv_mask = sw_pow2_mask(kv_cap);
#pragma unroll 1
        for (int idx = tid; idx < K_TILE * 16; idx += 256) {
            const int lt    = idx >> 4;
            const int lc    = idx & 15;
            const bool pred = (lt < kt_len);
            const int t_abs = kt0 + lt;
            const int slot  = sw_slot_fast(t_abs, kv_cap, kv_mask);
            const size_t kv_off = pred
                ? ((static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8)
                : 0u;
            cp_async_cg_16b(&s_k[stage][lt][lc * 8], cache_k + kv_off, pred);
            cp_async_cg_16b(&s_v[stage][lt][lc * 8], cache_v + kv_off, pred);
        }
        cp_async_commit();
    };

    if (num_tiles > 0) {
        issue_kv_tile(0, tile_k_beg, min(K_TILE, tile_k_end - tile_k_beg));
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur    = t & 1;
        const int nxt    = cur ^ 1;
        const int kt0    = tile_k_beg + t * K_TILE;
        const int kt_len = min(K_TILE, tile_k_end - kt0);

        const bool has_nxt = (t + 1 < num_tiles);
        if (has_nxt) {
            const int kt0_nxt = kt0 + K_TILE;
            issue_kv_tile(nxt, kt0_nxt, min(K_TILE, tile_k_end - kt0_nxt));
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if (row_ok) {
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[cur][kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0
                        ? pack_h2_raw(s_v[cur][kv0][d_col], s_v[cur][kv0 + 1][d_col])
                        : (ok_kv0_single ? pack_h2_raw(s_v[cur][kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1
                        ? pack_h2_raw(s_v[cur][kv1][d_col], s_v[cur][kv1 + 1][d_col])
                        : (ok_kv1_single ? pack_h2_raw(s_v[cur][kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}

// ---- Asymmetric Peer Direct Hardware Signaling (ISO from RubenTorney/Strata#2) ----
__global__ void k_peer_copy_and_signal(const float* __restrict__ src,
                                       float* __restrict__ dst_mapped,
                                       int n_floats,
                                       int* __restrict__ d_blocks_finished,
                                       uint32_t* __restrict__ d_flag_dev,
                                       uint32_t val) {
    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    for (int i = (n4 << 2) + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(d_blocks_finished, 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            *d_blocks_finished = 0;
            __threadfence_system();
            *d_flag_dev = val;
            __threadfence_system();
        }
    }
}

__global__ void k_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*d_flag_dev < want_val) {
            // Hardware PCIe spin-poll until peer finishes copy + threadfence_system
        }
        __threadfence_system();
    }
}

// Sparse repeat / frequency / presence penalty update matching strata::qwen35::apply_penalties.
// Each (row, tok_id) pair in a single launch must be unique.
__global__ void k_apply_penalties_sparse(float* __restrict__ logits, int vocab,
                                         const int32_t* __restrict__ rows,
                                         const int32_t* __restrict__ tok_ids,
                                         const int32_t* __restrict__ counts,
                                         int n_entries,
                                         float repeat, float freq, float present) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int id = tok_ids[idx];
    const int c = counts[idx];
    if (id < 0 || id >= vocab || c <= 0) return;
    const int row = rows[idx];
    float& v = logits[static_cast<size_t>(row) * vocab + id];
    if (repeat != 1.0f) v = (v > 0.0f) ? (v / repeat) : (v * repeat);
    v -= static_cast<float>(c) * freq + present;
}

// Opt-in batched per-row sparse penalty update (GLIMMER_BATCH_SYNC_CONSOLIDATE=1):
// eliminates inter-row host syncs while keeping exact per-(row, tok_id, count) arithmetic.
__global__ void k_apply_penalties_sparse_per_row(float* __restrict__ logits, int vocab,
                                                 const int32_t* __restrict__ rows,
                                                 const int32_t* __restrict__ tok_ids,
                                                 const int32_t* __restrict__ counts,
                                                 int n_entries,
                                                 const float* __restrict__ row_repeat,
                                                 const float* __restrict__ row_freq,
                                                 const float* __restrict__ row_present) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int id = tok_ids[idx];
    const int c = counts[idx];
    if (id < 0 || id >= vocab || c <= 0) return;
    const int row = rows[idx];
    const float repeat = row_repeat[row];
    const float freq = row_freq[row];
    const float present = row_present[row];
    float& v = logits[static_cast<size_t>(row) * vocab + id];
    if (repeat != 1.0f) v = (v > 0.0f) ? (v / repeat) : (v * repeat);
    v -= static_cast<float>(c) * freq + present;
}

// ============================================================================
// Speed-Up Fused Kernels (Stacked-KV Writer, Fused Logits Epilogue,
// Fused DFlash-2 Pre-Layer, Batched Paged-KV GQA-16 Decode C1..C64)
// ============================================================================

// 1. Fused QK-Norm + Local-Only RoPE + KV Cache Writer from Stacked [T, 2*n_kv*head_dim] K+V Output.
// Reads Q [T, n_head*head_dim] (in-place, nullable) and stacked KV [T, 2*n_kv*head_dim]
// (K = [0 .. n_kv*head_dim-1], V = [n_kv*head_dim .. 2*n_kv*head_dim-1]), applies q_norm + k_norm +
// conditional interleaved/split RoPE (is_local), and writes directly into FP16 / Q8_0 / Q5_0 / Q4_0 / Q4_1 / NVFP4.
// Supports both single-request linear/compact-ring (PAGED=false) and batched paged/per-slot-ring (PAGED=true).
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 64 threads (head_dim=128).
template <KvCacheFmt FMT, bool PAGED>
__global__ void __launch_bounds__(64) k_qk_norm_rope_kv_stacked(
    float* __restrict__ q,
    const float* __restrict__ kv_stacked,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    void* __restrict__ cache_k,
    void* __restrict__ cache_v,
    const int* __restrict__ d_pos,            // single-request pos0 (when PAGED=false)
    const int* __restrict__ d_slot_ids,       // [B] slot IDs (when PAGED=true)
    const int* __restrict__ d_slot_pos,       // [B] absolute positions (when PAGED=true)
    const int* __restrict__ d_page_tables,    // [max_slots, max_pages_per_slot] (when PAGED=true && ring_cap<=0)
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int ring_cap,
    bool interleaved_rope = true,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;

    int abs_pos = 0;
    int slot_id = 0;
    if constexpr (PAGED) {
        slot_id = d_slot_ids[row];
        abs_pos = d_slot_pos[row];
        if (slot_id < 0 || abs_pos < 0) return;
    } else {
        abs_pos = (*d_pos) + row;
    }
    const int rope_pos = (d_tree_depth != nullptr)
        ? ((PAGED ? (abs_pos - row) : (*d_pos)) + d_tree_depth[row])
        : abs_pos;

    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);
    const size_t kv_row_stride = static_cast<size_t>(2 * n_kv) * head_dim;

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = kv_stacked + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (is_local) {
        const float freq = rope_inv_freq(tid, head_dim, rope_base);
        float sn, cs;
        rope_sincos(rope_pos, freq, sn, cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
        return;
    }

    size_t phys_slot = 0;
    if constexpr (PAGED) {
        if (ring_cap > 0) {
            const int rslot = sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap));
            phys_slot = static_cast<size_t>(slot_id) * static_cast<size_t>(ring_cap) + static_cast<size_t>(rslot);
        } else {
            const int page_idx = (page_size == 64) ? (abs_pos >> 6) : (abs_pos / page_size);
            const int page_off = (page_size == 64) ? (abs_pos & 63) : (abs_pos - page_idx * page_size);
            if (page_idx < 0 || page_idx >= max_pages_per_slot) return;
            const int phys_page = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + page_idx];
            if (phys_page < 0) return;
            phys_slot = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(page_off);
        }
    } else {
        phys_slot = static_cast<size_t>(sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap)));
    }

    const float* vr = kv_stacked + static_cast<size_t>(row) * kv_row_stride +
                      static_cast<size_t>(n_kv + kv_h) * head_dim;

    if constexpr (FMT == KvCacheFmt::Fp16) {
        __half* ck = static_cast<__half*>(cache_k);
        __half* cv = static_cast<__half*>(cache_v);
        const size_t dst_off = (phys_slot * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)) * head_dim;
        ck[dst_off + i0] = __float2half_rn(x0);
        ck[dst_off + i1] = __float2half_rn(x1);
        cv[dst_off + i0] = __float2half_rn(vr[i0]);
        cv[dst_off + i1] = __float2half_rn(vr[i1]);
    } else {
        __shared__ float s_kbuf[128];
        __shared__ float s_vbuf[128];
        s_kbuf[i0] = x0; s_kbuf[i1] = x1;
        s_vbuf[i0] = vr[i0]; s_vbuf[i1] = vr[i1];
        __syncthreads();

        if constexpr (FMT == KvCacheFmt::Q8_0) {
            const int nv = n_kv * head_dim;
            const int stride = kv8_stride(n_kv, head_dim);
            int8_t* kcell = static_cast<int8_t*>(cache_k) + phys_slot * stride;
            int8_t* vcell = static_cast<int8_t*>(cache_v) + phys_slot * stride;
            const int base = kv_h * head_dim;
            const int grp = tid >> 4;
            const int gl = tid & 15;
            const int k0 = grp * 32 + gl * 2;
            const int k1 = k0 + 1;
            const float kx0 = s_kbuf[k0], kx1 = s_kbuf[k1];
            const float vx0 = s_vbuf[k0], vx1 = s_vbuf[k1];
            float ak = fmaxf(fabsf(kx0), fabsf(kx1));
            float av = fmaxf(fabsf(vx0), fabsf(vx1));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
                av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
            }
            const float dk = fmaxf(ak, 1e-8f) / 127.0f;
            const float dv = fmaxf(av, 1e-8f) / 127.0f;
            const float idk = 1.0f / dk;
            const float idv = 1.0f / dv;
            kcell[base + k0] = static_cast<int8_t>(lrintf(kx0 * idk));
            kcell[base + k1] = static_cast<int8_t>(lrintf(kx1 * idk));
            vcell[base + k0] = static_cast<int8_t>(lrintf(vx0 * idv));
            vcell[base + k1] = static_cast<int8_t>(lrintf(vx1 * idv));
            if (gl == 0) {
                const int g_abs = (base >> 5) + grp;
                reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
                reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
            }
        } else if constexpr (FMT == KvCacheFmt::Q4_1) {
            const int stride = kv_q4_1_stride(n_kv, head_dim);
            const int b_base = kv_h * (head_dim >> 5);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = warp * 2 + pass;
                const int j = lane;
                auto q41_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 32 + j];
                    float vmin = xf, vmax = xf;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                    }
                    const __half m_h = __float2half_rn(q81_finite_clamp(vmin));
                    const float m_f = __half2float(m_h);
                    const float range = fmaxf(0.0f, vmax - m_f);
                    const __half d_h = __float2half_rn(q81_finite_clamp(range * (1.0f / 15.0f)));
                    const float d_f = __half2float(d_h);
                    const float id = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
                    const int xi = (d_f > 0.0f) ? min(15, max(0, __float2int_rn((xf - m_f) * id))) : 0;
                    const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                    uint8_t* dst = cell + (b_base + grp) * 20;
                    if (j == 0) *reinterpret_cast<__half2*>(dst) = __halves2half2(d_h, m_h);
                    if (j < 16) dst[4 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                };
                q41_blk(s_kbuf, kcell);
                q41_blk(s_vbuf, vcell);
            }
        } else if constexpr (FMT == KvCacheFmt::NvFp4) {
            const int stride = kv_nvfp4_stride(n_kv, head_dim);
            const int b_base = kv_h * (head_dim >> 4);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
            const int hw = tid >> 4;
            const int gl = tid & 15;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = hw * 2 + pass;
                auto fp4_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 16 + gl];
                    float amax = fabsf(xf);
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    uint8_t s_raw = nvfp4_f32_to_e4m3(amax * (1.0f / 6.0f));
                    if (amax > 0.0f && s_raw == 0u) s_raw = 1u;
                    const float sf = nvfp4_e4m3_to_f32(s_raw);
                    const float inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    const uint32_t nib = (sf > 0.0f) ? static_cast<uint32_t>(nvfp4_f32_to_e2m1(xf * inv_s)) : 0u;
                    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
                    uint8_t* dst = cell + (b_base + grp) * 9;
                    if (gl == 0) dst[0] = s_raw;
                    if ((gl & 1) == 0) dst[1 + (gl >> 1)] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                };
                fp4_blk(s_kbuf, kcell);
                fp4_blk(s_vbuf, vcell);
            }
        } else {
            constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
            constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
            const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
            const int b_base = kv_h * (head_dim >> 5);
            uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
            uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int grp = warp * 2 + pass;
                const int j = lane;
                auto kvq_blk = [&](const float* sbuf, uint8_t* cell) {
                    const float xf = sbuf[grp * 32 + j];
                    float vmax = xf;
                    int vidx = j;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                        const int oi = __shfl_xor_sync(0xffffffffu, vidx, off);
                        if constexpr (IS_Q5) {
                            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && oi < vidx)) { vmax = o; vidx = oi; }
                        } else {
                            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) { vmax = o; vidx = oi; }
                        }
                    }
                    const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                    const float id = (d != 0.0f) ? __frcp_rn(d) : 0.0f;
                    const int xi = IS_Q5
                        ? min(31, max(0, static_cast<int>(__fadd_rn(__fmul_rn(xf, id), 16.5f))))
                        : min(15, max(0, __float2int_rn(xf * id + 8.0f)));
                    const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                    uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                    if (j == 0) {
                        const uint16_t dh = __half_as_ushort(__float2half_rn(d));
                        dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                        dst[1] = static_cast<uint8_t>(dh >> 8);
                    }
                    if constexpr (IS_Q5) {
                        uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << j;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) qh |= __shfl_xor_sync(0xffffffffu, qh, off);
                        if (j < 4) dst[2 + j] = static_cast<uint8_t>(qh >> (8 * j));
                        if (j < 16) dst[6 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                    } else {
                        if (j < 16) dst[2 + j] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                    }
                };
                kvq_blk(s_kbuf, kcell);
                kvq_blk(s_vbuf, vcell);
            }
        }
    }
}

// Phase 3: 1-Wave32 (32 threads) Zero-LDS, Zero-Barrier float4 QK-Norm + RoPE + Stacked KV Write
// for head_dim == 128, interleaved_rope == true, FMT in {Fp16, Q8_0, Q4_1}!
// Eliminates all 3 __syncthreads() barriers, 1 KiB LDS s_kbuf/s_vbuf, and 4x scalar loads/stores.
template <KvCacheFmt FMT, bool PAGED>
__global__ void __launch_bounds__(32) k_qk_norm_rope_kv_stacked_w32(
    float* __restrict__ q,
    const float* __restrict__ kv_stacked,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    void* __restrict__ cache_k,
    void* __restrict__ cache_v,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv,
    float eps, float rope_base, bool is_local, int ring_cap,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
    constexpr int D = 128;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;

    int abs_pos = 0;
    int slot_id = 0;
    if constexpr (PAGED) {
        slot_id = d_slot_ids[row];
        abs_pos = d_slot_pos[row];
        if (slot_id < 0 || abs_pos < 0) return;
    } else {
        abs_pos = (*d_pos) + row;
    }
    const int rope_pos = (d_tree_depth != nullptr)
        ? ((PAGED ? (abs_pos - row) : (*d_pos)) + d_tree_depth[row])
        : abs_pos;

    const size_t kv_row_stride = static_cast<size_t>(2 * n_kv) * D;
    float4 xv;
    if (is_q) {
        const float* qr = q + (static_cast<size_t>(row) * n_head + h) * D;
        xv = reinterpret_cast<const float4*>(qr)[lane];
    } else {
        const float* kr = kv_stacked + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(kv_h) * D;
        xv = reinterpret_cast<const float4*>(kr)[lane];
    }

    // Match 64-thread k_qk_norm_rope_kv_stacked reduction tree order to 0 ULP:
    // 64-thread warp 0 (tid=0..31 -> lanes 0..15) and warp 1 (tid=32..63 -> lanes 16..31)
    // reduce off=16,8,4,2 on even/odd pairs separately, then off=1 (p0+p1), then warp_sq[0]+warp_sq[1].
    float p0 = xv.x * xv.x + xv.y * xv.y;
    float p1 = xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        p0 += __shfl_xor_sync(0xffffffffu, p0, off);
        p1 += __shfl_xor_sync(0xffffffffu, p1, off);
    }
    const float half_sq = p0 + p1;
    const float tot_sq = half_sq + __shfl_xor_sync(0xffffffffu, half_sq, 16);
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);

    const float4 nw = reinterpret_cast<const float4*>(is_q ? q_norm : k_norm)[lane];
    float k0 = xv.x * inv * nw.x;
    float k1 = xv.y * inv * nw.y;
    float k2 = xv.z * inv * nw.z;
    float k3 = xv.w * inv * nw.w;

    if (is_local) {
        const float f0 = rope_inv_freq(2 * lane,     D, rope_base);
        const float f1 = rope_inv_freq(2 * lane + 1, D, rope_base);
        float sn0, cs0, sn1, cs1;
        rope_sincos(rope_pos, f0, sn0, cs0);
        rope_sincos(rope_pos, f1, sn1, cs1);
        const float rk0 = k0 * cs0 - k1 * sn0;
        const float rk1 = k0 * sn0 + k1 * cs0;
        const float rk2 = k2 * cs1 - k3 * sn1;
        const float rk3 = k2 * sn1 + k3 * cs1;
        k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * D;
        reinterpret_cast<float4*>(qr)[lane] = make_float4(k0, k1, k2, k3);
        return;
    }

    size_t phys_slot = 0;
    if constexpr (PAGED) {
        if (ring_cap > 0) {
            const int rslot = sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap));
            phys_slot = static_cast<size_t>(slot_id) * static_cast<size_t>(ring_cap) + static_cast<size_t>(rslot);
        } else {
            const int page_idx = (page_size == 64) ? (abs_pos >> 6) : (abs_pos / page_size);
            const int page_off = (page_size == 64) ? (abs_pos & 63) : (abs_pos - page_idx * page_size);
            if (page_idx < 0 || page_idx >= max_pages_per_slot) return;
            const int phys_page = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + page_idx];
            if (phys_page < 0) return;
            phys_slot = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(page_off);
        }
    } else {
        phys_slot = static_cast<size_t>(sw_slot_fast(abs_pos, ring_cap, sw_pow2_mask(ring_cap)));
    }

    const float* vr = kv_stacked + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(n_kv + kv_h) * D;
    const float4 vv = reinterpret_cast<const float4*>(vr)[lane];

    if constexpr (FMT == KvCacheFmt::Fp16) {
        __half* ck = static_cast<__half*>(cache_k);
        __half* cv = static_cast<__half*>(cache_v);
        const size_t dst_off = (phys_slot * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)) * D;
        const __half2 kh0 = __floats2half2_rn(k0, k1), kh1 = __floats2half2_rn(k2, k3);
        const __half2 vh0 = __floats2half2_rn(vv.x, vv.y), vh1 = __floats2half2_rn(vv.z, vv.w);
        *reinterpret_cast<uint2*>(ck + dst_off + lane * 4) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kh0), *reinterpret_cast<const uint32_t*>(&kh1));
        *reinterpret_cast<uint2*>(cv + dst_off + lane * 4) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&vh0), *reinterpret_cast<const uint32_t*>(&vh1));
    } else if constexpr (FMT == KvCacheFmt::Q8_0) {
        const int nv = n_kv * D;
        const int stride = kv8_stride(n_kv, D);
        int8_t* kcell = static_cast<int8_t*>(cache_k) + phys_slot * stride;
        int8_t* vcell = static_cast<int8_t*>(cache_v) + phys_slot * stride;
        const int base = kv_h * D;
        const int grp = lane >> 3;
        const int gl  = lane & 7;
        float ak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        float av = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        }
        const float dk = fmaxf(ak, 1e-8f) / 127.0f;
        const float dv = fmaxf(av, 1e-8f) / 127.0f;
        const float idk = 1.0f / dk;
        const float idv = 1.0f / dv;
        const uint32_t pk_k =
            static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(k0 * idk)))) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(k1 * idk)))) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(k2 * idk)))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(k3 * idk)))) << 24);
        const uint32_t pk_v =
            static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(vv.x * idv)))) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(vv.y * idv)))) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(vv.z * idv)))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(vv.w * idv)))) << 24);
        reinterpret_cast<uint32_t*>(kcell + base)[lane] = pk_k;
        reinterpret_cast<uint32_t*>(vcell + base)[lane] = pk_v;
        if (gl == 0) {
            const int g_abs = (base >> 5) + grp;
            reinterpret_cast<__half*>(kcell + nv)[g_abs] = __float2half_rn(dk);
            reinterpret_cast<__half*>(vcell + nv)[g_abs] = __float2half_rn(dv);
        }
    } else if constexpr (FMT == KvCacheFmt::Q4_1) {
        const int stride = kv_q4_1_stride(n_kv, D);
        const int b_base = kv_h * (D >> 5);
        uint8_t* kcell = static_cast<uint8_t*>(cache_k) + phys_slot * stride;
        uint8_t* vcell = static_cast<uint8_t*>(cache_v) + phys_slot * stride;
        const int grp = lane >> 3;
        const int gl  = lane & 7;
        auto q41_w32 = [&](float a0, float a1, float a2, float a3, uint8_t* cell) {
            float vmin = fminf(fminf(a0, a1), fminf(a2, a3));
            float vmax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, o));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            }
            const __half m_h = __float2half_rn(q81_finite_clamp(vmin));
            const float m_f  = __half2float(m_h);
            const float range = fmaxf(0.0f, vmax - m_f);
            const __half d_h = __float2half_rn(q81_finite_clamp(range * (1.0f / 15.0f)));
            const float d_f  = __half2float(d_h);
            const float id   = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
            const uint32_t q0 = (d_f > 0.0f) ? static_cast<uint32_t>(min(15, max(0, __float2int_rn((a0 - m_f) * id)))) : 0u;
            const uint32_t q1 = (d_f > 0.0f) ? static_cast<uint32_t>(min(15, max(0, __float2int_rn((a1 - m_f) * id)))) : 0u;
            const uint32_t q2 = (d_f > 0.0f) ? static_cast<uint32_t>(min(15, max(0, __float2int_rn((a2 - m_f) * id)))) : 0u;
            const uint32_t q3 = (d_f > 0.0f) ? static_cast<uint32_t>(min(15, max(0, __float2int_rn((a3 - m_f) * id)))) : 0u;
            const uint32_t pk_lo = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const uint32_t pk_hi = __shfl_down_sync(0xffffffffu, pk_lo, 4);
            uint8_t* dst = cell + (b_base + grp) * 20;
            if (gl == 0) *reinterpret_cast<__half2*>(dst) = __halves2half2(d_h, m_h);
            if (gl < 4) *reinterpret_cast<uint32_t*>(dst + 4 + gl * 4) = pk_lo | (pk_hi << 4);
        };
        q41_w32(k0, k1, k2, k3, kcell);
        q41_w32(vv.x, vv.y, vv.z, vv.w, vcell);
    }
}

inline void launch_qk_norm_rope_kv_stacked(
    KvCacheFmt fmt,
    float* q, const float* kv_stacked,
    const float* q_norm, const float* k_norm,
    void* cache_k, void* cache_v,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int ring_cap,
    cudaStream_t stream, bool interleaved_rope = true,
    const int32_t* d_tree_depth = nullptr) {
    const dim3 grid(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(T));
    static const bool use_qk_w32 = []() {
        const char* e = std::getenv("GLIMMER_QK_W32");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool a16 = ((reinterpret_cast<uintptr_t>(kv_stacked) & 15u) == 0u) &&
                     ((q == nullptr) || ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u)) &&
                     ((q_norm == nullptr) || ((reinterpret_cast<uintptr_t>(q_norm) & 15u) == 0u)) &&
                     ((reinterpret_cast<uintptr_t>(k_norm) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(cache_k) & 7u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(cache_v) & 7u) == 0u);
    if (use_qk_w32 && head_dim == 128 && interleaved_rope && a16) {
        if (fmt == KvCacheFmt::Fp16) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Fp16, false><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, eps, rope_base, is_local, ring_cap, d_tree_depth);
            return;
        }
        if (fmt == KvCacheFmt::Q8_0) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Q8_0, false><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, eps, rope_base, is_local, ring_cap, d_tree_depth);
            return;
        }
        if (fmt == KvCacheFmt::Q4_1) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Q4_1, false><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, eps, rope_base, is_local, ring_cap, d_tree_depth);
            return;
        }
    }
    const unsigned blk = static_cast<unsigned>(head_dim >> 1);
    switch (fmt) {
        case KvCacheFmt::Fp16:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Fp16, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q8_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q8_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q5_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q5_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q4_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_0, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q4_1:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_1, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::NvFp4:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::NvFp4, false><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, d_pos, nullptr, nullptr, nullptr, 0, 64,
                n_head, n_kv, head_dim, eps, rope_base, is_local, ring_cap, interleaved_rope, d_tree_depth);
            break;
    }
}

inline void launch_qk_norm_rope_kv_stacked_paged(
    KvCacheFmt fmt,
    float* q, const float* kv_stacked,
    const float* q_norm, const float* k_norm,
    void* cache_k, void* cache_v,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool is_local, int swa_cap,
    cudaStream_t stream, bool interleaved_rope = true,
    const int32_t* d_tree_depth = nullptr) {
    const dim3 grid(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(B));
    static const bool use_qk_w32_p = []() {
        const char* e = std::getenv("GLIMMER_QK_W32");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool a16 = ((reinterpret_cast<uintptr_t>(kv_stacked) & 15u) == 0u) &&
                     ((q == nullptr) || ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u)) &&
                     ((q_norm == nullptr) || ((reinterpret_cast<uintptr_t>(q_norm) & 15u) == 0u)) &&
                     ((reinterpret_cast<uintptr_t>(k_norm) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(cache_k) & 7u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(cache_v) & 7u) == 0u);
    if (use_qk_w32_p && head_dim == 128 && interleaved_rope && a16) {
        if (fmt == KvCacheFmt::Fp16) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Fp16, true><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, eps, rope_base, is_local, swa_cap, d_tree_depth);
            return;
        }
        if (fmt == KvCacheFmt::Q8_0) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Q8_0, true><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, eps, rope_base, is_local, swa_cap, d_tree_depth);
            return;
        }
        if (fmt == KvCacheFmt::Q4_1) {
            k_qk_norm_rope_kv_stacked_w32<KvCacheFmt::Q4_1, true><<<grid, 32, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, eps, rope_base, is_local, swa_cap, d_tree_depth);
            return;
        }
    }
    const unsigned blk = static_cast<unsigned>(head_dim >> 1);
    switch (fmt) {
        case KvCacheFmt::Fp16:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Fp16, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q8_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q8_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q5_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q5_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q4_0:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_0, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::Q4_1:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::Q4_1, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
        case KvCacheFmt::NvFp4:
            k_qk_norm_rope_kv_stacked<KvCacheFmt::NvFp4, true><<<grid, blk, 0, stream>>>(
                q, kv_stacked, q_norm, k_norm, cache_k, cache_v, nullptr, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, eps, rope_base, is_local, swa_cap, interleaved_rope, d_tree_depth);
            break;
    }
}

// 2. Fused Logits Epilogue (output_multiplier + softcap(20.0) + argmax / topk16).
// Eliminates the redundant 202,048 x 4 B HBM read+write round-trip of k_softcap_scale.
__device__ __forceinline__ float glimmer_logit_epilogue(float v, float scale, float softcap) {
    v *= scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

__global__ void __launch_bounds__(256) k_logits_epilogue_argmax_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    int vocab, int splits, float scale, float softcap) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
        const float4 raw = __ldg(lr4 + i4);
        const float vx = glimmer_logit_epilogue(raw.x, scale, softcap);
        const float vy = glimmer_logit_epilogue(raw.y, scale, softcap);
        const float vz = glimmer_logit_epilogue(raw.z, scale, softcap);
        const float vw = glimmer_logit_epilogue(raw.w, scale, softcap);
        const int base = i4 << 2;
        if (!isnan(vx) && (vx > best_v || (vx == best_v && base < best_i))) { best_v = vx; best_i = base; }
        if (!isnan(vy) && (vy > best_v || (vy == best_v && base + 1 < best_i))) { best_v = vy; best_i = base + 1; }
        if (!isnan(vz) && (vz > best_v || (vz == best_v && base + 2 < best_i))) { best_v = vz; best_i = base + 2; }
        if (!isnan(vw) && (vw > best_v || (vw == best_v && base + 3 < best_i))) { best_v = vw; best_i = base + 3; }
    }
    if (sp == splits - 1) {
        for (int i = (v4 << 2) + tid; i < vocab; i += 256) {
            const float v = glimmer_logit_epilogue(lr[i], scale, softcap);
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? s_val[lane] : -INFINITY;
        int fi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, fi, d);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) part[row * splits + sp] = {fv, fi};
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_argmax(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    int vocab, float scale, float softcap) {
    const int row = static_cast<int>(blockIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = static_cast<int>(threadIdx.x); i < vocab; i += 256) {
        const float v = glimmer_logit_epilogue(lr[i], scale, softcap);
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
        }
        out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
    }
}

inline void launch_logits_epilogue_argmax(
    const float* raw_logits, DraftCand* part_scratch, int32_t* out_ids,
    int T, int vocab, float logit_scale, float logit_softcap, cudaStream_t stream) {
    if ((vocab & 3) == 0 && part_scratch != nullptr) {
        const int splits = (T <= 4) ? 32 : 20;
        k_logits_epilogue_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(T)), 256, 0, stream>>>(
            raw_logits, part_scratch, vocab, splits, logit_scale, logit_softcap);
        k_argmax_s2<<<static_cast<unsigned>(T), 32, 0, stream>>>(
            part_scratch, out_ids, splits, vocab);
    } else {
        k_logits_epilogue_argmax<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            raw_logits, out_ids, vocab, logit_scale, logit_softcap);
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_topk16_s1(
    const float* __restrict__ logits, DraftCand* __restrict__ part,
    uint8_t* __restrict__ part_cnt, int vocab, int splits,
    float scale, float softcap) {
    const int sp = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    auto insert_cand = [&](float cv, int ci, float& thresh, int& last_id, uint8_t& cnt) {
        if (isnan(cv)) return;
        const bool enters = (cnt < 16) || (cv > thresh) || (cv == thresh && ci < last_id);
        if (enters) {
            if (lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) {
                    w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                } else {
                    pos = 16;
                }
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    };

    const int v4 = vocab >> 2;
    const int c4 = (v4 + splits - 1) / splits;
    const int s4 = sp * c4;
    const int e4 = min(v4, s4 + c4);
    const float4* lr4 = reinterpret_cast<const float4*>(lr);

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base4 = s4; base4 < e4; base4 += 256) {
        const int i4 = base4 + tid;
        float4 v = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (i4 < e4) {
            const float4 raw = __ldg(lr4 + i4);
            v.x = glimmer_logit_epilogue(raw.x, scale, softcap);
            v.y = glimmer_logit_epilogue(raw.y, scale, softcap);
            v.z = glimmer_logit_epilogue(raw.z, scale, softcap);
            v.w = glimmer_logit_epilogue(raw.w, scale, softcap);
        }
        const bool not_full = (cnt < 16);
        const int id0 = i4 << 2;
        const bool ok0 = !isnan(v.x) && (not_full || v.x > thresh || (v.x == thresh && id0 < last_id));
        const bool ok1 = !isnan(v.y) && (not_full || v.y > thresh || (v.y == thresh && (id0 + 1) < last_id));
        const bool ok2 = !isnan(v.z) && (not_full || v.z > thresh || (v.z == thresh && (id0 + 2) < last_id));
        const bool ok3 = !isnan(v.w) && (not_full || v.w > thresh || (v.w == thresh && (id0 + 3) < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, (i4 < e4) && (ok0 || ok1 || ok2 || ok3));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const int ci0 = (base4 + warp * 32 + src) << 2;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float lane_v = (j == 0) ? v.x : ((j == 1) ? v.y : ((j == 2) ? v.z : v.w));
                const float cv = __shfl_sync(0xffffffffu, lane_v, src);
                insert_cand(cv, ci0 + j, thresh, last_id, cnt);
            }
        }
    }
    if (sp == splits - 1 && (vocab & 3) != 0) {
        const int i = (v4 << 2) + tid;
        const float v = (i < vocab) ? glimmer_logit_epilogue(lr[i], scale, softcap) : -INFINITY;
        const bool not_full = (cnt < 16);
        unsigned int mask = __ballot_sync(
            0xffffffffu, (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id)));
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = (v4 << 2) + warp * 32 + src;
            insert_cand(cv, ci, thresh, last_id, cnt);
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        DraftCand* dst = part + (row * splits + sp) * 16;
        uint8_t merged_cnt = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                if (bval) { dst[k] = {bv, bi}; ++merged_cnt; }
                else { dst[k] = {-INFINITY, 0}; }
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0) part_cnt[row * splits + sp] = merged_cnt;
    }
}

__global__ void __launch_bounds__(256) k_logits_epilogue_topk16(
    const float* __restrict__ logits, DraftCand* __restrict__ out,
    int vocab, float scale, float softcap, uint8_t* __restrict__ out_cnt = nullptr) {
    const int row = static_cast<int>(blockIdx.x);
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ DraftCand w_cand[8][16];
    __shared__ uint8_t w_cnt[8];
    if (lane < 16) w_cand[warp][lane] = {-INFINITY, 0};
    if (lane == 0) w_cnt[warp] = 0;
    __syncwarp();

    uint8_t cnt = 0;
    float thresh = -INFINITY;
    int last_id = 0;
    for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        const float v = (i < vocab) ? glimmer_logit_epilogue(lr[i], scale, softcap) : -INFINITY;
        const bool not_full = (cnt < 16);
        const bool hit = (i < vocab) && !isnan(v) && (not_full || v > thresh || (v == thresh && i < last_id));
        unsigned int mask = __ballot_sync(0xffffffffu, hit);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float cv = __shfl_sync(0xffffffffu, v, src);
            const int ci = base + warp * 32 + src;
            if ((cnt < 16 || cv > thresh || (cv == thresh && ci < last_id)) && lane == 0) {
                DraftCand* wc = w_cand[warp];
                const int cur_n = static_cast<int>(w_cnt[warp]);
                int pos = cur_n;
                if (cur_n < 16) w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                else pos = 16;
                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                    if (pos < 16) wc[pos] = wc[pos - 1];
                    --pos;
                }
                if (pos < 16) wc[pos] = {cv, ci};
            }
            __syncwarp();
            cnt = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<int>(w_cnt[warp]), 0));
            if (cnt == 16) {
                thresh = __shfl_sync(0xffffffffu, w_cand[warp][15].score, 0);
                last_id = __shfl_sync(0xffffffffu, w_cand[warp][15].id, 0);
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int my_cnt = (lane < 8) ? static_cast<int>(w_cnt[lane]) : 0;
        int ptr = 0;
        bool cur_valid = (lane < 8) && (ptr < my_cnt);
        DraftCand cur = cur_valid ? w_cand[lane][0] : DraftCand{-INFINITY, 0};
        uint8_t valid_n = 0;
#pragma unroll 1
        for (int k = 0; k < 16; ++k) {
            int bval = cur_valid ? 1 : 0;
            float bv = cur.score;
            int bi = cur.id;
            int bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                    bval = oval; bv = ov; bi = oi; bw = ow;
                }
            }
            if (lane == 0) {
                const bool valid = (bval != 0 && bi >= 0 && bi < vocab && !isnan(bv));
                out[row * 16 + k] = valid ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
                if (valid) ++valid_n;
            }
            if (bval && cur_valid && lane == bw) {
                ++ptr;
                cur_valid = (ptr < my_cnt);
                cur = cur_valid ? w_cand[lane][ptr] : DraftCand{-INFINITY, 0};
            }
        }
        if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
    }
}

// Adapt NoTensorStrata's register-resident partial top-k to Glimmer's
// scaled, soft-capped scores. Preserve the smaller-ID tie break and
// distinguish valid -infinity from padding and NaNs.
__device__ __forceinline__ void draft_wave_best(float& score, int& id, int first) {
#pragma unroll
    for (int step = first; step; step >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, score, step);
        const int idx = __shfl_xor_sync(0xffffffffu, id, step);
        if (other > score || (other == score && idx < id)) {
            score = other;
            id = idx;
        }
    }
}

template<int ITEMS>
__global__ void __launch_bounds__(256) draft_top16_w32(
    const float* logits, DraftCand* part, uint8_t* counts, int vocab, float scale, float cap) {
    constexpr int invalid = 0x7fffffff;
    const int tid = threadIdx.x, row = blockIdx.y, slice = blockIdx.x;
    const int off = (row * 32 + slice);
    const int base = slice * (256 * ITEMS);
    __shared__ DraftCand best[8];
    __shared__ int winner;
    float values[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int id = base + tid + 256*j;
        values[j] = id < vocab ? glimmer_logit_epilogue(logits[size_t(row)*vocab + id], scale, cap) : NAN;
    }
    int count = 0;
    for (int k = 0; k < 16; ++k) {
        float v = -INFINITY;
        int idx = invalid;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int id = base + tid + j * 256;
            if (values[j] > v || (values[j] == v && id < idx)) {
                v = values[j];
                idx = id;
            }
        }
        draft_wave_best(v, idx, 16);
        if ((tid & 31) == 0) best[tid >> 5] = {v, idx};
        __syncthreads();
        if (tid < 32) {
            v = tid < 8 ? best[tid].score : -INFINITY;
            idx = tid < 8 ? best[tid].id : invalid;
            draft_wave_best(v, idx, 4);
            if (!tid) {
                winner = idx;
                part[off * 16 + k] = {v, idx == invalid ? 0 : idx};
                count += idx != invalid;
            }
        }
        __syncthreads();
        const int drop = winner;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j)
            if (drop == base + tid + j * 256) values[j] = NAN;
    }
    if (!tid) counts[off] = uint8_t(count);
}

inline void launch_logits_epilogue_topk16(
    const float* raw_logits, DraftCand* part_scratch, uint8_t* part_cnt_scratch,
    DraftCand* out_cands, uint8_t* out_cnt,
    int T, int vocab, float logit_scale, float logit_softcap, cudaStream_t stream, bool wave32 = false) {
    if (wave32 && part_scratch && part_cnt_scratch && vocab <= 262144) {
        const dim3 grid(32, unsigned(T));
        if (vocab <= 131072)
            draft_top16_w32<16><<<grid, 256, 0, stream>>>(raw_logits, part_scratch, part_cnt_scratch, vocab, logit_scale, logit_softcap);
        else
            draft_top16_w32<32><<<grid, 256, 0, stream>>>(raw_logits, part_scratch, part_cnt_scratch, vocab, logit_scale, logit_softcap);
        k_topk16_s2<<<unsigned(T), 32, 0, stream>>>(part_scratch, part_cnt_scratch, out_cands, 32, vocab, out_cnt);
        return;
    }
    if ((vocab & 3) == 0 && part_scratch != nullptr && part_cnt_scratch != nullptr) {
        constexpr int kSplits = 16;
        k_logits_epilogue_topk16_s1<<<dim3(kSplits, static_cast<unsigned>(T)), 256, 0, stream>>>(
            raw_logits, part_scratch, part_cnt_scratch, vocab, kSplits, logit_scale, logit_softcap);
        k_topk16_s2<<<static_cast<unsigned>(T), 32, 0, stream>>>(
            part_scratch, part_cnt_scratch, out_cands, kSplits, vocab, out_cnt);
    } else {
        k_logits_epilogue_topk16<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            raw_logits, out_cands, vocab, logit_scale, logit_softcap, out_cnt);
    }
}

// 3. Fused DFlash-2 Pre-Layer Kernel (2-step grouped conv + residual add + RMSNorm + Q8_1 quantization).
// Grid: (rows), Block: 512 (16 warps, 1 warp = 32 contiguous channels = 1 Q8_1 block).
// Updates res_io[0..rows-1] in-place with conv(branch, delta, base, side); then for rows b >= norm_row_start,
// emits RMSNorm(res_io[b], norm_w, eps) into out_norm[b - norm_row_start] (if non-null) and Q8_1 into
// out_q8_1[b - norm_row_start] (if non-null and H % 32 == 0).
__global__ void __launch_bounds__(512) k_dflash_conv_add_rmsnorm_q8_1(
    float* __restrict__ res_io,             // [rows, H] updated in-place
    const float* __restrict__ branch,       // [rows, H] read-only conv input
    const float* __restrict__ delta,        // [rows, 1664]
    const float* __restrict__ base,         // [4, H]
    const float* __restrict__ norm_w,       // [H] or nullptr (if null, skips norm & Q8_1)
    float* __restrict__ out_norm,           // [rows - norm_row_start, H] or [B*norm_keep_k, H] or nullptr
    Q81BlockRaw* __restrict__ out_q8_1,     // [rows - norm_row_start, H / 32] or [B*norm_keep_k, H / 32] or nullptr
    int rows, int H, int side, float eps,
    int norm_row_start = 0,
    int block_m = 0,
    int norm_keep_k = 0) {
    constexpr int kWarps = 16;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(b) * H;
    const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bk_cur = base + side * 2 * H;
    const float* bk_prev = bk_cur + H;

    constexpr int kMaxRegBlks = 16; // 16 * 512 = 8192 elements in VGPRs -> 0 B static LDS (4x occupancy!)
    __shared__ float warp_sum[kWarps];

    const bool is_block_start = (block_m > 0) ? ((b % block_m) == 0) : (b == 0);
    const bool sliced_batched = (block_m > 0 && norm_keep_k > 0);
    const int local_m = sliced_batched ? (b % block_m) : b;
    const int slot_b  = sliced_batched ? (b / block_m) : 0;
    const bool do_norm = (norm_w != nullptr) &&
                         (sliced_batched ? (local_m >= 1 && local_m <= norm_keep_k) : (b >= norm_row_start));
    const int n_blks = H >> 5;
    const bool use_reg = (n_blks <= kMaxRegBlks * kWarps);
    float u_reg[kMaxRegBlks];

    float sq_sum = 0.0f;
    for (int iter = 0, blk = warp; blk < n_blks; ++iter, blk += kWarps) {
        const int c = (blk << 5) + lane;
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * branch[row_off + c];
        const float p = is_block_start ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * branch[row_off - H + c]);
        const float u = res_io[row_off + c] + (a + p);
        res_io[row_off + c] = u;
        if (do_norm) {
            if (use_reg) u_reg[iter] = u;
            sq_sum = fmaf(u, u, sq_sum);
        }
    }
    // Tail elements if H is not divisible by 32
    for (int c = (n_blks << 5) + tid; c < H; c += 512) {
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * branch[row_off + c];
        const float p = is_block_start ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * branch[row_off - H + c]);
        const float u = res_io[row_off + c] + (a + p);
        res_io[row_off + c] = u;
        if (do_norm) {
            sq_sum = fmaf(u, u, sq_sum);
        }
    }
    if (!do_norm) return;

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

    const int out_b = sliced_batched ? (slot_b * norm_keep_k + (local_m - 1)) : (b - norm_row_start);
    const size_t out_row_off = static_cast<size_t>(out_b) * H;
    const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);

    for (int iter = 0, blk = warp; blk < n_blks; ++iter, blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_reg ? u_reg[iter] : res_io[row_off + c];
        const float v = u * inv * __ldg(norm_w + c);
        if (out_norm != nullptr) out_norm[out_row_off + c] = v;
        if (emit_q8) {
            // Exact 0-ULP warp Q8_1 quantizer (1 d-div/warp broadcast + exact v/d + off=16..1 sum)
            // matching baseline draft Q8_1 bit-for-bit while keeping 0-LDS VGPR u_reg[] occupancy.
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            float d = 0.0f;
            if (lane == 0) d = q81_finite_clamp(q81_div_full(amax, 127.0f));
            d = __shfl_sync(0xffffffffu, d, 0);
            int8_t q = 0;
            if (amax != 0.0f && d != 0.0f) {
                const float qf = roundf(q81_div_full(v, d));
                q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            const size_t q_blk = static_cast<size_t>(out_b) * n_blks + blk;
            out_q8_1[q_blk].qs[lane] = q;
            if (lane == 0) {
                out_q8_1[q_blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
            }
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < H; c += 512) {
            const float u = res_io[row_off + c];
            out_norm[out_row_off + c] = u * inv * __ldg(norm_w + c);
        }
    }
}

inline void launch_dflash_conv_add_rmsnorm_q8_1(
    float* res_io, const float* branch, const float* delta, const float* base,
    const float* norm_w, float* out_norm, Q81BlockRaw* out_q8_1,
    int rows, int H, int side, float eps, cudaStream_t stream,
    int norm_row_start = 0, int block_m = 0, int norm_keep_k = 0) {
    if (rows <= 0 || H <= 0) return;
    k_dflash_conv_add_rmsnorm_q8_1<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        res_io, branch, delta, base, norm_w, out_norm, out_q8_1,
        rows, H, side, eps, norm_row_start, block_m, norm_keep_k);
}

// Companion fused pre-QKV / pre-FFN conv(side=0) + Q8_1 quantization (eliminates separate k_quantize_q8_1).
// Grid: (rows), Block: 512 (H must be divisible by 32 for out_q8_1).
__global__ void __launch_bounds__(512) k_dflash_conv_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ base,
    float* __restrict__ out_f32,          // [rows, H] or nullptr
    Q81BlockRaw* __restrict__ out_q8_1,   // [rows, H / 32] or nullptr
    int rows, int H, int side,
    int block_m = 0) {
    constexpr int kWarps = 16;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(b) * H;
    const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bk_cur = base + side * 2 * H;
    const float* bk_prev = bk_cur + H;
    const int n_blks = H >> 5;
    const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);
    const bool is_block_start = (block_m > 0) ? ((b % block_m) == 0) : (b == 0);

    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const int g = c >> 4;
        const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * x[row_off + c];
        const float p = is_block_start ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * x[row_off - H + c]);
        const float v = a + p;
        if (out_f32 != nullptr) out_f32[row_off + c] = v;
        if (emit_q8) {
            float amax = fabsf(v);
            float sum = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            float d = 0.0f;
            if (lane == 0) d = q81_finite_clamp(q81_div_full(amax, 127.0f));
            d = __shfl_sync(0xffffffffu, d, 0);
            int8_t q = 0;
            if (amax != 0.0f && d != 0.0f) {
                const float qf = roundf(q81_div_full(v, d));
                q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
            }
            const size_t q_blk = static_cast<size_t>(b) * n_blks + blk;
            out_q8_1[q_blk].qs[lane] = q;
            if (lane == 0) {
                out_q8_1[q_blk].ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
            }
        }
    }
    if (out_f32 != nullptr) {
        for (int c = (n_blks << 5) + tid; c < H; c += 512) {
            const int g = c >> 4;
            const float a = (__ldg(bk_cur + c) + __ldg(delta_b + g)) * x[row_off + c];
            const float p = is_block_start ? 0.0f : ((__ldg(bk_prev + c) + __ldg(delta_b + 416 + g)) * x[row_off - H + c]);
            out_f32[row_off + c] = a + p;
        }
    }
}

inline void launch_dflash_conv_q8_1(
    const float* x, const float* delta, const float* base,
    float* out_f32, Q81BlockRaw* out_q8_1,
    int rows, int H, int side, cudaStream_t stream,
    int block_m = 0) {
    if (rows <= 0 || H <= 0) return;
    k_dflash_conv_q8_1<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        x, delta, base, out_f32, out_q8_1, rows, H, side, block_m);
}

// 4. Batched Paged-KV GQA-16 Decode Attention (C1..C64) in ONE graph-capturable launch.
// Reads static device arrays d_slot_ids[B], d_slot_pos[B], and d_page_tables[slot][page_idx]
// (global paged layers, page_size=64, FP16/Q8_0/Q4_1/NVFP4/Q5_0/Q4_0) or per-slot SWA rings
// (slot * swa_cap + (pos % swa_cap) for local layers), plus fused attn_gate sigmoid multiplication.
template <KvCacheFmt FMT>
__device__ __forceinline__ void kv_load_vec4(
    const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    size_t phys_tok, int kvh, int n_kv, int head_dim, int lane,
    float4& out_k, float4& out_v) {
    if constexpr (FMT == KvCacheFmt::Fp16) {
        const __half* ck = static_cast<const __half*>(cache_k);
        const __half* cv = static_cast<const __half*>(cache_v);
        const size_t off = (phys_tok * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * head_dim + 4 * lane;
        const uint2 ku = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(ck + off));
        const uint2 vu = glimmer_ldcs_u2(reinterpret_cast<const uint2*>(cv + off));
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        out_k = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        out_v = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    } else if constexpr (FMT == KvCacheFmt::Q8_0) {
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        const int k_base = kvh * head_dim + 4 * lane;
        const int grp = k_base >> 5;
        const int8_t* kcell = static_cast<const int8_t*>(cache_k) + phys_tok * stride;
        const int8_t* vcell = static_cast<const int8_t*>(cache_v) + phys_tok * stride;
        const char4 kq = glimmer_ldcs_char4(kcell + k_base);
        const char4 vq = glimmer_ldcs_char4(vcell + k_base);
        const float ks = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(kcell + nv) + grp));
        const float vs = __half2float(glimmer_ldcs_half(reinterpret_cast<const __half*>(vcell + nv) + grp));
        out_k = make_float4(kq.x * ks, kq.y * ks, kq.z * ks, kq.w * ks);
        out_v = make_float4(vq.x * vs, vq.y * vs, vq.z * vs, vq.w * vs);
    } else if constexpr (FMT == KvCacheFmt::Q4_1) {
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int elem0 = (4 * lane) & 31;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * 20;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * 20;
        out_k = kv_q4_1_ld4_cs(kblk, elem0);
        out_v = kv_q4_1_ld4_cs(vblk, elem0);
    } else if constexpr (FMT == KvCacheFmt::NvFp4) {
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int blk_idx = kvh * (head_dim >> 4) + ((4 * lane) >> 4);
        const int elem0 = (4 * lane) & 15;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * 9;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * 9;
        out_k = kv_nvfp4_ld4_cs(kblk, elem0);
        out_v = kv_nvfp4_ld4_cs(vblk, elem0);
    } else {
        constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int elem0 = (4 * lane) & 31;
        const uint8_t* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * stride + blk_idx * BLK_BYTES;
        const uint8_t* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * stride + blk_idx * BLK_BYTES;
        out_k = make_float4(
            kvq_ld_elem_cs(kblk, elem0 + 0, IS_Q5), kvq_ld_elem_cs(kblk, elem0 + 1, IS_Q5),
            kvq_ld_elem_cs(kblk, elem0 + 2, IS_Q5), kvq_ld_elem_cs(kblk, elem0 + 3, IS_Q5));
        out_v = make_float4(
            kvq_ld_elem_cs(vblk, elem0 + 0, IS_Q5), kvq_ld_elem_cs(vblk, elem0 + 1, IS_Q5),
            kvq_ld_elem_cs(vblk, elem0 + 2, IS_Q5), kvq_ld_elem_cs(vblk, elem0 + 3, IS_Q5));
    }
}

// GQA-16 SMEM-tiled batched paged decode (n_head / n_kv == 16, head_dim == 128).
// Loads each KV tile ONCE into SMEM and reuses across all 16 query heads of (kvh, b).
// Grid: (n_kv, B), Block: 256 (8 warps, 2 query heads/warp).
template <KvCacheFmt FMT, bool IS_SWA, bool FAST_EX2 = false>
__global__ void GLIMMER_GQA_SPLIT_LB k_gqa16_paged_batched_decode(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128, kHeadsPerWarp = 2, kTileP = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    const int kvh  = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
#pragma unroll
        for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
            const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
            const size_t out_off = (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane;
            *reinterpret_cast<float4*>(out + out_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const float scale2 = scale * kLog2e;
    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;

    float qv[kHeadsPerWarp][4];
    float acc[kHeadsPerWarp][4];
    float m[kHeadsPerWarp];
    float ls[kHeadsPerWarp];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        const float4 q4 = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane);
        qv[hq][0] = q4.x * scale2;
        qv[hq][1] = q4.y * scale2;
        qv[hq][2] = q4.z * scale2;
        qv[hq][3] = q4.w * scale2;
        acc[hq][0] = acc[hq][1] = acc[hq][2] = acc[hq][3] = 0.0f;
        m[hq] = -INFINITY;
        ls[hq] = 0.0f;
    }

    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];
    __shared__ uint8_t s_valid[kTileP];

    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    for (int p_base = 0; p_base < n_pos; p_base += kTileP) {
        const int tile_n = min(kTileP, n_pos - p_base);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + warp;
            if (tp < tile_n) {
                const int abs_k = p0 + p_base + tp;
                bool ok = true;
                size_t phys_tok = 0;
                if constexpr (IS_SWA) {
                    const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
                    phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
                } else {
                    const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
                    const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
                    const int phys_page = slot_pt[p_idx];
                    if (phys_page < 0) {
                        ok = false;
                    } else {
                        phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) +
                                   static_cast<size_t>(p_off);
                    }
                }
                if (lane == 0) s_valid[tp] = ok ? 1u : 0u;
                if (ok) {
                    float4 kf, vf;
                    kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
                    *reinterpret_cast<float4*>(&s_k[tp][4 * lane]) = kf;
                    *reinterpret_cast<float4*>(&s_v[tp][4 * lane]) = vf;
                }
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#pragma unroll 1
#endif
        for (int tp = 0; tp < tile_n; ++tp) {
            if (!s_valid[tp]) continue;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const float d = fmaf(qv[hq][0], kf.x,
                                fmaf(qv[hq][1], kf.y,
                                fmaf(qv[hq][2], kf.z, qv[hq][3] * kf.w)));
                const float s = lane_sum(d);
                const float cur_m = m[hq];
                if (s > cur_m) {
                    const float corr = (cur_m > -INFINITY) ? attn_exp2(cur_m - s, FAST_EX2) : 0.0f;
                    ls[hq] = ls[hq] * corr + 1.0f;
                    m[hq]  = s;
                    acc[hq][0] = fmaf(acc[hq][0], corr, vf.x);
                    acc[hq][1] = fmaf(acc[hq][1], corr, vf.y);
                    acc[hq][2] = fmaf(acc[hq][2], corr, vf.z);
                    acc[hq][3] = fmaf(acc[hq][3], corr, vf.w);
                } else {
                    const float e = attn_exp2(s - cur_m, FAST_EX2);
                    ls[hq] += e;
                    acc[hq][0] = fmaf(e, vf.x, acc[hq][0]);
                    acc[hq][1] = fmaf(e, vf.y, acc[hq][1]);
                    acc[hq][2] = fmaf(e, vf.z, acc[hq][2]);
                    acc[hq][3] = fmaf(e, vf.w, acc[hq][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
        const size_t out_off = (static_cast<size_t>(b) * n_head + h) * kWidth + 4 * lane;
        const float inv_l = (ls[hq] > 0.0f) ? (1.0f / ls[hq]) : 0.0f;
        float4 ov = make_float4(acc[hq][0] * inv_l, acc[hq][1] * inv_l,
                                acc[hq][2] * inv_l, acc[hq][3] * inv_l);
        if (attn_gate != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(attn_gate + out_off);
            ov.x *= 1.0f / (1.0f + expf(-gv.x));
            ov.y *= 1.0f / (1.0f + expf(-gv.y));
            ov.z *= 1.0f / (1.0f + expf(-gv.z));
            ov.w *= 1.0f / (1.0f + expf(-gv.w));
        }
        *reinterpret_cast<float4*>(out + out_off) = ov;
    }
}
#undef GLIMMER_GQA_SPLIT_LB

// General warp-parallel batched paged decode fallback (for any n_head / n_kv ratio, head_dim == 128).
// Grid: (n_head, B), Block: 256 (8 warps).
template <KvCacheFmt FMT, bool IS_SWA>
__global__ void __launch_bounds__(256, 2) k_gqa_paged_batched_decode_w(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_slot_pos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qoff = (static_cast<size_t>(b) * n_head + h) * kWidth;

    const int slot = d_slot_ids[b];
    const int q_pos = d_slot_pos[b];
    if (slot < 0 || q_pos < 0) {
        if (tid < kWidth) out[qoff + tid] = 0.0f;
        return;
    }

    const int kvh = h / (n_head / n_kv);
    const int end_p = q_pos + 1;
    const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    const int n_pos = max(0, end_p - p0);
    const int sw_mask = IS_SWA ? sw_pow2_mask(swa_cap) : -1;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    const float4 qv = *reinterpret_cast<const float4*>(q + qoff + 4 * lane);
    float l = 0.0f, m = -INFINITY, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int p = warp; p < n_pos; p += kWarps) {
        const int abs_k = p0 + p;
        size_t phys_tok = 0;
        if constexpr (IS_SWA) {
            const int rslot = sw_slot_fast(abs_k, swa_cap, sw_mask);
            phys_tok = static_cast<size_t>(slot) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rslot);
        } else {
            const int p_idx = (page_size == 64) ? (abs_k >> 6) : (abs_k / page_size);
            const int p_off = (page_size == 64) ? (abs_k & 63) : (abs_k - p_idx * page_size);
            const int phys_page = slot_pt[p_idx];
            if (phys_page < 0) continue;
            phys_tok = static_cast<size_t>(phys_page) * static_cast<size_t>(page_size) + static_cast<size_t>(p_off);
        }
        float4 kf, vf;
        kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
        const float d = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const float s = lane_sum(d) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        a0 = fmaf(a0, corr, e * vf.x);
        a1 = fmaf(a1, corr, e * vf.y);
        a2 = fmaf(a2, corr, e * vf.z);
        a3 = fmaf(a3, corr, e * vf.w);
    }

    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
    sh[warp][4 * lane + 0] = a0;
    sh[warp][4 * lane + 1] = a1;
    sh[warp][4 * lane + 2] = a2;
    sh[warp][4 * lane + 3] = a3;
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (tid == 0) {
        float mx = sm[0], denom = 0.0f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = (sm[w] > -INFINITY) ? expf(sm[w] - mx) : 0.0f;
            denom += sl[w] * sw[w];
        }
        sl[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    if (tid < kWidth) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][tid] * sw[w];
        float res = v * sl[0];
        if (attn_gate != nullptr) {
            const float g = attn_gate[qoff + tid];
            res *= 1.0f / (1.0f + expf(-g));
        }
        out[qoff + tid] = res;
    }
}

namespace detail {
template <KvCacheFmt FMT, bool IS_SWA>
inline void dispatch_paged_batched_decode_impl(
    const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    const int* d_slot_ids, const int* d_slot_pos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale, bool fast_ex2, cudaStream_t stream) {
    if (n_kv > 0 && (n_head / n_kv) == 16 && head_dim == 128) {
        const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(B));
        if (fast_ex2) {
            k_gqa16_paged_batched_decode<FMT, IS_SWA, true><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, sw_win, swa_cap, scale);
        } else {
            k_gqa16_paged_batched_decode<FMT, IS_SWA, false><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, head_dim, sw_win, swa_cap, scale);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
        k_gqa_paged_batched_decode_w<FMT, IS_SWA><<<grid, 256, 0, stream>>>(
            q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
            d_page_tables, max_pages_per_slot, page_size,
            n_head, n_kv, head_dim, sw_win, swa_cap, scale);
    }
}
} // namespace detail

inline void launch_gqa_paged_batched_decode(
    KvCacheFmt fmt,
    const float* q,
    const void* cache_k,
    const void* cache_v,
    const float* attn_gate,
    float* out,
    const int* d_slot_ids,
    const int* d_slot_pos,
    const int* d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int B, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale,
    bool fast_ex2,
    cudaStream_t stream) {
    if (B <= 0 || n_head <= 0 || n_kv <= 0) return;
    if (swa_cap > 0) {
        switch (fmt) {
            case KvCacheFmt::Fp16:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Fp16, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q8_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q8_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q5_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q5_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_0, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_1:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_1, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::NvFp4:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::NvFp4, true>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
        }
    } else {
        switch (fmt) {
            case KvCacheFmt::Fp16:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Fp16, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q8_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q8_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q5_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q5_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_0:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_0, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::Q4_1:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::Q4_1, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
            case KvCacheFmt::NvFp4:
                detail::dispatch_paged_batched_decode_impl<KvCacheFmt::NvFp4, false>(
                    q, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos,
                    d_page_tables, max_pages_per_slot, page_size,
                    B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fast_ex2, stream);
                break;
        }
    }
}

// ============================================================================
// Wave-3A Optimization Kernels:
//   A) Fused RMSNorm -> Q8_1 and Residual + RMSNorm(post) + RMSNorm(pre) -> Q8_1
//   B) GPU Batched Embedding Gather (BF16 / Q8_0 / F16 / F32, GPU or host-mapped)
// ============================================================================

// Register-only float4-vectorized RMSNorm -> Q8_1 (1024 threads, 0 SMEM for x, 8-lane sub-warp quant, PDL).
// Requires (n_embd & 127) == 0, n_embd <= kBlock * kMaxV4 * 4, and 16B-aligned float pointers.
template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_rmsnorm_q8_1_vec4(
    const float* GLIMMER_PDL_RESTRICT x,
    const float* __restrict__ w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float eps) {
    constexpr int kWarps = kBlock >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = n_embd >> 2;
    const int n_blks = n_embd >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    const float4* xr4 = reinterpret_cast<const float4*>(x + row_off);
    const float4* wr4 = reinterpret_cast<const float4*>(w);
    float4* yr4 = (out_norm != nullptr) ? reinterpret_cast<float4*>(out_norm + row_off) : nullptr;
    Q81BlockRaw* q_row = (out_q8_1 != nullptr) ? (out_q8_1 + static_cast<size_t>(row) * static_cast<size_t>(n_blks)) : nullptr;

    __shared__ float warp_sum[kWarps];
    float4 xreg[kMaxV4];

    pdl::wait();
    pdl::trigger();

    float sq_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 v = pdl::ld_act(xr4 + idx);
            xreg[k] = v;
            sq_sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_sum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 wv = __ldg(wr4 + idx);
            const float4 u = xreg[k];
            const float4 v = make_float4(u.x * inv * wv.x, u.y * inv * wv.y,
                                         u.z * inv * wv.z, u.w * inv * wv.w);
            if (yr4 != nullptr) yr4[idx] = v;
            if (q_row != nullptr) q81_quant_subwarp4_write(v, lane, q_row + (idx >> 3));
        }
    }
}

// Register-only float4-vectorized Post-Branch RMSNorm + Residual Add + Pre-Next RMSNorm -> Q8_1 (PDL).
// Zero 32 KiB SMEM staging for n_embd <= 8192, 1024 threads (2 float4/thread on n_embd=6656), 8-lane sub-warp quant.
template <int kBlock, int kMaxV4>
__global__ void __launch_bounds__(kBlock) k_residual_rmsnorm_q8_1_vec4(
    float* GLIMMER_PDL_RESTRICT res,
    const float* GLIMMER_PDL_RESTRICT branch,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float post_eps,
    float pre_eps) {
    constexpr int kWarps = kBlock >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = n_embd >> 2;
    const int n_blks = n_embd >> 5;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    float4* rr4 = reinterpret_cast<float4*>(res + row_off);
    const float4* br4 = reinterpret_cast<const float4*>(branch + row_off);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    float4* yr4 = (out_norm != nullptr) ? reinterpret_cast<float4*>(out_norm + row_off) : nullptr;
    Q81BlockRaw* q_row = (out_q8_1 != nullptr) ? (out_q8_1 + static_cast<size_t>(row) * static_cast<size_t>(n_blks)) : nullptr;

    __shared__ float warp_sum_b[kWarps];
    __shared__ float warp_sum_r[kWarps];
    float4 reg[kMaxV4];

    pdl::wait();
    pdl::trigger();

    // 1. Load branch once (LDG.128) + RMSNorm sum (post_eps)
    float bsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 b = pdl::ld_act(br4 + idx);
            reg[k] = b;
            bsum = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, bsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Update res in-place (LDG.128 + STG.128), keep updated u in reg[k], accumulate rsum (pre_eps)
    float rsum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 r = pdl::ld_act(rr4 + idx);
            const float4 pw = __ldg(pw4 + idx);
            const float4 b = reg[k];
            const float4 u = make_float4(fmaf(b.x * binv, pw.x, r.x),
                                         fmaf(b.y * binv, pw.y, r.y),
                                         fmaf(b.z * binv, pw.z, r.z),
                                         fmaf(b.w * binv, pw.w, r.w));
            rr4[idx] = u;
            reg[k] = u;
            rsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, rsum))));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = (kWarps >> 1); d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit optional out_norm (STG.128) + 8-lane sub-warp Q8_1 quant (1 div/block + STG.U32)
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int idx = tid + k * kBlock;
        if (idx < n4) {
            const float4 nw = __ldg(nw4 + idx);
            const float4 u = reg[k];
            const float4 v = make_float4(u.x * rinv * nw.x, u.y * rinv * nw.y,
                                         u.z * rinv * nw.z, u.w * rinv * nw.w);
            if (yr4 != nullptr) yr4[idx] = v;
            if (q_row != nullptr) q81_quant_subwarp4_write(v, lane, q_row + (idx >> 3));
        }
    }
}

// Fused RMSNorm + optional FP32 out_norm + direct warp-shuffle Q8_1 output (1 warp = 32 elements = 1 block).
// Grid: (T), Block: 512 (16 warps). Uses 32 KiB static SMEM for n_embd <= 8192 (zero re-reads of x).
__global__ void __launch_bounds__(512) k_rmsnorm_q8_1(
    const float* GLIMMER_PDL_RESTRICT x,
    const float* __restrict__ w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    const float* xr = x + row_off;

    __shared__ float s_u[8192];
    __shared__ float warp_sum[kWarps];

    pdl::wait();
    pdl::trigger();

    const bool use_smem = (n_embd <= 8192);
    const int n_blks = n_embd >> 5;

    float sq_sum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float v = pdl::ld_act(xr + c);
        if (use_smem) s_u[c] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float v = pdl::ld_act(xr + c);
        if (use_smem) s_u[c] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
    if (lane == 0) warp_sum[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];

    const bool emit_q8 = (out_q8_1 != nullptr && (n_embd & 31) == 0);
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : pdl::ld_act(xr + c);
        const float v = u * inv * __ldg(w + c);
        if (out_norm != nullptr) out_norm[row_off + c] = v;
        if (emit_q8) {
            const size_t q_blk = static_cast<size_t>(row) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk);
            q81_quant_warp_write(v, lane, out_q8_1 + q_blk);
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
            const float u = use_smem ? s_u[c] : pdl::ld_act(xr + c);
            out_norm[row_off + c] = u * inv * __ldg(w + c);
        }
    }
}

// Fused Post-Branch RMSNorm(post_eps) + Residual Add + Pre-Next RMSNorm(pre_eps) + direct Q8_1 quantizer.
// Eliminates separate k_quantize_q8_1 launches across all 52 layers (104 launches/token).
// Grid: (T), Block: 512 (16 warps, 1 warp = 32 elements = 1 Q81BlockRaw).
// Reuses a single 32 KiB SMEM buffer for branch -> updated res (1 global read of branch, 1 read+write of res).
__global__ void __launch_bounds__(512) k_residual_rmsnorm_q8_1(
    float* GLIMMER_PDL_RESTRICT res,
    const float* GLIMMER_PDL_RESTRICT branch,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float* GLIMMER_PDL_RESTRICT out_norm,
    Q81BlockRaw* GLIMMER_PDL_RESTRICT out_q8_1,
    int n_embd,
    float post_eps,
    float pre_eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_embd);
    float* rr = res + row_off;
    const float* br = branch + row_off;

    __shared__ float s_u[8192];
    __shared__ float warp_sum_b[kWarps];
    __shared__ float warp_sum_r[kWarps];

    pdl::wait();
    pdl::trigger();

    const bool use_smem = (n_embd <= 8192);
    const int n_blks = n_embd >> 5;

    // 1. Load branch once + RMSNorm sum (post_eps = 1e-8f)
    float bsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = pdl::ld_act(br + c);
        if (use_smem) s_u[c] = b;
        bsum = fmaf(b, b, bsum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float b = pdl::ld_act(br + c);
        if (use_smem) s_u[c] = b;
        bsum = fmaf(b, b, bsum);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum_b[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_b[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_b[0] = rsqrtf(tot / static_cast<float>(n_embd) + post_eps);
    }
    __syncthreads();
    const float binv = warp_sum_b[0];

    // 2. Update res in-place (res += branch * binv * post_w), overwrite s_u with u, accumulate rsum (pre_eps = 1e-5f)
    float rsum = 0.0f;
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float b = use_smem ? s_u[c] : pdl::ld_act(br + c);
        const float u = pdl::ld_act(rr + c) + b * binv * __ldg(post_w + c);
        rr[c] = u;
        if (use_smem) s_u[c] = u;
        rsum = fmaf(u, u, rsum);
    }
    for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
        const float b = use_smem ? s_u[c] : pdl::ld_act(br + c);
        const float u = pdl::ld_act(rr + c) + b * binv * __ldg(post_w + c);
        rr[c] = u;
        if (use_smem) s_u[c] = u;
        rsum = fmaf(u, u, rsum);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum_r[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? warp_sum_r[lane] : 0.0f;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        __syncwarp();
        if (lane == 0) warp_sum_r[0] = rsqrtf(tot / static_cast<float>(n_embd) + pre_eps);
    }
    __syncthreads();
    const float rinv = warp_sum_r[0];

    // 3. Emit optional out_norm + direct Q8_1 quantized blocks (1 div/warp)
    const bool emit_q8 = (out_q8_1 != nullptr && (n_embd & 31) == 0);
    for (int blk = warp; blk < n_blks; blk += kWarps) {
        const int c = (blk << 5) + lane;
        const float u = use_smem ? s_u[c] : pdl::ld_act(rr + c);
        const float v = u * rinv * __ldg(next_w + c);
        if (out_norm != nullptr) out_norm[row_off + c] = v;
        if (emit_q8) {
            const size_t q_blk = static_cast<size_t>(row) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk);
            q81_quant_warp_write(v, lane, out_q8_1 + q_blk);
        }
    }
    if (out_norm != nullptr) {
        for (int c = (n_blks << 5) + tid; c < n_embd; c += kBlock) {
            const float u = use_smem ? s_u[c] : pdl::ld_act(rr + c);
            out_norm[row_off + c] = u * rinv * __ldg(next_w + c);
        }
    }
}

inline void launch_rmsnorm_q8_1(
    const float* x, const float* w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float eps, cudaStream_t s) {
    if (T <= 0 || n_embd <= 0) return;
    const bool a16 = ((n_embd & 127) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                     (out_norm == nullptr || ((reinterpret_cast<uintptr_t>(out_norm) & 15u) == 0u));
    if (a16 && n_embd <= 8192) {
        pdl::launch(k_rmsnorm_q8_1_vec4<1024, 2>, dim3(static_cast<unsigned>(T)),
                    dim3(1024), 0, s, x, w, out_norm, out_q8_1, n_embd, eps);
        return;
    }
    pdl::launch(k_rmsnorm_q8_1, dim3(static_cast<unsigned>(T)),
                dim3(512), 0, s, x, w, out_norm, out_q8_1, n_embd, eps);
}

inline void launch_residual_rmsnorm_q8_1(
    float* res, const float* branch,
    const float* post_w, const float* next_w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float post_eps, float pre_eps, cudaStream_t s) {
    if (T <= 0 || n_embd <= 0) return;
    const bool a16 = ((n_embd & 127) == 0) &&
                     ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(branch) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(post_w) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(next_w) & 15u) == 0u) &&
                     (out_norm == nullptr || ((reinterpret_cast<uintptr_t>(out_norm) & 15u) == 0u));
    if (a16 && n_embd <= 8192) {
        pdl::launch(k_residual_rmsnorm_q8_1_vec4<1024, 2>, dim3(static_cast<unsigned>(T)),
                    dim3(1024), 0, s, res, branch, post_w, next_w, out_norm, out_q8_1, n_embd, post_eps, pre_eps);
        return;
    }
    pdl::launch(k_residual_rmsnorm_q8_1, dim3(static_cast<unsigned>(T)),
                dim3(512), 0, s, res, branch, post_w, next_w, out_norm, out_q8_1, n_embd, post_eps, pre_eps);
}

inline void launch_residual_rmsnorm_q8_1(
    float* res, const float* branch,
    const float* post_w, const float* next_w,
    float* out_norm, Q81BlockRaw* out_q8_1,
    int T, int n_embd, float eps, cudaStream_t s) {
    launch_residual_rmsnorm_q8_1(
        res, branch, post_w, next_w, out_norm, out_q8_1, T, n_embd, 1e-8f, eps, s);
}

// GPU Batched Embedding Gather (supports GPU-resident or cudaHostRegisterMapped pinned-host table).
// Supported GGUF qtypes: F32(0), F16(1), Q8_0(8), BF16(30).
// Out-of-range / negative token IDs (e.g. padding slots in C64 buckets) safely emit zero rows.
__global__ void __launch_bounds__(256) k_gather_embed_f32_bf16(
    const uint16_t* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const uint2* src4 = reinterpret_cast<const uint2*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        const uint2 u = src4[col4];
        const float4 out4 = make_float4(
            __uint_as_float((u.x & 0xFFFFu) << 16),
            __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float((u.y & 0xFFFFu) << 16),
            __uint_as_float(u.y & 0xFFFF0000u));
        reinterpret_cast<float4*>(dst_row)[col4] = out4;
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    if (!valid) {
        dst_row[col] = 0.0f;
        return;
    }
    const uint16_t raw = emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)];
    dst_row[col] = __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__global__ void __launch_bounds__(256) k_gather_embed_f32_f16(
    const __half* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const uint2* src4 = reinterpret_cast<const uint2*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        const uint2 u = src4[col4];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        reinterpret_cast<float4*>(dst_row)[col4] = make_float4(f0.x, f0.y, f1.x, f1.y);
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    if (!valid) {
        dst_row[col] = 0.0f;
        return;
    }
    dst_row[col] = __half2float(emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)]);
}

__global__ void __launch_bounds__(256) k_gather_embed_f32_f32(
    const float* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    const bool valid = (tok >= 0 && tok < vocab_size);
    const bool vec_ok = ((n_embd & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(emb_table) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0);
    if (vec_ok) {
        const int col4 = static_cast<int>(blockIdx.y) * 256 + tid;
        const int n4 = n_embd >> 2;
        if (col4 >= n4) return;
        if (!valid) {
            reinterpret_cast<float4*>(dst_row)[col4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const float4* src4 = reinterpret_cast<const float4*>(
            emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_embd));
        reinterpret_cast<float4*>(dst_row)[col4] = src4[col4];
        return;
    }

    const int col = col_base + tid;
    if (col >= n_embd) return;
    dst_row[col] = valid ? emb_table[static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + static_cast<size_t>(col)] : 0.0f;
}

// Q8_0 (34 bytes per 32 elements: 2-byte FP16 scale d + 32 int8 quants).
// 1 warp (32 lanes) = 1 Q8_0 block -> fully coalesced 32-B read + 128-B store, zero misalignment traps.
__global__ void __launch_bounds__(256) k_gather_embed_f32_q8_0(
    const uint8_t* __restrict__ emb_table,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n_blks = n_embd >> 5;
    if (blk >= n_blks) return;

    const int tok = d_tok_ids[row];
    float* dst = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd) + static_cast<size_t>(blk << 5);
    if (tok < 0 || tok >= vocab_size) {
        dst[lane] = 0.0f;
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
    const uint8_t* blk_ptr = emb_table + static_cast<size_t>(tok) * row_bytes + static_cast<size_t>(blk) * 34u;
    float d = 0.0f;
    if (lane == 0) {
        const uint16_t raw_d = static_cast<uint16_t>(blk_ptr[0]) |
                               (static_cast<uint16_t>(blk_ptr[1]) << 8);
        d = __half2float(__ushort_as_half(raw_d));
    }
    d = __shfl_sync(0xffffffffu, d, 0);
    const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);
    dst[lane] = static_cast<float>(q) * d;
}

// Fused 1-CTA-per-row gather + weight-less unit RMSNorm (matches glimmer_model.hpp:910-924).
// Caches dequantized row in 32 KiB static SMEM for n_embd <= 8192 so pinned-host-mapped
// embedding tables are NEVER read twice over PCIe. 0 stack / 0 local spills.
// EXACT_F64=true matches CPU double dequant_embeddings_to_f32 to 0-ULP (used on prefill / paged slots);
// EXACT_F64=false uses fast FP32 + rsqrtf (zero extra LDS/FP64 on T<=64 decode hot path).
template <bool EXACT_F64 = false>
__global__ void __launch_bounds__(512) k_gather_embed_unit_rmsnorm_f32(
    const void* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size,
    float rms_eps) {
    constexpr int kBlock = 512;
    constexpr int kWarps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = d_tok_ids[row];
    float* dst_row = out_f32 + static_cast<size_t>(row) * static_cast<size_t>(n_embd);

    if (tok < 0 || tok >= vocab_size) {
        for (int c = tid; c < n_embd; c += kBlock) dst_row[c] = 0.0f;
        return;
    }

    __shared__ float s_x[8192];
    __shared__ float warp_sum[kWarps];
    __shared__ double s_sq[EXACT_F64 ? kBlock : 1];
    const bool use_smem = (n_embd <= 8192);

    float sq_sum_f = 0.0f;
    double sq_sum_d = 0.0;
    if (emb_qtype == 8) { // Q8_0 (34 bytes per 32-element block, 1 warp = 1 block coalesced)
        const int n_blks = n_embd >> 5;
        const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
        const uint8_t* row_ptr = static_cast<const uint8_t*>(emb_table) +
                                 static_cast<size_t>(tok) * row_bytes;
        for (int blk = warp; blk < n_blks; blk += kWarps) {
            const uint8_t* blk_ptr = row_ptr + static_cast<size_t>(blk) * 34u;
            float d = 0.0f;
            if (lane == 0) {
                const uint16_t raw_d = static_cast<uint16_t>(blk_ptr[0]) |
                                       (static_cast<uint16_t>(blk_ptr[1]) << 8);
                d = __half2float(__ushort_as_half(raw_d));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);
            const float v = static_cast<float>(q) * d;
            const int c = (blk << 5) + lane;
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            if constexpr (EXACT_F64) { const double vd = static_cast<double>(v); sq_sum_d += vd * vd; }
            else { sq_sum_f = fmaf(v, v, sq_sum_f); }
        }
    } else if (emb_qtype == 30) { // BF16
        const uint16_t* row_ptr = static_cast<const uint16_t*>(emb_table) +
                                  static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = __uint_as_float(static_cast<uint32_t>(row_ptr[c]) << 16);
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            if constexpr (EXACT_F64) { const double vd = static_cast<double>(v); sq_sum_d += vd * vd; }
            else { sq_sum_f = fmaf(v, v, sq_sum_f); }
        }
    } else if (emb_qtype == 1) { // F16
        const __half* row_ptr = static_cast<const __half*>(emb_table) +
                                static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = __half2float(row_ptr[c]);
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            if constexpr (EXACT_F64) { const double vd = static_cast<double>(v); sq_sum_d += vd * vd; }
            else { sq_sum_f = fmaf(v, v, sq_sum_f); }
        }
    } else if (emb_qtype == 0) { // F32
        const float* row_ptr = static_cast<const float*>(emb_table) +
                               static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        for (int c = tid; c < n_embd; c += kBlock) {
            const float v = row_ptr[c];
            if (use_smem) s_x[c] = v;
            else dst_row[c] = v;
            if constexpr (EXACT_F64) { const double vd = static_cast<double>(v); sq_sum_d += vd * vd; }
            else { sq_sum_f = fmaf(v, v, sq_sum_f); }
        }
    }

    if constexpr (EXACT_F64) {
        // Exact FP64 reduction + IEEE-754 1/sqrt matching CPU dequant_embeddings_to_f32 (0-ULP parity in BF16 prefill).
        s_sq[tid] = sq_sum_d;
        __syncthreads();
        for (int stride = kBlock >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_sq[tid] += s_sq[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            const float mean_sq_eps = static_cast<float>(s_sq[0] / static_cast<double>(n_embd)) + rms_eps;
            const float sq = static_cast<float>(sqrt(static_cast<double>(mean_sq_eps)));
            warp_sum[0] = static_cast<float>(1.0 / static_cast<double>(sq));
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq_sum_f += __shfl_xor_sync(0xffffffffu, sq_sum_f, off);
        if (lane == 0) warp_sum[warp] = sq_sum_f;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            __syncwarp();
            if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + rms_eps);
        }
        __syncthreads();
    }
    const float inv = warp_sum[0];

    for (int c = tid; c < n_embd; c += kBlock) {
        const float v = use_smem ? s_x[c] : dst_row[c];
        dst_row[c] = v * inv;
    }
}

inline void launch_gather_embed_f32(
    const void* emb_table,
    int emb_qtype,
    const int32_t* d_tok_ids,
    float* out_f32,
    int T,
    int n_embd,
    int vocab_size,
    cudaStream_t stream,
    bool rms_norm = false,
    float rms_eps = 1e-5f,
    bool exact_f64 = false) {
    if (T <= 0 || n_embd <= 0 || vocab_size <= 0 ||
        emb_table == nullptr || d_tok_ids == nullptr || out_f32 == nullptr) {
        return;
    }
    if (emb_qtype != 0 && emb_qtype != 1 && emb_qtype != 8 && emb_qtype != 30) {
        return;
    }
    if (emb_qtype == 8 && (n_embd < 32 || (n_embd & 31) != 0)) {
        return;
    }
    if (rms_norm) {
        if (exact_f64) {
            k_gather_embed_unit_rmsnorm_f32<true><<<static_cast<unsigned>(T), 512, 0, stream>>>(
                emb_table, emb_qtype, d_tok_ids, out_f32, n_embd, vocab_size, rms_eps);
        } else {
            k_gather_embed_unit_rmsnorm_f32<false><<<static_cast<unsigned>(T), 512, 0, stream>>>(
                emb_table, emb_qtype, d_tok_ids, out_f32, n_embd, vocab_size, rms_eps);
        }
        return;
    }
    if (emb_qtype == 8) { // Q8_0 (32-elem blocks)
        const int n_blks = n_embd >> 5;
        const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((n_blks + 7) / 8));
        k_gather_embed_f32_q8_0<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
        return;
    }
    const bool vec_align =
        ((n_embd & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0) &&
        ((emb_qtype == 0) ? ((reinterpret_cast<uintptr_t>(emb_table) & 15u) == 0)
                          : ((reinterpret_cast<uintptr_t>(emb_table) & 7u) == 0));
    const unsigned gy = vec_align
        ? static_cast<unsigned>(((n_embd >> 2) + 255) / 256)
        : static_cast<unsigned>((n_embd + 255) / 256);
    const dim3 grid(static_cast<unsigned>(T), gy);
    if (emb_qtype == 30) { // BF16
        k_gather_embed_f32_bf16<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    } else if (emb_qtype == 1) { // F16
        k_gather_embed_f32_f16<<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    } else if (emb_qtype == 0) { // F32
        k_gather_embed_f32_f32<<<grid, 256, 0, stream>>>(
            static_cast<const float*>(emb_table), d_tok_ids, out_f32, n_embd, vocab_size);
    }
}

// Fast 1-CTA 1-token GPU embedding gather (no unit-RMSNorm, for DFlash-2 anchor_id).
// Supports F32(0), F16(1), Q8_0(8), BF16(30) with PDL overlap and vectorized loads.
__global__ void __launch_bounds__(512) k_gather_embed_one_f32(
    const void* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* GLIMMER_PDL_RESTRICT d_tok_id,
    float* GLIMMER_PDL_RESTRICT out_f32,
    int n_embd,
    int vocab_size) {
    constexpr int kBlock = 512;
    const int tid = static_cast<int>(threadIdx.x);
    pdl::wait();
    pdl::trigger();

    const int tok = pdl::ld_act(d_tok_id);
    if (tok < 0 || tok >= vocab_size) {
        if (((n_embd & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u)) {
            const int n4 = n_embd >> 2;
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) d4[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int c = tid; c < n_embd; c += kBlock) out_f32[c] = 0.0f;
        }
        return;
    }

    const bool out_a16 = ((n_embd & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
    if (emb_qtype == 30) { // BF16
        const uint16_t* src = static_cast<const uint16_t*>(emb_table) +
                              static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)) {
            const int n4 = n_embd >> 2;
            const uint2* s4 = reinterpret_cast<const uint2*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) {
                const uint2 u = __ldg(s4 + c);
                d4[c] = make_float4(__uint_as_float((u.x & 0xFFFFu) << 16),
                                    __uint_as_float(u.x & 0xFFFF0000u),
                                    __uint_as_float((u.y & 0xFFFFu) << 16),
                                    __uint_as_float(u.y & 0xFFFF0000u));
            }
        } else {
            for (int c = tid; c < n_embd; c += kBlock) {
                out_f32[c] = __uint_as_float(static_cast<uint32_t>(__ldg(src + c)) << 16);
            }
        }
    } else if (emb_qtype == 1) { // F16
        const __half* src = static_cast<const __half*>(emb_table) +
                            static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)) {
            const int n4 = n_embd >> 2;
            const uint2* s4 = reinterpret_cast<const uint2*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) {
                const uint2 u = __ldg(s4 + c);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                d4[c] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        } else {
            for (int c = tid; c < n_embd; c += kBlock) {
                out_f32[c] = __half2float(__ldg(src + c));
            }
        }
    } else if (emb_qtype == 0) { // F32
        const float* src = static_cast<const float*>(emb_table) +
                           static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
        if (out_a16 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
            const int n4 = n_embd >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src);
            float4* d4 = reinterpret_cast<float4*>(out_f32);
            for (int c = tid; c < n4; c += kBlock) d4[c] = __ldg(s4 + c);
        } else {
            for (int c = tid; c < n_embd; c += kBlock) out_f32[c] = __ldg(src + c);
        }
    } else if (emb_qtype == 8) { // Q8_0 (34B / 32 elems, 1 warp = 1 block coalesced)
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int n_blks = n_embd >> 5;
        const size_t row_bytes = static_cast<size_t>(n_blks) * 34u;
        const uint8_t* row_ptr = static_cast<const uint8_t*>(emb_table) +
                                 static_cast<size_t>(tok) * row_bytes;
        for (int blk = warp; blk < n_blks; blk += (kBlock >> 5)) {
            const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34u;
            float d = 0.0f;
            if (lane == 0) {
                const uint16_t raw_d = static_cast<uint16_t>(__ldg(bp + 0)) |
                                       (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
                d = __half2float(__ushort_as_half(raw_d));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            out_f32[(blk << 5) + lane] = static_cast<float>(static_cast<int8_t>(__ldg(bp + 2 + lane))) * d;
        }
    }
}

inline void launch_gather_embed_one_f32(
    const void* emb_table,
    int emb_qtype,
    const int32_t* d_tok_id,
    float* out_f32,
    int n_embd,
    int vocab_size,
    cudaStream_t stream) {
    if (n_embd <= 0 || vocab_size <= 0 ||
        emb_table == nullptr || d_tok_id == nullptr || out_f32 == nullptr) {
        return;
    }
    if (emb_qtype != 0 && emb_qtype != 1 && emb_qtype != 8 && emb_qtype != 30) {
        return;
    }
    if (emb_qtype == 8 && (n_embd < 32 || (n_embd & 31) != 0)) {
        return;
    }
    pdl::launch(k_gather_embed_one_f32, dim3(1), dim3(512), 0, stream,
                emb_table, emb_qtype, d_tok_id, out_f32, n_embd, vocab_size);
}

// ============================================================================
// Sprint B: Zero-SDMA Compute-Stream Tiny Copy & Mapped-Memory Fence Signaler
// Eliminates Windows WDDM Compute <-> SDMA cross-engine handoffs (~150-500 us)
// and hipStreamSynchronize kernel-mode wake-up jitter on hot decode steps.
// ============================================================================

struct SmallCopyOp {
    void* dst = nullptr;
    const void* src = nullptr;
    uint32_t bytes = 0;
};

// Precondition: within each SmallCopyOp, [dst, dst+bytes) and [src, src+bytes) must either be
// identical (no-op) or non-overlapping (memcpy semantics). Set chain_ops=true if a later op
// depends on VRAM written by an earlier op; leave chain_ops=false for independent ops to overlap.
__global__ void __launch_bounds__(256) k_small_copy_4(
    SmallCopyOp op0,
    SmallCopyOp op1,
    SmallCopyOp op2,
    SmallCopyOp op3,
    int n_ops,
    uint32_t* __restrict__ d_fence,
    uint32_t fence_val,
    bool flush_sys,
    bool chain_ops = false) {
    const int tid = static_cast<int>(threadIdx.x);
    auto run_one = [tid](const SmallCopyOp& op) __attribute__((always_inline)) {
        const uint32_t n = op.bytes;
        uint8_t* dst = static_cast<uint8_t*>(op.dst);
        const uint8_t* src = static_cast<const uint8_t*>(op.src);
        if (n > 0u && dst != nullptr && src != nullptr && dst != src) {
            const bool aligned4 = ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u);
            if (aligned4) {
                const size_t n4 = static_cast<size_t>(n >> 2);
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
                for (size_t i = static_cast<size_t>(tid); i < n4; i += 256u) {
                    d4[i] = s4[i];
                }
                const uint32_t tail = n & 3u;
                if (static_cast<uint32_t>(tid) < tail) {
                    const size_t off = (n4 << 2) + static_cast<size_t>(tid);
                    dst[off] = src[off];
                }
            } else {
                const size_t nb = static_cast<size_t>(n);
                for (size_t i = static_cast<size_t>(tid); i < nb; i += 256u) {
                    dst[i] = src[i];
                }
            }
        }
    };
    if (n_ops >= 1) run_one(op0);
    if (n_ops >= 2) {
        if (chain_ops) { __threadfence_block(); __syncthreads(); }
        run_one(op1);
    }
    if (n_ops >= 3) {
        if (chain_ops) { __threadfence_block(); __syncthreads(); }
        run_one(op2);
    }
    if (n_ops >= 4) {
        if (chain_ops) { __threadfence_block(); __syncthreads(); }
        run_one(op3);
    }
    if (d_fence != nullptr || flush_sys) {
        // Every wave flushes its global/PCIe writes to system scope before signaling completion.
        __threadfence_system();
        __syncthreads();
        if (d_fence != nullptr && tid == 0) {
            __hip_atomic_store(d_fence, fence_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ void __launch_bounds__(1) k_signal_fence(
    uint32_t* __restrict__ d_fence,
    uint32_t fence_val) {
    if (d_fence != nullptr) {
        __threadfence_system();
        __hip_atomic_store(d_fence, fence_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

inline void launch_small_copy_4(
    SmallCopyOp op0,
    SmallCopyOp op1,
    SmallCopyOp op2,
    SmallCopyOp op3,
    int n_ops,
    uint32_t* d_fence,
    uint32_t fence_val,
    bool flush_sys,
    cudaStream_t stream,
    bool chain_ops = false) {
    if (n_ops <= 0 && d_fence == nullptr) return;
    k_small_copy_4<<<1, 256, 0, stream>>>(
        op0, op1, op2, op3, n_ops, d_fence, fence_val, flush_sys, chain_ops);
}

__global__ void __launch_bounds__(256) k_small_copy_5(
    SmallCopyOp op0,
    SmallCopyOp op1,
    SmallCopyOp op2,
    SmallCopyOp op3,
    SmallCopyOp op4,
    int n_ops,
    uint32_t* __restrict__ d_fence,
    uint32_t fence_val,
    bool flush_sys,
    bool chain_ops = false) {
    const int tid = static_cast<int>(threadIdx.x);
    auto run_one = [tid](const SmallCopyOp& op) __attribute__((always_inline)) {
        const uint32_t n = op.bytes;
        uint8_t* dst = static_cast<uint8_t*>(op.dst);
        const uint8_t* src = static_cast<const uint8_t*>(op.src);
        if (n > 0u && dst != nullptr && src != nullptr && dst != src) {
            const bool aligned4 = ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u);
            if (aligned4) {
                const size_t n4 = static_cast<size_t>(n >> 2);
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
                for (size_t i = static_cast<size_t>(tid); i < n4; i += 256u) d4[i] = s4[i];
                const uint32_t tail = n & 3u;
                if (static_cast<uint32_t>(tid) < tail) {
                    const size_t off = (n4 << 2) + static_cast<size_t>(tid);
                    dst[off] = src[off];
                }
            } else {
                const size_t nb = static_cast<size_t>(n);
                for (size_t i = static_cast<size_t>(tid); i < nb; i += 256u) dst[i] = src[i];
            }
        }
    };
    if (n_ops >= 1) run_one(op0);
    if (n_ops >= 2) { if (chain_ops) { __threadfence_block(); __syncthreads(); } run_one(op1); }
    if (n_ops >= 3) { if (chain_ops) { __threadfence_block(); __syncthreads(); } run_one(op2); }
    if (n_ops >= 4) { if (chain_ops) { __threadfence_block(); __syncthreads(); } run_one(op3); }
    if (n_ops >= 5) { if (chain_ops) { __threadfence_block(); __syncthreads(); } run_one(op4); }
    if (d_fence != nullptr || flush_sys) {
        __threadfence_system();
        __syncthreads();
        if (d_fence != nullptr && tid == 0) {
            __hip_atomic_store(d_fence, fence_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

inline void launch_small_copy_5(
    SmallCopyOp op0, SmallCopyOp op1, SmallCopyOp op2, SmallCopyOp op3, SmallCopyOp op4,
    int n_ops, uint32_t* d_fence, uint32_t fence_val, bool flush_sys,
    cudaStream_t stream, bool chain_ops = false) {
    if (n_ops <= 0 && d_fence == nullptr) return;
    k_small_copy_5<<<1, 256, 0, stream>>>(
        op0, op1, op2, op3, op4, n_ops, d_fence, fence_val, flush_sys, chain_ops);
}

// ============================================================================
// Sprint C: Lossless 16-Node Best-First DFlash-2 Tree Speculation
// Supports BOTH exact greedy (T=0) AND exact lossless Leviathan stochastic
// multi-branch tree verification (T>0, 0-KLD to target distribution p).
// ============================================================================

static constexpr int kTreeMaxNodes = 16;
static constexpr int kTreeMaxSibs  = 7;

struct DflashTreeMeta {
    int32_t  tokens[kTreeMaxNodes];
    int32_t  parent[kTreeMaxNodes];
    int32_t  depth[kTreeMaxNodes];
    uint16_t mask[kTreeMaxNodes];
    int8_t   child_primary[kTreeMaxNodes];
    int8_t   child_sib_cnt[kTreeMaxNodes];
    int8_t   child_sib_node[kTreeMaxNodes][kTreeMaxSibs];
    int32_t  n_nodes;
};

struct DflashTreeVerifyOut {
    int32_t path_nodes[kTreeMaxNodes];
    int32_t emit_tokens[kTreeMaxNodes];
    int32_t accepted;
    int32_t needs_compact;
};

struct TreeKvLayerDesc {
    void*   k;
    void*   v;
    int32_t row_bytes;
    int32_t ring_cap;
    uint8_t is_paged_global;
};

// Best-first 16-node DFlash-2 tree builder (1 CTA, 512 threads = 16 warps, 0 spills, HIP-Graph safe).
// Strictly unbiased under stochastic verification: a node's primary-child priority depends ONLY on its
// pre-sample distribution q_v (never on the drawn token x_1), x_1 is sampled only when committed, and
// extra deterministic siblings are added after x_1 with distinct token IDs.
__global__ void __launch_bounds__(512) k_dflash_selector_tree16(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const DraftCand* GLIMMER_PDL_RESTRICT cand,  // [15, 16]
    const float* __restrict__ gate,              // [15, rank]
    int32_t* GLIMMER_PDL_RESTRICT out_ids,       // [16] == tree->tokens[0..15]
    DflashTreeMeta* __restrict__ out_tree,
    float* __restrict__ out_tree_cand_q,         // [16, 16] per-node q_v over cand[depth[v]*16 + 0..15]
    const int32_t* GLIMMER_PDL_RESTRICT d_anchor,
    int rank, int vocab,
    const uint8_t* GLIMMER_PDL_RESTRICT cand_cnt = nullptr,
    const DraftSampleState* __restrict__ d_sample = nullptr,
    int max_sibs = 4,
    float greedy_temp_inv = 1.0f,
    float alpha_base = 0.55f,
    const int32_t* __restrict__ d_graft = nullptr,
    float beta0 = 1.0f,
    float beta_deep = 1.0f,
    float* __restrict__ out_tree_cand_scores = nullptr,
    int adapt_mode = 0,
    float prop_sharp = 1.0f) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t  s_tok[kTreeMaxNodes];
    __shared__ int32_t  s_par[kTreeMaxNodes];
    __shared__ int32_t  s_dep[kTreeMaxNodes];
    __shared__ uint16_t s_mask[kTreeMaxNodes];
    __shared__ float    s_reach[kTreeMaxNodes];
    __shared__ float    s_h1[kTreeMaxNodes];
    __shared__ float    s_h1_base[kTreeMaxNodes];
    __shared__ float    s_q_prim[kTreeMaxNodes];
    __shared__ uint16_t s_used[kTreeMaxNodes];
    __shared__ int8_t   s_expanded[kTreeMaxNodes];
    __shared__ int8_t   s_prim_done[kTreeMaxNodes];
    __shared__ int8_t   s_prim_child[kTreeMaxNodes];
    __shared__ int8_t   s_argmax_c[kTreeMaxNodes];
    __shared__ int8_t   s_sib_cnt[kTreeMaxNodes];
    __shared__ int8_t   s_sib_node[kTreeMaxNodes][kTreeMaxSibs];
    __shared__ float    s_sc[kTreeMaxNodes][16];
    __shared__ float    s_q[kTreeMaxNodes][16];
    __shared__ float    s_q_cal[kTreeMaxNodes][16];
    __shared__ int32_t  s_id[kTreeMaxNodes][16];
    __shared__ uint8_t  s_real[kTreeMaxNodes][16];
    __shared__ int32_t  s_n_nodes;
    __shared__ int32_t  s_expand_target;
    __shared__ int32_t  s_graft_tok[4];
    __shared__ int32_t  s_graft_cnt;
    __shared__ uint8_t  s_graft_used;

    pdl::wait();
    pdl::trigger();

    const DraftSampleState st = d_sample ? *d_sample : DraftSampleState{0ULL, 0u, 0.0f, 1.0f, 0.0f};
    const bool stoch = (st.inv_temp > 0.0f);
    const int sib_cap = (max_sibs < 0) ? 0 : ((max_sibs > kTreeMaxSibs) ? kTreeMaxSibs : max_sibs);
    const float g_inv_t = (greedy_temp_inv > 1e-4f) ? greedy_temp_inv : 1.0f;
    const float a_base  = fminf(0.95f, fmaxf(0.05f, alpha_base));
    const float p_sharp = (isfinite(prop_sharp) && prop_sharp >= 0.15f && prop_sharp <= 2.0f) ? prop_sharp : 1.0f;
    const bool use_adapt = (adapt_mode != 0);
    const bool vec4_ok = ((rank & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(pred_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(succ_cb) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u);
    const int rank4 = rank >> 2;

    if (tid < kTreeMaxNodes) {
        s_tok[tid] = 0;
        s_par[tid] = -1;
        s_dep[tid] = 0;
        s_mask[tid] = 0u;
        s_reach[tid] = 0.0f;
        s_h1[tid] = 0.0f;
        s_h1_base[tid] = 0.0f;
        s_q_prim[tid] = 0.0f;
        s_used[tid] = 0u;
        s_expanded[tid] = 0;
        s_prim_done[tid] = 0;
        s_prim_child[tid] = -1;
        s_argmax_c[tid] = -1;
        s_sib_cnt[tid] = 0;
        for (int s = 0; s < kTreeMaxSibs; ++s) s_sib_node[tid][s] = -1;
    }
    if (tid < kTreeMaxNodes * 16) {
        const int v = tid >> 4;
        const int c = tid & 15;
        s_sc[v][c] = -INFINITY;
        s_q[v][c] = 0.0f;
        s_q_cal[v][c] = 0.0f;
        s_id[v][c] = 0;
        s_real[v][c] = 0u;
        if (out_tree_cand_q != nullptr) out_tree_cand_q[tid] = 0.0f;
        if (out_tree_cand_scores != nullptr) out_tree_cand_scores[tid] = -INFINITY;
    }
    if (tid == 0) {
        int32_t anc = pdl::ld_act(d_anchor);
        if (anc < 0 || anc >= vocab) anc = 0;
        s_tok[0] = anc;
        s_par[0] = -1;
        s_dep[0] = 0;
        s_mask[0] = 1u;
        s_reach[0] = 1.0f;
        s_n_nodes = 1;
        s_expand_target = 0;
        s_graft_cnt = 0;
        s_graft_used = 0u;
        if (d_graft != nullptr) {
            const int raw_cnt = min(max(d_graft[0], 0), 4);
            int valid_cnt = 0;
            for (int gi = 0; gi < raw_cnt; ++gi) {
                const int32_t gt = d_graft[1 + gi];
                if (gt >= 0 && gt < vocab) s_graft_tok[valid_cnt++] = gt;
            }
            s_graft_cnt = valid_cnt;
        }
    }
    __syncthreads();

    auto expand_node = [&](int v) {
        const int d = s_dep[v];
        if (d < 0 || d >= 15) return;
        const int32_t pred_id = s_tok[v];
        const int row_cnt = cand_cnt ? static_cast<int>(pdl::ld_act(cand_cnt + d)) : 16;
        const DraftCand* cp = cand + d * 16 + warp;
        const DraftCand succ{pdl::ld_act(&cp->score), pdl::ld_act(&cp->id)};
        const bool real_cand = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float acc = 0.0f;
        if (real_cand) {
            const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(pred_id) * rank;
            const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(succ.id) * rank;
            const float* g_row = gate + static_cast<size_t>(d) * rank;
            if (vec4_ok) {
                const uint2* p4 = reinterpret_cast<const uint2*>(p_row);
                const uint2* s4 = reinterpret_cast<const uint2*>(s_row);
                const float4* g4 = reinterpret_cast<const float4*>(g_row);
                for (int k4 = lane; k4 < rank4; k4 += 32) {
                    const uint2 pv = __ldg(p4 + k4);
                    const uint2 sv = __ldg(s4 + k4);
                    const float4 gv = __ldg(g4 + k4);
                    const float px0 = __uint_as_float((pv.x & 0xFFFFu) << 16);
                    const float px1 = __uint_as_float(pv.x & 0xFFFF0000u);
                    const float px2 = __uint_as_float((pv.y & 0xFFFFu) << 16);
                    const float px3 = __uint_as_float(pv.y & 0xFFFF0000u);
                    const float sx0 = __uint_as_float((sv.x & 0xFFFFu) << 16);
                    const float sx1 = __uint_as_float(sv.x & 0xFFFF0000u);
                    const float sx2 = __uint_as_float((sv.y & 0xFFFFu) << 16);
                    const float sx3 = __uint_as_float(sv.y & 0xFFFF0000u);
                    acc = fmaf(px0 * gv.x, sx0, acc);
                    acc = fmaf(px1 * gv.y, sx1, acc);
                    acc = fmaf(px2 * gv.z, sx2, acc);
                    acc = fmaf(px3 * gv.w, sx3, acc);
                }
            } else {
                for (int k = lane; k < rank; k += 32) {
                    const float a = glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(p_row + k)))) * __ldg(g_row + k);
                    acc = fmaf(a, glimmer_bf16_to_f32(__ushort_as_bfloat16(__ldg(reinterpret_cast<const uint16_t*>(s_row + k)))), acc);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            const float beta = (d == 0) ? beta0 : beta_deep;
            const float sc_tot = real_cand ? (succ.score + beta * acc) : -INFINITY;
            const bool ok = real_cand && !isnan(sc_tot);
            s_sc[v][warp] = ok ? sc_tot : -INFINITY;
            s_id[v][warp] = ok ? succ.id : 0;
            s_real[v][warp] = ok ? 1u : 0u;
        }
        __syncthreads();

        // Warp 0 computes exact proposal distribution q_v[0..15] (stochastic min_p/top_p or greedy softmax reach)
        // plus optional post-bilinear scores for online_cal and calibrated q_cal for residual-aware adaptive branching.
        if (warp == 0) {
            const bool l_real = (lane < 16) && (s_real[v][lane] != 0u);
            const float l_score = (lane < 16) ? s_sc[v][lane] : -INFINITY;
            const int l_id = (lane < 16) ? s_id[v][lane] : 0;
            if (out_tree_cand_scores != nullptr && lane < 16) {
                out_tree_cand_scores[v * 16 + lane] = l_real ? l_score : -INFINITY;
            }
            int bval = (l_real && !isnan(l_score)) ? 1 : 0;
            float bv = bval ? l_score : -INFINITY;
            int bi = bval ? lane : 0;
            int bid = bval ? l_id : 0;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int oval = __shfl_xor_sync(0xffffffffu, bval, off);
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int oid = __shfl_xor_sync(0xffffffffu, bid, off);
                if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
                    bval = oval; bv = ov; bi = oi; bid = oid;
                }
            }
            const int win_valid = __shfl_sync(0xffffffffu, bval, 0);
            int argmax_lane = __shfl_sync(0xffffffffu, bi, 0);
            const float max_s = __shfl_sync(0xffffffffu, bv, 0);
            const uint32_t real_mask = __ballot_sync(0xffffffffu, l_real);
            bool has_q = (win_valid != 0);
            if (!win_valid) {
                if (real_mask != 0u) {
                    argmax_lane = __ffs(static_cast<int>(real_mask)) - 1;
                    has_q = true;
                } else {
                    argmax_lane = -1;
                    has_q = false;
                }
            }

            auto eval_q_dist = [&](float eff_inv_t) -> float {
                if (!has_q) return 0.0f;
                if (!win_valid || !isfinite(max_s)) {
                    return (lane == argmax_lane) ? 1.0f : 0.0f;
                }
                const float min_cut = (stoch && st.min_p > 0.0f)
                    ? (max_s + logf(st.min_p) / eff_inv_t)
                    : -INFINITY;
                float w = (l_real && !isnan(l_score) && (l_score >= min_cut || lane == argmax_lane))
                    ? safe_logit_weight_f(l_score, max_s, eff_inv_t)
                    : 0.0f;
                if (stoch && st.top_p > 0.0f && st.top_p < 1.0f) {
                    float sw = (lane < 16) ? w : -1.0f;
                    int oi = lane & 15;
#pragma unroll
                    for (int k = 2; k <= 16; k <<= 1) {
#pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const int other = lane ^ j;
                            const float osw = __shfl_xor_sync(0xffffffffu, sw, j);
                            const int o_oi = __shfl_xor_sync(0xffffffffu, oi, j);
                            const bool want_desc = ((lane & k) == 0);
                            const bool a_better = (sw > osw) || (sw == osw && oi < o_oi);
                            const bool take_other = ((lane < other) == want_desc) ? (!a_better) : a_better;
                            if (lane < 16 && take_other) { sw = osw; oi = o_oi; }
                        }
                    }
                    float sw_pos = (lane < 16 && sw > 0.0f) ? sw : 0.0f;
                    float tot_w = sw_pos;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) tot_w += __shfl_xor_sync(0xffffffffu, tot_w, off);
                    tot_w = __shfl_sync(0xffffffffu, tot_w, 0);
                    float cum = sw_pos;
#pragma unroll
                    for (int off = 1; off < 16; off <<= 1) {
                        const float prev = __shfl_up_sync(0xffffffffu, cum, off);
                        if ((lane & 15) >= off) cum += prev;
                    }
                    const float prev_cum = cum - sw_pos;
                    const bool kept = (lane < 16) && ((lane == 0) || (sw_pos > 0.0f && prev_cum < st.top_p * tot_w));
                    uint32_t keep_mask = kept ? (1u << oi) : 0u;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) keep_mask |= __shfl_xor_sync(0xffffffffu, keep_mask, off);
                    keep_mask = __shfl_sync(0xffffffffu, keep_mask, 0);
                    if (lane < 16 && ((keep_mask >> lane) & 1u) == 0u) w = 0.0f;
                }
                float z = (lane < 16) ? w : 0.0f;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) z += __shfl_xor_sync(0xffffffffu, z, off);
                z = __shfl_sync(0xffffffffu, z, 0);
                return (lane < 16) ? ((z > 0.0f) ? (w / z) : ((lane == argmax_lane) ? 1.0f : 0.0f)) : 0.0f;
            };

            const float base_inv_t = stoch ? st.inv_temp : g_inv_t;
            const float q_cal = eval_q_dist(base_inv_t);
            const bool do_sharp = stoch && (fabsf(p_sharp - 1.0f) > 1e-4f);
            const float q = do_sharp ? eval_q_dist(base_inv_t / p_sharp) : q_cal;

            if (lane < 16) {
                s_q[v][lane] = q;
                s_q_cal[v][lane] = q_cal;
                if (out_tree_cand_q != nullptr) {
                    out_tree_cand_q[v * 16 + lane] = stoch ? q : ((has_q && lane == argmax_lane) ? 1.0f : 0.0f);
                }
            }
            float q_max = (lane < 16) ? q_cal : 0.0f;
            float ovl   = (lane < 16) ? fminf(q_cal, q) : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                q_max = fmaxf(q_max, __shfl_xor_sync(0xffffffffu, q_max, off));
                ovl  += __shfl_xor_sync(0xffffffffu, ovl, off);
            }
            if (lane == 0) {
                const float h1_b = has_q ? (stoch ? (a_base + (0.98f - a_base) * q_max) : q_max) : 0.0f;
                s_h1_base[v] = h1_b;
                s_h1[v] = (use_adapt && stoch) ? (h1_b * fminf(1.0f, ovl)) : h1_b;
                s_argmax_c[v] = has_q ? static_cast<int8_t>(argmax_lane) : static_cast<int8_t>(-1);
                s_expanded[v] = 1;
            }
        }
        __syncthreads();
    };

    // Expand root node 0 first, then grow tree best-first up to 16 nodes (at most 15 total expansions).
    expand_node(0);

    for (int step = 1; step < kTreeMaxNodes; ++step) {
        if (tid == 0) {
            const int cur_n = s_n_nodes;
            int best_v = -1;
            int best_is_prim = 0;
            int best_is_graft = 0;
            int best_c = -1;
            float best_prio = -1.0f;

            // Option C (GLIMMER_DFLASH_GRAFT=1): root-only depth-1 deterministic SAM sibling leaves.
            // Runs only after root primary is placed; verified by the exact lossless residual step.
            if (s_prim_done[0] && s_sib_cnt[0] < sib_cap && s_graft_cnt > 0) {
                for (int gi = 0; gi < s_graft_cnt; ++gi) {
                    if (((s_graft_used >> gi) & 1u) != 0u) continue;
                    const int32_t gt = s_graft_tok[gi];
                    bool dup = false;
                    const int pc = s_prim_child[0];
                    if (pc >= 0 && s_tok[pc] == gt) dup = true;
                    for (int si = 0; !dup && si < s_sib_cnt[0]; ++si) {
                        const int sn = s_sib_node[0][si];
                        if (sn >= 0 && s_tok[sn] == gt) dup = true;
                    }
                    if (dup) {
                        s_graft_used |= static_cast<uint8_t>(1u << gi);
                        continue;
                    }
                    best_v = 0;
                    best_is_prim = 0;
                    best_is_graft = 1;
                    best_c = gi;
                    best_prio = s_reach[0];
                    break;
                }
            }

            for (int v = 0; v < cur_n; ++v) {
                if (!s_expanded[v] || s_dep[v] >= 15) continue;
                if (!s_prim_done[v]) {
                    // Option A: primary child of v (strictly pre-sample priority using q_v only!).
                    if (s_h1[v] > 0.0f) {
                        const float prio = s_reach[v] * s_h1[v];
                        if (prio > best_prio) {
                            best_prio = prio;
                            best_v = v;
                            best_is_prim = 1;
                            best_is_graft = 0;
                            best_c = -1;
                        }
                    }
                } else if (s_sib_cnt[v] < sib_cap) {
                    // Option B: next best unused deterministic sibling of v with distinct token ID.
                    // In adapt_mode (GLIMMER_DFLASH_TREE_ADAPT=1), candidates with q_v==0 remain eligible because
                    // Leviathan residual verification tests siblings against p_cur=norm(max(0,p-q_v)), where
                    // q_v(c)==0 preserves 100% of p(c) mass!
                    int cand_c = -1;
                    float cand_rank = -1.0f;
                    float cand_sc = -INFINITY;
                    int32_t cand_id = 0x7fffffff;
                    for (int c = 0; c < 16; ++c) {
                        if (!s_real[v][c] || ((s_used[v] >> c) & 1u) != 0u) continue;
                        const float qc = s_q[v][c];
                        if (!use_adapt && stoch && qc <= 0.0f) continue;
                        const int32_t tid_c = s_id[v][c];
                        // Ensure distinct token ID from primary child & existing siblings.
                        bool dup = false;
                        const int pc = s_prim_child[v];
                        if (pc >= 0 && s_tok[pc] == tid_c) dup = true;
                        for (int si = 0; !dup && si < s_sib_cnt[v]; ++si) {
                            const int sn = s_sib_node[v][si];
                            if (sn >= 0 && s_tok[sn] == tid_c) dup = true;
                        }
                        if (dup) continue;
                        const float sc_c = s_sc[v][c];
                        if (isnan(sc_c)) continue;
                        float rk = qc;
                        if (use_adapt && stoch) {
                            const float q_cal_c = s_q_cal[v][c];
                            const float res_sharp = fmaxf(0.0f, q_cal_c - qc);
                            const float res_cal   = (1.0f - s_h1_base[v]) *
                                                    fminf(1.0f, q_cal_c / fmaxf(1e-4f, 1.0f - s_q_prim[v]));
                            rk = fminf(1.0f - s_h1[v], res_sharp + res_cal);
                        }
                        if (cand_c < 0 || rk > cand_rank ||
                            (rk == cand_rank && (sc_c > cand_sc || (sc_c == cand_sc && tid_c < cand_id)))) {
                            cand_c = c;
                            cand_rank = rk;
                            cand_sc = sc_c;
                            cand_id = tid_c;
                        }
                    }
                    if (cand_c >= 0) {
                        const float prio = use_adapt
                            ? (s_reach[v] * cand_rank)
                            : (stoch
                                   ? (s_reach[v] * (1.0f - s_h1[v]) * fminf(1.0f, cand_rank / fmaxf(1e-4f, 1.0f - s_q_prim[v])))
                                   : (s_reach[v] * cand_rank));
                        if (prio > best_prio) {
                            best_prio = prio;
                            best_v = v;
                            best_is_prim = 0;
                            best_is_graft = 0;
                            best_c = cand_c;
                        }
                    }
                }
            }

            s_expand_target = -1;
            if (best_v >= 0 && best_is_graft) {
                const int u = cur_n;
                s_tok[u] = s_graft_tok[best_c];
                s_par[u] = 0;
                s_dep[u] = 1;
                s_mask[u] = s_mask[0] | static_cast<uint16_t>(1u << u);
                s_reach[u] = best_prio;
                s_graft_used |= static_cast<uint8_t>(1u << best_c);
                const int si = static_cast<int>(s_sib_cnt[0]);
                s_sib_node[0][si] = static_cast<int8_t>(u);
                s_sib_cnt[0] = static_cast<int8_t>(si + 1);
                s_n_nodes = cur_n + 1;
                // Root-only graft siblings stay leaves (s_expand_target remains -1).
            } else if (best_v >= 0) {
                int chosen_c = best_c;
                if (best_is_prim) {
                    if (!stoch) {
                        chosen_c = static_cast<int>(s_argmax_c[best_v]);
                    } else {
                        const uint4 r4 = philox4x32_10(
                            make_uint4(static_cast<uint32_t>(best_v), st.step_idx, 0xDF72EEu, 0u),
                            make_uint2(static_cast<uint32_t>(st.seed), static_cast<uint32_t>(st.seed >> 32)));
                        const float u = u01_from_u32(r4.x);
                        float cdf = 0.0f;
                        int last_pos = -1;
                        for (int c = 0; c < 16; ++c) {
                            const float qc = s_q[best_v][c];
                            if (qc > 0.0f) {
                                last_pos = c;
                                cdf += qc;
                                if (chosen_c < 0 && cdf > u) chosen_c = c;
                            }
                        }
                        if (chosen_c < 0) chosen_c = last_pos;
                    }
                }
                if (chosen_c >= 0 && chosen_c < 16) {
                    const int u = cur_n;
                    int32_t tok_u = s_id[best_v][chosen_c];
                    if (tok_u < 0 || tok_u >= vocab) tok_u = 0;
                    s_tok[u] = tok_u;
                    s_par[u] = best_v;
                    s_dep[u] = s_dep[best_v] + 1;
                    s_mask[u] = s_mask[best_v] | static_cast<uint16_t>(1u << u);
                    s_reach[u] = best_prio;
                    s_used[best_v] |= static_cast<uint16_t>(1u << chosen_c);
                    if (best_is_prim) {
                        s_prim_done[best_v] = 1;
                        s_prim_child[best_v] = static_cast<int8_t>(u);
                        s_q_prim[best_v] = use_adapt ? s_q_cal[best_v][chosen_c] : s_q[best_v][chosen_c];
                    } else {
                        const int si = static_cast<int>(s_sib_cnt[best_v]);
                        s_sib_node[best_v][si] = static_cast<int8_t>(u);
                        s_sib_cnt[best_v] = static_cast<int8_t>(si + 1);
                    }
                    s_n_nodes = cur_n + 1;
                    if (s_n_nodes < kTreeMaxNodes && s_dep[u] < 15) {
                        s_expand_target = u;
                    }
                }
            }
        }
        __syncthreads();
        const int next_exp = s_expand_target;
        if (next_exp >= 0) {
            expand_node(next_exp);
        } else {
            if (s_n_nodes == step) {
                break; // no legal frontier actions remain
            }
            // Graft-only or depth-capped leaf skipped expand_node (and its barriers):
            // wait for all waves to finish reading s_expand_target/s_n_nodes before thread 0 updates them.
            __syncthreads();
        }
    }

    if (tid < kTreeMaxNodes) {
        const int n_real = s_n_nodes;
        const bool is_real_node = (tid < n_real);
        const int32_t tok_i = is_real_node ? s_tok[tid] : s_tok[0];
        if (out_ids != nullptr) out_ids[tid] = tok_i;
        if (out_tree != nullptr) {
            out_tree->tokens[tid] = tok_i;
            out_tree->parent[tid] = is_real_node ? s_par[tid] : 0;
            out_tree->depth[tid] = is_real_node ? s_dep[tid] : 1;
            out_tree->mask[tid] = is_real_node ? s_mask[tid] : static_cast<uint16_t>(1u | (1u << tid));
            out_tree->child_primary[tid] = is_real_node ? s_prim_child[tid] : -1;
            out_tree->child_sib_cnt[tid] = is_real_node ? s_sib_cnt[tid] : 0;
            for (int s = 0; s < kTreeMaxSibs; ++s) {
                out_tree->child_sib_node[tid][s] = is_real_node ? s_sib_node[tid][s] : -1;
            }
            if (tid == 0) out_tree->n_nodes = n_real;
        }
    }
}

// Greedy (T=0) tree walk over target argmax_ids[0..15] -> DflashTreeVerifyOut (1 CTA, 32 threads, 0 spills).
__global__ void __launch_bounds__(32) k_verify_tree_greedy(
    const DflashTreeMeta* __restrict__ tree,
    const int32_t* __restrict__ argmax_ids,
    DflashTreeVerifyOut* __restrict__ out) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int acc = 0;
    int needs_compact = 0;
    out->path_nodes[0] = 0;
    for (int step = 0; step < kTreeMaxNodes; ++step) {
        const int32_t target_tok = argmax_ids[cur];
        int next_node = -1;
        const int pc = static_cast<int>(tree->child_primary[cur]);
        if (pc >= 0 && pc < kTreeMaxNodes && tree->tokens[pc] == target_tok) {
            next_node = pc;
        } else {
            const int sc = static_cast<int>(tree->child_sib_cnt[cur]);
            for (int s = 0; s < sc && s < kTreeMaxSibs; ++s) {
                const int sn = static_cast<int>(tree->child_sib_node[cur][s]);
                if (sn >= 0 && sn < kTreeMaxNodes && tree->tokens[sn] == target_tok) {
                    next_node = sn;
                    break;
                }
            }
        }
        if (next_node > cur && next_node < kTreeMaxNodes && acc + 1 < kTreeMaxNodes) {
            out->emit_tokens[acc] = target_tok;
            ++acc;
            out->path_nodes[acc] = next_node;
            if (next_node != acc) needs_compact = 1;
            cur = next_node;
        } else {
            out->emit_tokens[acc] = target_tok;
            break;
        }
    }
    out->accepted = acc;
    out->needs_compact = needs_compact;
}

// Stage 2 exact lossless stochastic Leviathan tree verification (Grid 16, Block 256, 0 spills).
// At each tree node v:
//   1) Primary child x1 ~ q_v accepted iff u_prim * q_v(x1) < p(x1); else p <- norm(max(0, p - q_v)).
//   2) Each extra deterministic sibling s_k verified sequentially: accept iff u_sib[k] < p(s_k);
//      else set p(s_k) = 0 and renormalize remaining mass.
//   3) If all children reject (or v is a leaf), sample y ~ p in ascending token-ID order.
// Mathematical proof: exact marginal distribution p at every node regardless of q_v or siblings.
__global__ void __launch_bounds__(256) k_verify_tree_leviathan_s2(
    const DraftCand* __restrict__ part,            // [16 * splits * 64]
    const DflashTreeMeta* __restrict__ tree,
    const DraftCand* __restrict__ cand_ids,        // [15, 16]
    const float* __restrict__ tree_cand_q,         // [16, 16]
    int32_t* __restrict__ out_node_next,           // [16] accepted child node or -1
    int32_t* __restrict__ out_node_tok,            // [16] accepted or resampled token
    int vocab, float inv_temp, int top_k, float top_p, float min_p,
    uint64_t seed, uint32_t step_idx, int splits,
    const float* __restrict__ tree_cand_scores = nullptr, // [16, 16] optional post-bilinear scores for online_cal
    float* __restrict__ out_cal_acc = nullptr) {          // [16 * kOnlineCalN] optional Rao-Blackwellized E[accept]
    __shared__ LeviathanSmem sm;
    __shared__ double  s_pcur[64];
    __shared__ int32_t s_qid[16];
    __shared__ double  s_qval[16];
    __shared__ int     s_cal_nkeep;
    __shared__ float   s_cal_invz;
    __shared__ float   s_cal_tp[16];
    __shared__ float   s_cal_sc[16];

    const int v = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int pc = static_cast<int>(tree->child_primary[v]);
    const int dep = tree->depth[v];
    const bool has_prim = (pc >= 0 && pc < kTreeMaxNodes && dep >= 0 && dep < 15 &&
                           cand_ids != nullptr && tree_cand_q != nullptr);
    if (tid < 16) {
        if (has_prim) {
            const int32_t cid = cand_ids[dep * 16 + tid].id;
            s_qid[tid] = cid;
            sm.s_q_id[tid] = cid;
            s_qval[tid] = static_cast<double>(tree_cand_q[v * 16 + tid]);
        } else {
            s_qid[tid] = -1;
            sm.s_q_id[tid] = -1;
            s_qval[tid] = 0.0;
        }
    }
    merge_split_top64(part, v, top_k, splits, sm.s_wtop);

    if (tid == 0) {
        s_cal_nkeep = 0;
        s_cal_invz = 0.0f;
        do {
            auto& s_wtop = sm.s_wtop;
            auto& s_prob = sm.s_prob;
            const float row_max = s_wtop[0][0].score;
            if (isnan(row_max) || row_max <= -INFINITY) {
                out_node_next[v] = -1;
                out_node_tok[v] = 0;
                break;
            }

            const float min_cut = (min_p > 0.0f) ? (row_max + logf(min_p) / inv_temp) : -INFINITY;
            int n_keep = 0;
            ExactWeightSum z = exact_weight_zero();
#pragma unroll 1
            for (int j = 0; j < top_k; ++j) {
                const DraftCand c = s_wtop[0][j];
                if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
                if (j > 0 && c.score < min_cut) break;
                const float pw = safe_logit_weight_f(c.score, row_max, inv_temp);
                s_prob[j] = pw;
                exact_weight_add_f(z, pw);
                ++n_keep;
            }
            if (top_p < 1.0f && exact_weight_nonzero(z) && n_keep > 1) {
                ExactWeightSum cum = exact_weight_zero();
                int keep_p = 0;
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) {
                    exact_weight_add_f(cum, s_prob[j]);
                    keep_p = j + 1;
                    if (exact_weight_ge_top_p(cum, z, top_p)) break;
                }
                n_keep = keep_p;
                z = exact_weight_zero();
#pragma unroll 1
                for (int j = 0; j < n_keep; ++j) exact_weight_add_f(z, s_prob[j]);
            }
            const double z_d = exact_weight_to_double(z);
            const double inv_z = (z_d > 0.0) ? (1.0 / z_d) : 0.0;
            if (n_keep <= 0 || inv_z <= 0.0) {
                out_node_next[v] = -1;
                out_node_tok[v] = 0;
                break;
            }
            s_cal_nkeep = n_keep;
            s_cal_invz = static_cast<float>(inv_z);
            for (int j = 0; j < n_keep; ++j) {
                s_pcur[j] = static_cast<double>(s_prob[j]) * inv_z;
            }

            auto lookup_q = [&](int32_t tok) -> double {
                if (!has_prim) return 0.0;
                double qsum = 0.0;
                for (int c = 0; c < 16; ++c) {
                    if (s_qid[c] == tok) qsum += s_qval[c];
                }
                return qsum;
            };

            const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
            const uint4 r0 = philox4x32_10(make_uint4(static_cast<uint32_t>(v), step_idx, 0x54524530u, 0u), key);
            const double u_prim = static_cast<double>(u01_from_u32(r0.x));
            const double u_res  = static_cast<double>(u01_from_u32(r0.y));

            // Step 1: Primary stochastic child verification.
            if (has_prim) {
                const int32_t x1 = tree->tokens[pc];
                const double q_x1 = lookup_q(x1);
                double p_x1 = 0.0;
                for (int j = 0; j < n_keep; ++j) {
                    if (s_wtop[0][j].id == x1) { p_x1 = s_pcur[j]; break; }
                }
                if (q_x1 > 0.0 && p_x1 > 0.0 && u_prim * q_x1 < p_x1) {
                    out_node_next[v] = pc;
                    out_node_tok[v] = x1;
                    break;
                }
                // Rejected: form exact residual distribution p_1 = norm(max(0, p - q_v)).
                double z_res = 0.0;
                for (int j = 0; j < n_keep; ++j) {
                    const double r = fmax(0.0, s_pcur[j] - lookup_q(s_wtop[0][j].id));
                    z_res += r;
                }
                if (z_res > 1e-12) {
                    const double inv_r = 1.0 / z_res;
                    for (int j = 0; j < n_keep; ++j) {
                        s_pcur[j] = fmax(0.0, s_pcur[j] - lookup_q(s_wtop[0][j].id)) * inv_r;
                    }
                }
            }

            // Step 2: Extra deterministic siblings verified sequentially against exact updated residual p_cur.
            const int sib_cnt = static_cast<int>(tree->child_sib_cnt[v]);
            bool sib_accepted = false;
            if (sib_cnt > 0) {
                const uint4 r1 = (sib_cnt > 2)
                    ? philox4x32_10(make_uint4(static_cast<uint32_t>(v), step_idx, 0x54524531u, 1u), key)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 r2 = (sib_cnt > 6)
                    ? philox4x32_10(make_uint4(static_cast<uint32_t>(v), step_idx, 0x54524532u, 2u), key)
                    : make_uint4(0u, 0u, 0u, 0u);
                for (int s = 0; s < sib_cnt && s < kTreeMaxSibs; ++s) {
                    const int sn = static_cast<int>(tree->child_sib_node[v][s]);
                    if (sn < 0 || sn >= kTreeMaxNodes) continue;
                    const int32_t xs = tree->tokens[sn];
                    int idx_s = -1;
                    for (int j = 0; j < n_keep; ++j) {
                        if (s_wtop[0][j].id == xs) { idx_s = j; break; }
                    }
                    const double p_s = (idx_s >= 0) ? s_pcur[idx_s] : 0.0;
                    uint32_t ru = 0u;
                    if      (s == 0) ru = r0.z;
                    else if (s == 1) ru = r0.w;
                    else if (s == 2) ru = r1.x;
                    else if (s == 3) ru = r1.y;
                    else if (s == 4) ru = r1.z;
                    else if (s == 5) ru = r1.w;
                    else             ru = r2.x;
                    const double u_s = static_cast<double>(u01_from_u32(ru));
                    if (p_s > 0.0 && u_s < p_s) {
                        out_node_next[v] = sn;
                        out_node_tok[v] = xs;
                        sib_accepted = true;
                        break;
                    }
                    if (idx_s >= 0 && p_s > 0.0) {
                        double rem = 0.0;
                        for (int j = 0; j < n_keep; ++j) {
                            if (j != idx_s) rem += s_pcur[j];
                        }
                        if (rem > 1e-12) {
                            const double inv_rem = 1.0 / rem;
                            s_pcur[idx_s] = 0.0;
                            for (int j = 0; j < n_keep; ++j) s_pcur[j] *= inv_rem;
                        } else {
                            break;
                        }
                    }
                }
            }
            if (sib_accepted) break;

            // Step 3: Sort retained <=64 candidates by ascending token ID and sample from exact final p_cur.
            // Keep s_prob paired with s_wtop[0] so post-verification eval_online_cal_top64 reads exact p_j!
#pragma unroll 1
            for (int a = 1; a < n_keep; ++a) {
                const DraftCand kc = s_wtop[0][a];
                const double kp = s_pcur[a];
                const float kpr = s_prob[a];
                int b = a - 1;
                while (b >= 0 && s_wtop[0][b].id > kc.id) {
                    s_wtop[0][b + 1] = s_wtop[0][b];
                    s_pcur[b + 1] = s_pcur[b];
                    s_prob[b + 1] = s_prob[b];
                    --b;
                }
                s_wtop[0][b + 1] = kc;
                s_pcur[b + 1] = kp;
                s_prob[b + 1] = kpr;
            }
            double z_fin = 0.0;
            for (int j = 0; j < n_keep; ++j) z_fin += s_pcur[j];
            const double target = u_res * z_fin;
            double acc = 0.0;
            int32_t chosen = -1;
            for (int j = 0; j < n_keep; ++j) {
                const double w = s_pcur[j];
                if (w > 0.0) {
                    chosen = s_wtop[0][j].id;
                    acc += w;
                    if (acc > target) break;
                }
            }
            out_node_next[v] = -1;
            out_node_tok[v] = (chosen >= 0) ? chosen : 0;
        } while (false);
    }

    if (out_cal_acc != nullptr) {
        __syncthreads();
        eval_online_cal_top64(
            sm, s_cal_nkeep, s_cal_invz, s_cal_tp, s_cal_sc,
            has_prim, inv_temp, top_p, min_p,
            tree_cand_scores, has_prim ? v : -1,
            vocab, out_cal_acc + static_cast<size_t>(v) * kOnlineCalN);
    }
}

// Walks GPU per-node stochastic verification decisions from root 0 -> DflashTreeVerifyOut (1 CTA, 32 threads, 0 spills).
__global__ void __launch_bounds__(32) k_walk_tree_verify(
    const int32_t* __restrict__ node_next,
    const int32_t* __restrict__ node_tok,
    DflashTreeVerifyOut* __restrict__ out) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int acc = 0;
    int needs_compact = 0;
    out->path_nodes[0] = 0;
    for (int step = 0; step < kTreeMaxNodes; ++step) {
        const int nxt = node_next[cur];
        const int32_t tok = node_tok[cur];
        if (nxt > cur && nxt < kTreeMaxNodes && acc + 1 < kTreeMaxNodes) {
            out->emit_tokens[acc] = tok;
            ++acc;
            out->path_nodes[acc] = nxt;
            if (nxt != acc) needs_compact = 1;
            cur = nxt;
        } else {
            out->emit_tokens[acc] = tok;
            break;
        }
    }
    out->accepted = acc;
    out->needs_compact = needs_compact;
}

// Single-launch in-place KV compaction across all target layers for accepted non-trunk tree paths.
// Grid: (n_layers, 2) [blockIdx.y: 0=K, 1=V], Block: 256 (0 spills).
// Safe in-place because topological order guarantees 0 == path[0] < path[1] < ... < path[acc] < 16,
// hence path[i] >= i and (pos0 + path[j]) != (pos0 + i) mod ring_cap for all j > i.
__global__ void __launch_bounds__(256) k_compact_tree_kv(
    const TreeKvLayerDesc* __restrict__ layers,
    const DflashTreeVerifyOut* __restrict__ vout,
    const int32_t* __restrict__ d_page_tables, // [n_slots, max_pages_per_slot] when is_paged_global != 0
    int max_pages_per_slot,
    int page_size,
    int pos0,
    int slot = 0) {
    if (vout->needs_compact == 0 || slot < 0) return;
    const int L = vout->accepted + 1;
    if (L <= 1) return;
    const int l = static_cast<int>(blockIdx.x);
    const int is_v = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const TreeKvLayerDesc desc = layers[l];
    uint8_t* base = static_cast<uint8_t*>(is_v ? desc.v : desc.k);
    if (base == nullptr || desc.row_bytes <= 0) return;
    const int rb = desc.row_bytes;
    const int rcap = desc.ring_cap;
    const int rmask = sw_pow2_mask(rcap);

    auto resolve_slot = [&](int abs_p) -> int64_t {
        if (desc.is_paged_global != 0u) {
            if (abs_p < 0 || d_page_tables == nullptr || page_size <= 0) return -1;
            const int p_idx = (page_size == 64) ? (abs_p >> 6) : (abs_p / page_size);
            const int p_off = (page_size == 64) ? (abs_p & 63) : (abs_p - p_idx * page_size);
            if (p_idx < 0 || p_idx >= max_pages_per_slot) return -1;
            const int phys = d_page_tables[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) +
                                           static_cast<size_t>(p_idx)];
            if (phys < 0) return -1;
            return static_cast<int64_t>(phys) * static_cast<int64_t>(page_size) + p_off;
        }
        return static_cast<int64_t>(slot) * static_cast<int64_t>(rcap) +
               static_cast<int64_t>(sw_slot_fast(abs_p, rcap, rmask));
    };

    const bool a4 = ((rb & 3) == 0) && ((reinterpret_cast<uintptr_t>(base) & 3u) == 0u);
    const int rb4 = rb >> 2;
    for (int i = 1; i < L && i < kTreeMaxNodes; ++i) {
        const int src_node = vout->path_nodes[i];
        if (src_node != i && src_node > i && src_node < kTreeMaxNodes) {
            const int64_t src_slot = resolve_slot(pos0 + src_node);
            const int64_t dst_slot = resolve_slot(pos0 + i);
            if (src_slot >= 0 && dst_slot >= 0 && src_slot != dst_slot) {
                const uint8_t* sp = base + static_cast<size_t>(src_slot) * static_cast<size_t>(rb);
                uint8_t* dp       = base + static_cast<size_t>(dst_slot) * static_cast<size_t>(rb);
                if (a4) {
                    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(sp);
                    uint32_t* d4       = reinterpret_cast<uint32_t*>(dp);
                    for (int k = tid; k < rb4; k += 256) d4[k] = s4[k];
                } else {
                    for (int k = tid; k < rb; k += 256) dp[k] = sp[k];
                }
            }
            __syncthreads();
        }
    }
}

// In-place compaction of DFlash-2 target taps [0..15, row_floats] along winning tree path.
// Uses float4 when 16B-aligned & divisible by 4, else safe scalar float grid-stride fallback.
__global__ void __launch_bounds__(256) k_compact_tree_taps(
    float* __restrict__ taps,
    const DflashTreeVerifyOut* __restrict__ vout,
    int row_floats) {
    if (vout->needs_compact == 0 || taps == nullptr || row_floats <= 0) return;
    const int L = vout->accepted + 1;
    if (L <= 1) return;
    const int gtid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int gstride = static_cast<int>(gridDim.x) * 256;
    const bool a4 = ((row_floats & 3) == 0) && ((reinterpret_cast<uintptr_t>(taps) & 15u) == 0u);
    if (a4) {
        const int n4 = row_floats >> 2;
        float4* t4 = reinterpret_cast<float4*>(taps);
        for (int c4 = gtid; c4 < n4; c4 += gstride) {
            for (int i = 1; i < L && i < kTreeMaxNodes; ++i) {
                const int src_node = vout->path_nodes[i];
                if (src_node != i && src_node > i && src_node < kTreeMaxNodes) {
                    t4[static_cast<size_t>(i) * static_cast<size_t>(n4) + static_cast<size_t>(c4)] =
                        t4[static_cast<size_t>(src_node) * static_cast<size_t>(n4) + static_cast<size_t>(c4)];
                }
            }
        }
    } else {
        for (int c = gtid; c < row_floats; c += gstride) {
            for (int i = 1; i < L && i < kTreeMaxNodes; ++i) {
                const int src_node = vout->path_nodes[i];
                if (src_node != i && src_node > i && src_node < kTreeMaxNodes) {
                    taps[static_cast<size_t>(i) * static_cast<size_t>(row_floats) + static_cast<size_t>(c)] =
                        taps[static_cast<size_t>(src_node) * static_cast<size_t>(row_floats) + static_cast<size_t>(c)];
                }
            }
        }
    }
}

} // namespace strata::glimmer::kernels
