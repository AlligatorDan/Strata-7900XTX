// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "nc_pdl.cuh"
#include "strata/kernels/dp4a.hpp"

#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <float.h>
#include "ncx/ncx_hip_dpp.cuh"  // RDNA2: register-file lane exchanges (bit-identical)

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

bool nc_hip_has_gfx11_wmma(int dev_id) {
#if defined(STRATA_USE_HIP)
    static int g_wmma_cache[32] = {};  // 0 unknown, 1 yes, 2 no
    if (dev_id >= 0 && dev_id < 32 && g_wmma_cache[dev_id] != 0) {
        return g_wmma_cache[dev_id] == 1;
    }
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess) {
        const char* a = prop.gcnArchName;
        ok = (std::strncmp(a, "gfx1100", 7) == 0) || (std::strncmp(a, "gfx1101", 7) == 0) ||
             (std::strncmp(a, "gfx1102", 7) == 0) || (std::strncmp(a, "gfx1103", 7) == 0) ||
             (std::strncmp(a, "gfx1150", 7) == 0) || (std::strncmp(a, "gfx1151", 7) == 0);
    }
    if (dev_id >= 0 && dev_id < 32) g_wmma_cache[dev_id] = ok ? 1 : 2;
    return ok;
#else
    (void)dev_id;
    return false;
#endif
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

#if defined(STRATA_USE_HIP)
static bool current_hip_has_gfx11_wmma() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_hip_has_gfx11_wmma(dev);
}
#endif

#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define NC_HIP_GFX11_WMMA_DEVICE 1
using nc_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using nc_f32x8   = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nc_bf16x16 nc_load_bf16x16_lds(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(nc_bf16x16, w);
}

__device__ __forceinline__ nc_bf16x16 nc_load_bf16x16_gmem(const uint16_t* p) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + 8));
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(nc_bf16x16, w);
}
#endif

__device__ __forceinline__ uint16_t nc_f32_to_bf16_bits(float x) {
    uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}

__device__ __forceinline__ float nc_bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0 || e == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ void nc_atomic_add_f32(float* addr, float val) {
#if defined(STRATA_USE_HIP)
    unsafeAtomicAdd(addr, val);
#else
    atomicAdd(addr, val);
#endif
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz,
                                       int8_t* __restrict__ out_xq, float* __restrict__ out_xsc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_act_q8 != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7,
                                     out_act_q8 + (size_t)t * cs, H, dsz);
            } else if (out_xq != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                float m4 = fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)), fmaxf(fabsf(y23.x), fabsf(y23.y)));
                m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 4));
                m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 2));
                m4 = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 1));
                const float sc = (m4 > 0.0f) ? (m4 * (1.0f / 127.0f)) : 0.0f;
                const float inv = (m4 > 0.0f) ? (127.0f / m4) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(y01.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(y01.y * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(y23.x * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(y23.y * inv)));
                const uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF)) |
                                    (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                    (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                    (static_cast<uint32_t>(q3 & 0xFF) << 24);
                reinterpret_cast<uint32_t*>(out_xq + (size_t)t * H)[i] = pk;
                if ((i & 7) == 0) out_xsc[(size_t)t * (H >> 5) + (i >> 3)] = sc;
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8, int8_t* out_xq, float* out_xsc) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 127) == 0);
        const bool fuse_xq = (!fuse_q8 && out_xq != nullptr && out_xsc != nullptr && T <= 8 && (H & 31) == 0);
        k_wide_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0,
            fuse_xq ? out_xq : nullptr,
            fuse_xq ? out_xsc : nullptr);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T <= 8) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        k_wide_write_v4<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// Single-pass fused WideResidual write + next read + RMSNorm (+ optional T<=6 Q8_1 epilogue)
// Bit-exact with k_wide_write_v4 followed by k_wide_read_rmsnorm_v4; halves launches & FP32 stream traffic!
__global__ void k_wide_write_read_rmsnorm_v4(float* __restrict__ streams,
                                             const __nv_bfloat16* __restrict__ update,
                                             const __nv_bfloat16* __restrict__ extra_update,
                                             const float* __restrict__ write_param,
                                             const float* __restrict__ ret_param,
                                             float max_forget,
                                             const float* __restrict__ read_param,
                                             const __nv_bfloat16* __restrict__ norm_w,
                                             __nv_bfloat16* __restrict__ out,
                                             int H, float eps, bool prebaked,
                                             uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;
    __shared__ float s_warp[8];

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));
    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    const uint2* upd4 = reinterpret_cast<const uint2*>(update + (int64_t)t * H);
    const uint2* ext4 = extra_update ? reinterpret_cast<const uint2*>(extra_update + (int64_t)t * H) : nullptr;
    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 u = upd4[i];
            float2 u01 = nc_bf162_to_f32x2_dev(u.x);
            float2 u23 = nc_bf162_to_f32x2_dev(u.y);
            if (ext4 != nullptr) {
                uint2 e = ext4[i];
                float2 e01 = nc_bf162_to_f32x2_dev(e.x);
                float2 e23 = nc_bf162_to_f32x2_dev(e.y);
                u01.x += e01.x; u01.y += e01.y;
                u23.x += e23.x; u23.y += e23.y;
            }
            float4 a = st0[i];
            a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
            a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
            st0[i] = a;

            float4 b = st1[i];
            b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
            b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
            st1[i] = b;

            float4 c = st2[i];
            c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
            c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
            st2[i] = c;

            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_act_q8 != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7,
                                     out_act_q8 + (size_t)t * cs, H, dsz);
            }
        }
    }
}

void nc_wide_write_read_rmsnorm(float* streams, const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param, const float* d_ret_param,
                                float max_forget,
                                const float* d_read_param, const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int H, int R, float eps, cudaStream_t stream,
                                bool prebaked, uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 127) == 0);
        k_wide_write_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget,
            d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0);
    } else {
        nc_wide_write(streams, update, extra_update, d_write_param, d_ret_param,
                      max_forget, T, H, R, stream, prebaked);
        nc_wide_read_rmsnorm(streams, d_read_param, norm_w, out, T, H, R, eps, stream, prebaked, out_act_q8);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                     uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 31) == 0);
    k_rmsnorm_tmpl<__nv_bfloat16><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0,
        fuse_q8 ? nc_act_img_dsz(H) : 0);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0,
        fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_add_rmsnorm_f32_to_bf16(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int H, float eps,
                                          uint8_t* __restrict__ out_act_q8,
                                          size_t cs, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_warp[8];

    const float* a_row = a + (int64_t)t * H;
    const float* b_row = b + (int64_t)t * H;
    __nv_bfloat16* dst = out + (int64_t)t * H;

    float sumsq = 0.0f;
    float regs[8];
    const bool cache_regs = (H <= 2048);
    if (cache_regs) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = tid + k * 256;
            if (h < H) {
                const float x = a_row[h] + b_row[h];
                regs[k] = x;
                sumsq = fmaf(x, x, sumsq);
            }
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            const float x = a_row[h] + b_row[h];
            sumsq = fmaf(x, x, sumsq);
        }
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    if (cache_regs) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = tid + k * 256;
            if (h < H) {
                __nv_bfloat16 ob = nc_f32_to_bf16_dev(regs[k] * inv_rms * nc_bf16_to_f32_dev(w[h]));
                dst[h] = ob;
                if (out_act_q8 != nullptr) {
                    d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                          out_act_q8 + (size_t)t * cs, H, dsz);
                }
            }
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            const float x = a_row[h] + b_row[h];
            __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
            dst[h] = ob;
            if (out_act_q8 != nullptr) {
                d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                      out_act_q8 + (size_t)t * cs, H, dsz);
            }
        }
    }
}

void nc_add_rmsnorm_f32_to_bf16(const float* a, const float* b, const __nv_bfloat16* w,
                                __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                                uint8_t* out_act_q8) {
    if (b == nullptr) {
        nc_rmsnorm_f32_to_bf16(a, w, out, T, H, eps, stream, out_act_q8);
        return;
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 31) == 0);
    k_add_rmsnorm_f32_to_bf16<<<T, 256, 0, stream>>>(
        a, b, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0,
        fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 8);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8, size_t dsz,
                              float* __restrict__ zero_buf) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (zero_buf != nullptr) zero_buf[i] = 0.0f;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(v, (int)(i >> 5), (int)(i & 31), out_act_q8, (int)n, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8, float* zero_buf) {
    const bool fuse_q8 = (out_act_q8 != nullptr && (n & 31) == 0);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz((int)n) : 0, zero_buf);
}

__global__ void k_concat_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                              __nv_bfloat16* __restrict__ out, int T, int H,
                              uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    __nv_bfloat16 ob = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), c >> 5, c & 31,
                              out_act_q8 + (size_t)t * cs, 2 * H, dsz);
    }
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream,
                    uint8_t* out_act_q8) {
    int64_t total = (int64_t)T * 2 * H;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (H & 31) == 0);
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        a, b, out, T, H, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(2 * H) : 0,
        fuse_q8 ? nc_act_img_dsz(2 * H) : 0);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_3_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2, int T) {
    const int tot = d0 + d1 + d2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    o2[(int64_t)t * d2 + c] = v;
}

void nc_split_3_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2);
    k_split_3_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, o2, d2, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 BF16 <-> FP16 conversion helpers for FP16 Tensor Core cuBLAS fallback ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 fast path + M<=4) + Multi-SM cuBLAS TC GEMM
// ============================================================================
template <typename OutT>
__global__ void k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ W,
                               OutT* __restrict__ C,
                               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
              fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
              fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
              fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_bf16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                const __nv_bfloat16* __restrict__ W,
                                OutT* __restrict__ C,
                                int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                     fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                     fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[m]))))))));
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_bf16_to_f32_cvt(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

__global__ void k_f32_to_bf16_cvt(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(in[i]);
}

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 8 && (K & 7) == 0) {
        k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    nc_cublas_check_before("nc_bf16_linear", M, N, K);
    nc_cublas_check_after(cublasSetStream(handle, stream), "nc_bf16_linear:SetStream", M, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         W, CUDA_R_16BF, K,
                         A, CUDA_R_16BF, K,
                         &beta,
                         C, CUDA_R_16BF, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_bf16_linear:BF16", M, N, K);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f32, CUDA_R_32F, K,
                         a_f32, CUDA_R_32F, K,
                         &beta,
                         c_f32, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "nc_bf16_linear:F32", M, N, K);
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        nc_cublas_check_before("nc_bf16_linear:F16", M, N, K);
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f16, CUDA_R_16F, K,
                         a_f16, CUDA_R_16F, K,
                         &beta,
                         c_f16, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_bf16_linear:F16", M, N, K);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 8 && (K & 7) == 0) {
        k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    nc_cublas_check_before("nc_bf16_linear_f32", M, N, K);
    nc_cublas_check_after(cublasSetStream(handle, stream), "nc_bf16_linear_f32:SetStream", M, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         W, CUDA_R_16BF, K,
                         A, CUDA_R_16BF, K,
                         &beta,
                         C, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_bf16_linear_f32:BF16", M, N, K);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f32, CUDA_R_32F, K,
                         a_f32, CUDA_R_32F, K,
                         &beta,
                         C, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "nc_bf16_linear_f32:F32", M, N, K);
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        nc_cublas_check_before("nc_bf16_linear_f32:F16", M, N, K);
        nc_cublas_check_after(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f16, CUDA_R_16F, K,
                         a_f16, CUDA_R_16F, K,
                         &beta,
                         C, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_bf16_linear_f32:F16", M, N, K);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<float>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]) * sc;

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                acc[m] = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, acc[m]));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                acc[m] = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (M > 8 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 8 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 8) {
                int mc = (M - m < 8) ? (M - m) : 8;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        nc_cublas_check_before("nc_linear:FP8_F16", M, W.N, W.K);
        nc_cublas_check_after(cublasSetStream(handle, stream), "nc_linear:FP8_F16:SetStream", M, W.N, W.K);
        const float alpha = 1.0f, beta = 0.0f;
        nc_cublas_check_after(
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                         w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                         c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_linear:FP8_F16", M, W.N, W.K);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, dst_bf16, W.N, W.K);
    } else if (W.qtype == NcQuantType::Q8_0 && W.planar_q8) {
        nc_dequant_q8_0_planar_to_bf16(W.raw, dst_bf16, W.N, W.K, stream);
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (M > 8 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 8 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 8) {
                int mc = (M - m < 8) ? (M - m) : 8;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        std::exit(1);
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        nc_cublas_check_before("nc_linear_f32:FP8_F16", M, W.N, W.K);
        nc_cublas_check_after(cublasSetStream(handle, stream), "nc_linear_f32:FP8_F16:SetStream", M, W.N, W.K);
        const float alpha = 1.0f, beta = 0.0f;
        nc_cublas_check_after(
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                         w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                         C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "nc_linear_f32:FP8_F16", M, W.N, W.K);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    k_gdp_conv1d_silu_qkv<<<(tot + 255) / 256, 256, 0, stream>>>(
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}

// Multi-slot batched T=1 conv1d + SiLU across B<=6 independent slots in a single kernel launch
__global__ void k_gdp_conv1d_silu_qkv_batch(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, const __nv_bfloat16* __restrict__ v_w, int dv,
    NcGdpBatchPtrs ptrs) {
    const int b = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in = nullptr;
    __nv_bfloat16* out = nullptr;
    __nv_bfloat16* conv_state = nullptr;
    const __nv_bfloat16* conv_w = nullptr;
    int c = 0, C = 0;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = ptrs.q_st[b]; conv_w = q_w; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = ptrs.k_st[b]; conv_w = k_w; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = ptrs.v_st[b]; conv_w = v_w; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    const float w0 = nc_bf16_to_f32_dev(w[0]);
    const float w1 = nc_bf16_to_f32_dev(w[1]);
    const float w2 = nc_bf16_to_f32_dev(w[2]);
    const float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    const float s0 = nc_bf16_to_f32_dev(st[0]);
    const float s1 = nc_bf16_to_f32_dev(st[1]);
    const float s2 = nc_bf16_to_f32_dev(st[2]);

    const float x = nc_bf16_to_f32_dev(in[(int64_t)b * C + c]);
    const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
    out[(int64_t)b * C + c] = nc_f32_to_bf16_dev(d_silu(y));
    st[0] = nc_f32_to_bf16_dev(s1);
    st[1] = nc_f32_to_bf16_dev(s2);
    st[2] = nc_f32_to_bf16_dev(x);
}

__global__ void k_gdp_conv1d_silu_qkv_batch_mv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, const __nv_bfloat16* __restrict__ v_w, int dv,
    NcGdpBatchPtrs ptrs, int V, bool record_hist) {
    const int b = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in = nullptr;
    __nv_bfloat16* out = nullptr;
    __nv_bfloat16* conv_state = nullptr;
    const __nv_bfloat16* conv_w = nullptr;
    __nv_bfloat16* conv_hist = nullptr;
    int c = 0, C = 0;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = ptrs.q_st[b]; conv_w = q_w; conv_hist = ptrs.q_hist[b]; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = ptrs.k_st[b]; conv_w = k_w; conv_hist = ptrs.k_hist[b]; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = ptrs.v_st[b]; conv_w = v_w; conv_hist = ptrs.v_hist[b]; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    const float w0 = nc_bf16_to_f32_dev(w[0]);
    const float w1 = nc_bf16_to_f32_dev(w[1]);
    const float w2 = nc_bf16_to_f32_dev(w[2]);
    const float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int v = 0; v < V; ++v) {
        const int tok = b * V + v;
        const float x = nc_bf16_to_f32_dev(in[(int64_t)tok * C + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)tok * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (record_hist && conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)v * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv_batch(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, const __nv_bfloat16* q_w, int dq,
                                  const __nv_bfloat16* k_in, __nv_bfloat16* k_out, const __nv_bfloat16* k_w, int dk,
                                  const __nv_bfloat16* v_in, __nv_bfloat16* v_out, const __nv_bfloat16* v_w, int dv,
                                  const NcGdpBatchPtrs& ptrs, int B, cudaStream_t stream,
                                  int V, bool record_hist) {
    if (B <= 0 || V <= 0) return;
    int tot = dq + dk + dv;
    dim3 grid((tot + 255) / 256, B);
    if (V == 1 && !record_hist) {
        k_gdp_conv1d_silu_qkv_batch<<<grid, 256, 0, stream>>>(
            q_in, q_out, q_w, dq,
            k_in, k_out, k_w, dk,
            v_in, v_out, v_w, dv, ptrs);
    } else {
        k_gdp_conv1d_silu_qkv_batch_mv<<<grid, 256, 0, stream>>>(
            q_in, q_out, q_w, dq,
            k_in, k_out, k_w, dk,
            v_in, v_out, v_w, dv, ptrs, V, record_hist);
    }
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Barrier-free Wave32 float4 GDP recurrence (zero __syncthreads, zero LDS!):
// Each independent 32-lane warp owns 2 dv rows (4 warps/block = 8 dv rows -> 192 blocks on Nano)
// and holds all 128 dk columns in registers (4 dk/lane via coalesced float4 / uint2 vector loads).
static bool nc_gdp_nobarrier_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_GDP_NOBARRIER");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ float4 nc_bf16x4_to_f32x4_dev(uint2 u) {
    float2 p0 = nc_bf162_to_f32x2_dev(u.x);
    float2 p1 = nc_bf162_to_f32x2_dev(u.y);
    return make_float4(p0.x, p0.y, p1.x, p1.y);
}

__global__ void __launch_bounds__(128, 4) k_gdp_recurrence_128x8_w32(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool skip_last_hist) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;   // 0..31 -> dk cols [lane*4 .. lane*4+3]
    const int dv0  = blockIdx.y * 8 + wid * 2;
    const int dv1  = dv0 + 1;

    float4* head_state_v4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * 64 * 128);
    float4 s0 = head_state_v4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state_v4[(int64_t)dv1 * 32 + lane];

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q);
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k);

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        const float decay_f = expf(g_log);
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const float4 kv = nc_bf16x4_to_f32x4_dev(__ldg(k_u2 + kh_idx * 32 + lane));
            const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float inv_kn = rsqrtf(ksq + 1e-6f);
            const float4 kh = make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);

            const float mem0 = warp_reduce_sum(s0.x * kh.x + s0.y * kh.y + s0.z * kh.z + s0.w * kh.w);
            const float mem1 = warp_reduce_sum(s1.x * kh.x + s1.y * kh.y + s1.z * kh.z + s1.w * kh.w);

            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float v0 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv0]);
            const float v1 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv1]);
            const float del0 = (v0 - mem0) * beta_f;
            const float del1 = (v1 - mem1) * beta_f;
            s0.x = fmaf(del0, kh.x, s0.x); s0.y = fmaf(del0, kh.y, s0.y);
            s0.z = fmaf(del0, kh.z, s0.z); s0.w = fmaf(del0, kh.w, s0.w);
            s1.x = fmaf(del1, kh.x, s1.x); s1.y = fmaf(del1, kh.y, s1.y);
            s1.z = fmaf(del1, kh.z, s1.z); s1.w = fmaf(del1, kh.w, s1.w);
        }

        const float4 qv = nc_bf16x4_to_f32x4_dev(__ldg(q_u2 + ((int64_t)t * H + h) * 32 + lane));
        const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float inv_qn = rsqrtf(qsq + 1e-6f) * q_scale;
        const float4 qh = make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);

        const float o0 = warp_reduce_sum(s0.x * qh.x + s0.y * qh.y + s0.z * qh.z + s0.w * qh.w);
        const float o1 = warp_reduce_sum(s1.x * qh.x + s1.y * qh.y + s1.z * qh.z + s1.w * qh.w);
        if (lane == 0) {
            out[((int64_t)t * H + h) * 64 + dv0] = nc_f32_to_bf16_dev(o0);
            out[((int64_t)t * H + h) * 64 + dv1] = nc_f32_to_bf16_dev(o1);
        }
        if (ssm_hist != nullptr && !(skip_last_hist && t + 1 == T)) {
            float4* hist_v4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * 64 * 128);
            hist_v4[(int64_t)dv0 * 32 + lane] = s0;
            hist_v4[(int64_t)dv1 * 32 + lane] = s1;
        }
    }

    head_state_v4[(int64_t)dv0 * 32 + lane] = s0;
    head_state_v4[(int64_t)dv1 * 32 + lane] = s1;
}

__global__ void __launch_bounds__(128, 4) k_gdp_recurrence_128x8_batch_w32(
    const __nv_bfloat16* __restrict__ q,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [B, H, n_hh, 128] or [B, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [B, H, n_hh, 64]  or [B, n_hh, H, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [B, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [B, H, n_hh] or [B, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    NcGdpBatchPtrs ptrs,
    __nv_bfloat16* __restrict__ out,              // [B, H, 64]
    int H, int n_hh, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int b    = blockIdx.z;
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv0  = blockIdx.y * 8 + wid * 2;
    const int dv1  = dv0 + 1;

    float4* head_state_v4 = reinterpret_cast<float4*>(ptrs.ssm[b] + (int64_t)h * 64 * 128);
    float4 s0 = head_state_v4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state_v4[(int64_t)dv1 * 32 + lane];

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q);
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k);

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)b * H + h]) + bias_h;
    const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
    const float decay_f = expf(g_log);
    s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
    s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

    for (int hh = 0; hh < n_hh; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)b * n_hh + hh) * H + h)
            : ((((int64_t)b * H + h) * n_hh) + hh);
        const float4 kv = nc_bf16x4_to_f32x4_dev(__ldg(k_u2 + kh_idx * 32 + lane));
        const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float inv_kn = rsqrtf(ksq + 1e-6f);
        const float4 kh = make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);

        const float mem0 = warp_reduce_sum(s0.x * kh.x + s0.y * kh.y + s0.z * kh.z + s0.w * kh.w);
        const float mem1 = warp_reduce_sum(s1.x * kh.x + s1.y * kh.y + s1.z * kh.z + s1.w * kh.w);

        const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        const float v0 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv0]);
        const float v1 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv1]);
        const float del0 = (v0 - mem0) * beta_f;
        const float del1 = (v1 - mem1) * beta_f;
        s0.x = fmaf(del0, kh.x, s0.x); s0.y = fmaf(del0, kh.y, s0.y);
        s0.z = fmaf(del0, kh.z, s0.z); s0.w = fmaf(del0, kh.w, s0.w);
        s1.x = fmaf(del1, kh.x, s1.x); s1.y = fmaf(del1, kh.y, s1.y);
        s1.z = fmaf(del1, kh.z, s1.z); s1.w = fmaf(del1, kh.w, s1.w);
    }

    const float4 qv = nc_bf16x4_to_f32x4_dev(__ldg(q_u2 + ((int64_t)b * H + h) * 32 + lane));
    const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float inv_qn = rsqrtf(qsq + 1e-6f) * q_scale;
    const float4 qh = make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);

    const float o0 = warp_reduce_sum(s0.x * qh.x + s0.y * qh.y + s0.z * qh.z + s0.w * qh.w);
    const float o1 = warp_reduce_sum(s1.x * qh.x + s1.y * qh.y + s1.z * qh.z + s1.w * qh.w);
    if (lane == 0) {
        out[((int64_t)b * H + h) * 64 + dv0] = nc_f32_to_bf16_dev(o0);
        out[((int64_t)b * H + h) * 64 + dv1] = nc_f32_to_bf16_dev(o1);
    }

    head_state_v4[(int64_t)dv0 * 32 + lane] = s0;
    head_state_v4[(int64_t)dv1 * 32 + lane] = s1;
}

// Cleanroom 8-token blocked Gram-coupled GDP recurrence (#11642):
// Exact algebraic identity for B=8 tokens (M=24 Householder-3 steps), sharing normalized k_hat, q_hat,
// and the 24x24 / 8x24 Gram matrices in shared memory across all 8 dv rows in the block, eliminating
// 100% of inner-loop warp reductions and serial state dependencies within each 8-token block.
// Grid: dim3(n_heads, dv / 8), Block: 128 threads (4 warps x 2 dv rows = 8 dv rows/block, 32 lanes x 4 dk = 128).
__global__ void __launch_bounds__(128, 2) k_gdp_recurrence_block(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, 3, 128] or [T, 3, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, 3, dv]  or [T, 3, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, 3]      or [T, 3, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    constexpr int B = 8;
    constexpr int M = B * 3;  // 24 Householder steps per 8-token block

    const int h    = blockIdx.x;
    const int dv_b = blockIdx.y * 8;
    const int tid  = threadIdx.x;        // 0..127
    const int wid  = tid >> 5;           // 0..3
    const int lane = tid & 31;           // 0..31 (4 consecutive dk elems/lane)
    const int dv0  = dv_b + wid * 2;

    __shared__ float4 s_k[M][32];        // 24 * 128 * 4 = 12,288 B
    __shared__ float4 s_q[B][32];        //  8 * 128 * 4 =  4,096 B
    __shared__ float  s_v[M][8];         // 24 *   8 * 4 =    768 B
    __shared__ float  s_beta[M];         //                   96 B
    __shared__ float  s_gsum[B + 1];     // cumulative log-decay [0..bt]
    __shared__ float  s_gkk[M][M];       // strictly lower-triangular key-key Gram (2,304 B)
    __shared__ float  s_gqk[B][M];       // causal query-key Gram (768 B)

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += B) {
        const int bt = (t0 + B <= T) ? B : (T - t0);
        const int m  = bt * 3;

        // 1) Cumulative log-decays (thread 0..bt-1)
        if (tid == 0) {
            float acc = 0.0f;
            s_gsum[0] = 0.0f;
            for (int u = 0; u < bt; ++u) {
                const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)(t0 + u) * H + h]) + bias_h;
                const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
                acc += g_log;
                s_gsum[u + 1] = acc;
            }
        }

        // 2) Cooperatively normalize all m <= 24 keys across the 4 warps (6 keys/warp max)
        for (int j = wid; j < m; j += 4) {
            const int u  = j / 3;
            const int hh = j - u * 3;
            const int64_t kh_idx = hh_outer
                ? (((int64_t)(t0 + u) * 3 + hh) * H + h)
                : ((((int64_t)(t0 + u) * H + h) * 3) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            s_k[j][lane] = make_float4(k01.x * kinv, k01.y * kinv, k23.x * kinv, k23.y * kinv);
            if (lane == 0) s_beta[j] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            if (lane < 8)  s_v[j][lane] = nc_bf16_to_f32_dev(v[kh_idx * dv + dv_b + lane]);
        }

        // 3) Cooperatively normalize all bt <= 8 queries across the 4 warps (2 queries/warp max)
        for (int u = wid; u < bt; u += 4) {
            const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)(t0 + u) * H + h) * 128)[lane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
            const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
            s_q[u][lane] = make_float4(q01.x * qinv, q01.y * qinv, q23.x * qinv, q23.y * qinv);
        }
        __syncthreads();

        // 4) Cooperatively compute decay-weighted Gram matrices G_kk[j][i] (i < j) and G_qk[u][i] (i < (u+1)*3)
        //    Each warp takes rows j = wid, wid+4, ...; inside each row, all 32 lanes dot 128 dims in 1 warp_reduce_sum!
        for (int j = wid; j < m; j += 4) {
            const int uj = j / 3;
            const float4 kj = s_k[j][lane];
            for (int i = 0; i < j; ++i) {
                const int ui = i / 3;
                const float4 ki = s_k[i][lane];
                const float dot = warp_reduce_sum(kj.x * ki.x + kj.y * ki.y + kj.z * ki.z + kj.w * ki.w);
                if (lane == 0) {
                    const float d_rel = (ui == uj) ? 1.0f : expf(s_gsum[uj + 1] - s_gsum[ui + 1]);
                    s_gkk[j][i] = dot * d_rel;
                }
            }
        }
        for (int u = wid; u < bt; u += 4) {
            const float4 qu = s_q[u][lane];
            const int lim = (u + 1) * 3;
            for (int i = 0; i < lim; ++i) {
                const int ui = i / 3;
                const float4 ki = s_k[i][lane];
                const float dot = warp_reduce_sum(qu.x * ki.x + qu.y * ki.y + qu.z * ki.z + qu.w * ki.w);
                if (lane == 0) {
                    const float d_rel = (ui == u) ? 1.0f : expf(s_gsum[u + 1] - s_gsum[ui + 1]);
                    s_gqk[u][i] = dot * d_rel;
                }
            }
        }
        __syncthreads();

        // 5) Batched initial state matvec: all m <= 24 key projections and bt <= 8 query projections against S_start
        //    No data dependency between j = 0..m-1 -> full FMA pipeline utilization!
        float kv0_a[M], kv0_b[M];
        float qo0_a[B], qo0_b[B];
        for (int j = 0; j < m; ++j) {
            const float4 kj = s_k[j][lane];
            kv0_a[j] = warp_reduce_sum(s0.x * kj.x + s0.y * kj.y + s0.z * kj.z + s0.w * kj.w);
            kv0_b[j] = warp_reduce_sum(s1.x * kj.x + s1.y * kj.y + s1.z * kj.z + s1.w * kj.w);
        }
        for (int u = 0; u < bt; ++u) {
            const float4 qu = s_q[u][lane];
            qo0_a[u] = warp_reduce_sum(s0.x * qu.x + s0.y * qu.y + s0.z * qu.z + s0.w * qu.w);
            qo0_b[u] = warp_reduce_sum(s1.x * qu.x + s1.y * qu.y + s1.z * qu.z + s1.w * qu.w);
        }

        // 6) Scalar triangular WY solve in registers (ZERO warp shuffles, ZERO barriers!)
        float d_start[B], d_end[B];
        const float g_tot = s_gsum[bt];
        for (int u = 0; u < bt; ++u) {
            d_start[u] = expf(s_gsum[u + 1]);
            d_end[u]   = (u + 1 == bt) ? 1.0f : expf(g_tot - s_gsum[u + 1]);
        }

        const int r0 = wid * 2;
        const int r1 = wid * 2 + 1;
        float del0[M], del1[M];
        for (int j = 0; j < m; ++j) {
            const int u = j / 3;
            float mem0 = d_start[u] * kv0_a[j];
            float mem1 = d_start[u] * kv0_b[j];
            for (int i = 0; i < j; ++i) {
                const float gji = s_gkk[j][i];
                mem0 = fmaf(del0[i], gji, mem0);
                mem1 = fmaf(del1[i], gji, mem1);
            }
            const float bf = s_beta[j];
            del0[j] = (s_v[j][r0] - mem0) * bf;
            del1[j] = (s_v[j][r1] - mem1) * bf;
        }

        // 7) Emit all bt outputs (lane 0 per warp writes bf162)
        if (lane == 0) {
            for (int u = 0; u < bt; ++u) {
                float o0 = d_start[u] * qo0_a[u];
                float o1 = d_start[u] * qo0_b[u];
                const int lim = (u + 1) * 3;
                for (int i = 0; i < lim; ++i) {
                    const float gui = s_gqk[u][i];
                    o0 = fmaf(del0[i], gui, o0);
                    o1 = fmaf(del1[i], gui, o1);
                }
                *reinterpret_cast<uint32_t*>(out + ((int64_t)(t0 + u) * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
            }
        }

        // 8) Batched rank-m state update ONCE per 8-token block (1 decay multiply + m independent FMAs)
        const float d_blk = expf(g_tot);
        s0.x *= d_blk; s0.y *= d_blk; s0.z *= d_blk; s0.w *= d_blk;
        s1.x *= d_blk; s1.y *= d_blk; s1.z *= d_blk; s1.w *= d_blk;
        for (int i = 0; i < m; ++i) {
            const float de = d_end[i / 3];
            const float a0 = del0[i] * de;
            const float a1 = del1[i] * de;
            const float4 ki = s_k[i][lane];
            s0.x = fmaf(a0, ki.x, s0.x); s0.y = fmaf(a0, ki.y, s0.y); s0.z = fmaf(a0, ki.z, s0.z); s0.w = fmaf(a0, ki.w, s0.w);
            s1.x = fmaf(a1, ki.x, s1.x); s1.y = fmaf(a1, ki.y, s1.y); s1.z = fmaf(a1, ki.z, s1.z); s1.w = fmaf(a1, ki.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    static const bool block_on = !std::getenv("NC_GDP_BLOCK") || std::atoi(std::getenv("NC_GDP_BLOCK")) != 0;
    if (block_on && T >= 8 && ssm_hist == nullptr && dk == 128 && (dv & 7) == 0 && n_hh == 3 && aligned) {
        k_gdp_recurrence_block<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv,
            decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        return;
    }
    if (dk == 128 && (dv & 7) == 0 && nc_gdp_nobarrier_enabled()) {
#if defined(STRATA_USE_HIP)
        if (current_hip_has_gfx11_wmma()) {
            const bool skip_last_hist = (ssm_hist != nullptr && T > 1);
            k_gdp_recurrence_128x8_w32<<<grid, 128, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
                decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, skip_last_hist);
            return;
        }
#else
        const bool skip_last_hist = (ssm_hist != nullptr && T > 1);
        k_gdp_recurrence_128x8_w32<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, skip_last_hist);
        return;
#endif
    }
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

// Multi-slot batched T=1 GDP recurrence across B<=6 independent slots in a single kernel launch
__global__ void k_gdp_recurrence_128x8_batch(
    const __nv_bfloat16* __restrict__ q,          // [B, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [B, H, n_hh, 128] or [B, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [B, H, n_hh, 64]  or [B, n_hh, H, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [B, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [B, H, n_hh] or [B, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    NcGdpBatchPtrs ptrs,
    __nv_bfloat16* __restrict__ out,              // [B, H, 64]
    int H, int n_hh, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int b       = blockIdx.z;
    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ptrs.ssm[b] + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)b * H + h]) + bias_h;
    const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
    const float decay_f = expf(g_log);
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] *= decay_f;

    for (int hh = 0; hh < n_hh; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)b * n_hh + hh) * H + h)
            : ((((int64_t)b * H + h) * n_hh) + hh);
        const float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
        const float ksq = warp_reduce_sum(kv_val * kv_val);
        if (lane == 0) s_norm[wid] = ksq;
        if (dk < 8) {
            s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
        }
        __syncthreads();
        const float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = warp_reduce_sum(s[r] * k_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();

        const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
            const float delta  = (s_v[r] - kv_mem) * beta_f;
            s[r] = fmaf(delta, k_hat, s[r]);
        }
        __syncthreads();
    }

    const float q_val = nc_bf16_to_f32_dev(q[((int64_t)b * H + h) * 128 + dk]);
    const float qsq = warp_reduce_sum(q_val * q_val);
    if (lane == 0) s_norm[wid] = qsq;
    __syncthreads();
    const float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float p = warp_reduce_sum(s[r] * q_hat);
        if (lane == 0) s_red[r][wid] = p;
    }
    __syncthreads();
    if (dk < 8) {
        const float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
        out[((int64_t)b * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

__global__ void __launch_bounds__(128, 4) k_gdp_recurrence_128x8_batch_mv_w32(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    NcGdpBatchPtrs ptrs,
    __nv_bfloat16* __restrict__ out,
    int H, int n_hh, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer,
    int V, bool record_hist) {

    const int b    = blockIdx.z;
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv0  = blockIdx.y * 8 + wid * 2;
    const int dv1  = dv0 + 1;

    float4* head_state_v4 = reinterpret_cast<float4*>(ptrs.ssm[b] + (int64_t)h * 64 * 128);
    float4 s0 = head_state_v4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state_v4[(int64_t)dv1 * 32 + lane];

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q);
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k);

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);
    float* ssm_hist = record_hist ? ptrs.ssm_hist[b] : nullptr;

    for (int tv = 0; tv < V; ++tv) {
        const int tok = b * V + tv;
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)tok * H + h]) + bias_h;
        const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        const float decay_f = expf(g_log);
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)tok * n_hh + hh) * H + h)
                : ((((int64_t)tok * H + h) * n_hh) + hh);
            const float4 kv = nc_bf16x4_to_f32x4_dev(__ldg(k_u2 + kh_idx * 32 + lane));
            const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float inv_kn = rsqrtf(ksq + 1e-6f);
            const float4 kh = make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);

            const float mem0 = warp_reduce_sum(s0.x * kh.x + s0.y * kh.y + s0.z * kh.z + s0.w * kh.w);
            const float mem1 = warp_reduce_sum(s1.x * kh.x + s1.y * kh.y + s1.z * kh.z + s1.w * kh.w);

            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float v0 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv0]);
            const float v1 = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv1]);
            const float del0 = (v0 - mem0) * beta_f;
            const float del1 = (v1 - mem1) * beta_f;
            s0.x = fmaf(del0, kh.x, s0.x); s0.y = fmaf(del0, kh.y, s0.y);
            s0.z = fmaf(del0, kh.z, s0.z); s0.w = fmaf(del0, kh.w, s0.w);
            s1.x = fmaf(del1, kh.x, s1.x); s1.y = fmaf(del1, kh.y, s1.y);
            s1.z = fmaf(del1, kh.z, s1.z); s1.w = fmaf(del1, kh.w, s1.w);
        }

        const float4 qv = nc_bf16x4_to_f32x4_dev(__ldg(q_u2 + ((int64_t)tok * H + h) * 32 + lane));
        const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float inv_qn = rsqrtf(qsq + 1e-6f) * q_scale;
        const float4 qh = make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);

        const float o0 = warp_reduce_sum(s0.x * qh.x + s0.y * qh.y + s0.z * qh.z + s0.w * qh.w);
        const float o1 = warp_reduce_sum(s1.x * qh.x + s1.y * qh.y + s1.z * qh.z + s1.w * qh.w);
        if (lane == 0) {
            out[((int64_t)tok * H + h) * 64 + dv0] = nc_f32_to_bf16_dev(o0);
            out[((int64_t)tok * H + h) * 64 + dv1] = nc_f32_to_bf16_dev(o1);
        }
        if (ssm_hist != nullptr && !(V > 1 && tv + 1 == V)) {
            float4* hist_v4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)tv * H + h) * 64 * 128);
            hist_v4[(int64_t)dv0 * 32 + lane] = s0;
            hist_v4[(int64_t)dv1 * 32 + lane] = s1;
        }
    }

    head_state_v4[(int64_t)dv0 * 32 + lane] = s0;
    head_state_v4[(int64_t)dv1 * 32 + lane] = s1;
}

__global__ void k_gdp_recurrence_128x8_batch_mv(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    NcGdpBatchPtrs ptrs,
    __nv_bfloat16* __restrict__ out,
    int H, int n_hh, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer,
    int V, bool record_hist) {

    const int b       = blockIdx.z;
    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x;
    const int lane    = dk & 31;
    const int wid     = dk >> 5;

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ptrs.ssm[b] + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);
    float* ssm_hist = record_hist ? ptrs.ssm_hist[b] : nullptr;

    for (int tv = 0; tv < V; ++tv) {
        const int tok = b * V + tv;
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)tok * H + h]) + bias_h;
        const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        const float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)tok * n_hh + hh) * H + h)
                : ((((int64_t)tok * H + h) * n_hh) + hh);
            const float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            const float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            __syncthreads();
            const float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                s[r] = fmaf((s_v[r] - kv_mem) * beta_f, k_hat, s[r]);
            }
            __syncthreads();
        }
        const float q_val = nc_bf16_to_f32_dev(q[((int64_t)tok * H + h) * 128 + dk]);
        const float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        const float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            const float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)tok * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr && !(V > 1 && tv + 1 == V)) {
            float* hd = ssm_hist + ((int64_t)tv * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hd[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
}

void nc_gdp_recurrence_batch(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                             const float* A_log, const float* dt_bias,
                             const NcGdpBatchPtrs& ptrs, __nv_bfloat16* out,
                             int B, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound,
                             cudaStream_t stream, bool neg_exp_a_prebaked, bool hh_outer,
                             int V, bool record_hist) {
    if (B <= 0 || V <= 0) return;
    dim3 grid(n_heads, dv / 8, B);
    const bool use_w32 = (dk == 128 && (dv & 7) == 0 && nc_gdp_nobarrier_enabled()
#if defined(STRATA_USE_HIP)
                          && current_hip_has_gfx11_wmma()
#endif
    );
    if (V == 1 && !record_hist) {
        if (use_w32) {
            k_gdp_recurrence_128x8_batch_w32<<<grid, 128, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ptrs, out, n_heads, n_hh,
                decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        } else {
            k_gdp_recurrence_128x8_batch<<<grid, 128, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ptrs, out, n_heads, n_hh,
                decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        }
        return;
    }
    if (use_w32) {
        k_gdp_recurrence_128x8_batch_mv_w32<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ptrs, out, n_heads, n_hh,
            decay_lower_bound, neg_exp_a_prebaked, hh_outer, V, record_hist);
    } else {
        k_gdp_recurrence_128x8_batch_mv<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ptrs, out, n_heads, n_hh,
            decay_lower_bound, neg_exp_a_prebaked, hh_outer, V, record_hist);
    }
}

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across CUDA & HIP (gfx1100), zero divergence.
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__device__ __forceinline__ float4 d_gdp_wy_norm4(const __nv_bfloat16* x, int lane) {
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = make_float4(nc_bf16_to_f32_dev(p[0]), nc_bf16_to_f32_dev(p[1]),
                           nc_bf16_to_f32_dev(p[2]), nc_bf16_to_f32_dev(p[3]));
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

__global__ void k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer) {
    const int b = blockIdx.y;
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l);
            const float qs = rsqrtf(128.0f);
            x = make_float4(qn.x * qs, qn.y * qs, qn.z * qs, qn.w * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx])) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
                    z.g[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nc_bf16_to_f32_dev(v[kh_idx * 64 + d]) : 0.0f;
        }
    }
}

template <int M>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][97]) {
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        __syncthreads();
    }
}

__global__ void k_gdp_wy_factor(GdpWyBlock* __restrict__ blocks) {
    GdpWyBlock& z = blocks[blockIdx.x];
    __shared__ float L[96][97];
    __shared__ float g[32][33];
    const int id = threadIdx.x;
    if (id < 32) {
        float f = 1.0f;
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    __syncthreads();
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    __syncthreads();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
    }
}

__global__ void k_gdp_wy_store(float* __restrict__ ssm_state,
                               __nv_bfloat16* __restrict__ out,
                               const GdpWyBlock* __restrict__ blocks,
                               int T, int H, int start) {
    const int h = blockIdx.y;
    const GdpWyBlock& z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                out[((int64_t)(start + i) * H + h) * 64 + j] = nc_f32_to_bf16_dev(y + z.wu[96 + i][128 + j]);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = fmaf(z.total, ssm_state[idx], y);
        }
    }
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> bool {
        nc_cublas_check_before("nc_gdp_wy_prefill", M, N, K);
        const cublasStatus_t st = cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
        nc_cublas_check_after(st, "nc_gdp_wy_prefill", M, N, K);
        return st == CUBLAS_STATUS_SUCCESS;
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        k_gdp_wy_prepare<<<dim3(32, count), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);

        GdpWyBlock* z = blocks;
        if (!mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false))
            return false;
        k_gdp_wy_factor<<<count, 256, 0, stream>>>(z);
        if (!mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false))
            return false;

        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (!mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true))
                return false;
            if (!mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false))
                return false;
            k_gdp_wy_store<<<dim3(40, n_heads), 256, 0, stream>>>(ssm_state, o_sub, z, sub_T, n_heads, start);
        }
    }
    return true;
}

// ============================================================================
// Phase 10B: Pre-normalized Head-Major GDP Prefill Recurrence (Wave32, 4 rows/warp)
// Precomputes k_hat, q_hat, v_f32, decay, beta ONCE per (h, t) into contiguous head-major
// workspace (reusing d_fp8_deq, fits inside L3 Infinity Cache), eliminating 32x redundant
// normalizations/transcendentals and 18KB strides while overlapping 4-row warp reductions.
// Bit-exact FP32 arithmetic with k_gdp_recurrence_128x8_w32!
// ============================================================================
struct alignas(16) GdpPrenormTok {
    float k_hat[3][128]; // 1536 B
    float q_hat[128];    //  512 B
    float v[3][64];      //  768 B
    float decay;         //    4 B
    float beta[3];       //   12 B
}; // 2832 B (exact multiple of 16B)

__global__ void __launch_bounds__(128, 4) k_gdp_prep_head_major(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpPrenormTok* __restrict__ buf,
    int sub_T, int H, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int h    = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.x * 4 + wid;
    if (t >= sub_T) return;

    GdpPrenormTok& dst = buf[(size_t)h * (size_t)sub_T + (size_t)t];
    const uint2* q_u2  = reinterpret_cast<const uint2*>(q);
    const uint2* k_u2  = reinterpret_cast<const uint2*>(k);

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float d_in      = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
    const float decay_f   = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
    if (lane == 0) dst.decay = decay_f;

    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)t * 3 + hh) * H + h)
            : ((((int64_t)t * H + h) * 3) + hh);
        const float4 kv = nc_bf16x4_to_f32x4_dev(__ldg(k_u2 + kh_idx * 32 + lane));
        const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float inv_kn = rsqrtf(ksq + 1e-6f);
        reinterpret_cast<float4*>(dst.k_hat[hh])[lane] =
            make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);
        const uint32_t vp = __ldg(reinterpret_cast<const uint32_t*>(v + kh_idx * 64) + lane);
        reinterpret_cast<float2*>(dst.v[hh])[lane] = nc_bf162_to_f32x2_dev(vp);
        if (lane == 0) {
            dst.beta[hh] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        }
    }

    const float4 qv = nc_bf16x4_to_f32x4_dev(__ldg(q_u2 + ((int64_t)t * H + h) * 32 + lane));
    const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float inv_qn = rsqrtf(qsq + 1e-6f) * rsqrtf(128.0f);
    reinterpret_cast<float4*>(dst.q_hat)[lane] =
        make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);
}

template <int RPW>
__global__ void __launch_bounds__(128, 4) k_gdp_recurrence_prenorm_w32(
    const GdpPrenormTok* __restrict__ buf,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int sub_T, int H) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;   // 0..31 -> dk [lane*4..lane*4+3]
    const int dv0  = blockIdx.y * (4 * RPW) + wid * RPW;

    float4* head_state_v4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * 64 * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        s[r] = head_state_v4[(int64_t)(dv0 + r) * 32 + lane];
    }

    const GdpPrenormTok* head_toks = buf + (size_t)h * (size_t)sub_T;
    for (int t = 0; t < sub_T; ++t) {
        const GdpPrenormTok* tok = head_toks + t;
        const float4 db = __ldg(reinterpret_cast<const float4*>(&tok->decay));
        const float decay_f = db.x;
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
        }

        const float betas[3] = {db.y, db.z, db.w};
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            const float4 kh = __ldg(reinterpret_cast<const float4*>(tok->k_hat[hh]) + lane);
            float mem[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                mem[r] = s[r].x * kh.x + s[r].y * kh.y + s[r].z * kh.z + s[r].w * kh.w;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    mem[r] += __shfl_xor_sync(0xFFFFFFFFu, mem[r], off);
                }
            }
            const float bf = betas[hh];
            if constexpr (RPW == 4) {
                const float4 vv = __ldg(reinterpret_cast<const float4*>(tok->v[hh] + dv0));
                const float d0 = (vv.x - mem[0]) * bf;
                const float d1 = (vv.y - mem[1]) * bf;
                const float d2 = (vv.z - mem[2]) * bf;
                const float d3 = (vv.w - mem[3]) * bf;
                s[0].x = fmaf(d0, kh.x, s[0].x); s[0].y = fmaf(d0, kh.y, s[0].y); s[0].z = fmaf(d0, kh.z, s[0].z); s[0].w = fmaf(d0, kh.w, s[0].w);
                s[1].x = fmaf(d1, kh.x, s[1].x); s[1].y = fmaf(d1, kh.y, s[1].y); s[1].z = fmaf(d1, kh.z, s[1].z); s[1].w = fmaf(d1, kh.w, s[1].w);
                s[2].x = fmaf(d2, kh.x, s[2].x); s[2].y = fmaf(d2, kh.y, s[2].y); s[2].z = fmaf(d2, kh.z, s[2].z); s[2].w = fmaf(d2, kh.w, s[2].w);
                s[3].x = fmaf(d3, kh.x, s[3].x); s[3].y = fmaf(d3, kh.y, s[3].y); s[3].z = fmaf(d3, kh.z, s[3].z); s[3].w = fmaf(d3, kh.w, s[3].w);
            } else {
                const float2 vv = __ldg(reinterpret_cast<const float2*>(tok->v[hh] + dv0));
                const float d0 = (vv.x - mem[0]) * bf;
                const float d1 = (vv.y - mem[1]) * bf;
                s[0].x = fmaf(d0, kh.x, s[0].x); s[0].y = fmaf(d0, kh.y, s[0].y); s[0].z = fmaf(d0, kh.z, s[0].z); s[0].w = fmaf(d0, kh.w, s[0].w);
                s[1].x = fmaf(d1, kh.x, s[1].x); s[1].y = fmaf(d1, kh.y, s[1].y); s[1].z = fmaf(d1, kh.z, s[1].z); s[1].w = fmaf(d1, kh.w, s[1].w);
            }
        }

        const float4 qh = __ldg(reinterpret_cast<const float4*>(tok->q_hat) + lane);
        float ov[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            ov[r] = s[r].x * qh.x + s[r].y * qh.y + s[r].z * qh.z + s[r].w * qh.w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                ov[r] += __shfl_xor_sync(0xFFFFFFFFu, ov[r], off);
            }
        }
        if (lane == 0) {
            __nv_bfloat16* dst_o = out + ((int64_t)t * H + h) * 64 + dv0;
            if constexpr (RPW == 4) {
                *reinterpret_cast<uint2*>(dst_o) = make_uint2(
                    nc_f32x2_to_bf162_bits(ov[0], ov[1]),
                    nc_f32x2_to_bf162_bits(ov[2], ov[3]));
            } else {
                *reinterpret_cast<uint32_t*>(dst_o) = nc_f32x2_to_bf162_bits(ov[0], ov[1]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        head_state_v4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    }
}

size_t nc_gdp_prenorm_workspace_bytes(int max_sub_T, int n_heads) {
    return (size_t)max_sub_T * (size_t)n_heads * sizeof(GdpPrenormTok);
}

bool nc_gdp_recurrence_prenorm(void* workspace, size_t workspace_bytes,
                               const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                               const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                               const float* A_log, const float* dt_bias,
                               float* ssm_state, __nv_bfloat16* out,
                               int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                               bool neg_exp_a_prebaked, bool hh_outer) {
    if (!workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_tok = (size_t)n_heads * sizeof(GdpPrenormTok);
    int cap_sub_T = (int)(workspace_bytes / per_tok);
    if (cap_sub_T < 32) return false;
    static const int max_slice = []() {
        const char* s = std::getenv("STRATA_NC_GDP_PRENORM_SUBT");
        if (!s || !s[0]) return 512;
        const int v = std::atoi(s);
        return (v >= 64 && v <= 2048) ? v : 512;
    }();
    static const int rpw_cfg = []() {
        const char* s = std::getenv("STRATA_NC_GDP_PRENORM_R");
        if (!s || !s[0]) return 4;
        return (std::atoi(s) == 2) ? 2 : 4;
    }();
    const int max_sub_T = std::min(cap_sub_T, max_slice);
    GdpPrenormTok* buf = static_cast<GdpPrenormTok*>(workspace);

    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub       = out + (int64_t)t_off * n_heads * 64;

        k_gdp_prep_head_major<<<dim3((sub_T + 3) / 4, n_heads), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, buf,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);

        if (rpw_cfg == 2) {
            k_gdp_recurrence_prenorm_w32<2><<<dim3(n_heads, 8), 128, 0, stream>>>(
                buf, ssm_state, o_sub, sub_T, n_heads);
        } else {
            k_gdp_recurrence_prenorm_w32<4><<<dim3(n_heads, 4), 128, 0, stream>>>(
                buf, ssm_state, o_sub, sub_T, n_heads);
        }
    }
    return true;
}

// ============================================================================
// Phase 13C: Native RDNA3 Wave32 BF16 WMMA Chunked WY GDP Prefill (C=16, M=48 HH)
// Two-kernel coalesced design (prep + 256-thread 8-wave prefetched scan across 96 CUs):
//   - Prep:  1 WG per (16-tok chunk, head), 128T, 30 KB LDS, LDS-transposed Kt (zero scalar
//            ds_load_u16), WMMA Gram + 48x48 unit-LT inverse + WMMA W & U, 100% uint4 global stores
//   - Scan:  dim3(H, 4) = 96 WGs (16 dv rows/WG), 256T (8 waves), 30 KB LDS, keeps FP32 ssm_state
//            in 8 VGPRs/thread across ALL chunks, Split-K Phase A + next-chunk uint4 prefetch!
// ============================================================================
struct alignas(16) GdpWmmaChunk {
    uint16_t WQ[64][128];         // 16,384 B: rows 0..47 = W, rows 48..63 = Q_dec (4 uint4/T for 256T!)
    uint16_t K_dec_t[3][128][16]; // 12,288 B: [kb][dk][kk] (512B contiguous per WMMA 16x16 tile!)
    uint16_t U_t[4][48][16];      //  6,144 B: [dv_blk][r][dv_loc] (1,536 B contiguous per scan WG!)
    uint16_t R_out[16][48];       //  1,536 B: causal G[t][j/3] * (Q_hat[t] . K_hat[j])
    float    g_total;             //      4 B: prod_{t=0..15} g_t
    uint32_t pad[3];              //     12 B
}; // 36,368 B (16B aligned)

__global__ void __launch_bounds__(128, 2) k_gdp_wmma_wy_prep(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpWmmaChunk* __restrict__ chunks,
    int sub_T, int n_chunks, int H, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
    const int c       = blockIdx.x;
    const int h       = blockIdx.y;
    const int t0      = c * 16;
    const int tid     = threadIdx.x;   // 0..127
    const int wid     = tid >> 5;      // 0..3
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    GdpWmmaChunk& dst = chunks[(size_t)h * (size_t)n_chunks + (size_t)c];

    __shared__ union {
        struct {
            __align__(16) uint16_t K[48][136]; // 13,056 B
            __align__(16) uint16_t Q[16][136]; //  4,352 B
        } kq;
        __align__(16) uint16_t Kt[128][56];    // 14,336 B (transposed -G_from_start * K)
        __align__(16) uint16_t Vt[64][56];     //  7,168 B
    } u_kq;                                    // 17,408 B
    __shared__ union {
        __align__(16) uint16_t R[16][48];      //  1,536 B (Step 2 only, flushed before Step 3)
        __align__(16) uint16_t Tbf[48][56];    //  5,376 B (Step 3..5)
    } u_tbf;                                   //  5,376 B
    __shared__ union {
        struct {
            union {
                float                  D[3][16][17];   // 3,264 B (FP32 diagonal 16x16 blocks)
                __align__(16) uint16_t P_t[3][16][16]; // 1,536 B (BF16 off-diag intermediates)
            } dp;
            __align__(16) uint16_t A_off[3][16][16];   // 1,536 B (0=A10, 1=A20, 2=A21)
            __align__(16) uint16_t I_blk[3][16][16];   // 1,536 B (I0, I1, I2 row-major)
            __align__(16) uint16_t It_blk[3][16][16];  // 1,536 B (I0^T, I1^T, I2^T col-major)
        } inv;                                         // 7,872 B
        __align__(16) uint16_t w_tile[16][128];        // 4,096 B
        __align__(16) uint16_t u_tile[4][16][16];      // 2,048 B
    } u_work;                                          // 7,872 B
    __shared__ float s_g[16][17];                      // 1,088 B
    __shared__ float s_graw[16];                       //    64 B
    __shared__ float s_beta[48];                       //   192 B
    // Total LDS = 32,000 B (31.25 KB <= 32 KB -> 2 WGs/CU!)

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float dt_b      = dt_bias[h];

    // Step 1: Load & L2-normalize K (48x128), Q (16x128), g[0..15], beta[0..47]
    for (int i = wid; i < 48; i += 4) {
        const int t = t0 + (i / 3);
        const int u = i % 3;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < sub_T) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * 3 + u) * H + h)
                : ((((int64_t)t * H + h) * 3) + u);
            kv = d_gdp_wy_norm4(k + kh_idx * 128, lane);
            if (lane == 0) {
                s_beta[i] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
                if (u == 0) {
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_b;
                    s_graw[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                }
            }
        } else if (lane == 0) {
            s_beta[i] = 0.0f;
            if (u == 0) s_graw[i / 3] = 1.0f;
        }
        *reinterpret_cast<uint2*>(&u_kq.kq.K[i][lane * 4]) = make_uint2(
            nc_f32x2_to_bf162_bits(kv.x, kv.y),
            nc_f32x2_to_bf162_bits(kv.z, kv.w));
    }
    const float q_scale = rsqrtf(128.0f);
    for (int t_loc = wid; t_loc < 16; t_loc += 4) {
        const int t = t0 + t_loc;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < sub_T) {
            qv = d_gdp_wy_norm4(q + ((int64_t)t * H + h) * 128, lane);
            qv.x *= q_scale; qv.y *= q_scale; qv.z *= q_scale; qv.w *= q_scale;
        }
        *reinterpret_cast<uint2*>(&u_kq.kq.Q[t_loc][lane * 4]) = make_uint2(
            nc_f32x2_to_bf162_bits(qv.x, qv.y),
            nc_f32x2_to_bf162_bits(qv.z, qv.w));
    }
    __syncthreads();

    if (tid < 16) {
        float f = 1.0f;
        for (int j = tid; j >= 0; --j) {
            s_g[tid][j + 1] = f;
            f *= s_graw[j];
        }
        s_g[tid][0] = f;
    }
    __syncthreads();

    if (tid == 0) dst.g_total = s_g[15][0];

    // Write Q_dec = G_from_start * Q_hat into dst.WQ[48..63][0..127] via coalesced uint4 stores
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q_idx = j * 128 + tid;
        const int t_loc = q_idx >> 4;
        const int col   = (q_idx & 15) * 8;
        const float gs  = s_g[t_loc][0];
        const uint4 qp  = *reinterpret_cast<const uint4*>(&u_kq.kq.Q[t_loc][col]);
        const float2 q0 = nc_bf162_to_f32x2_dev(qp.x);
        const float2 q1 = nc_bf162_to_f32x2_dev(qp.y);
        const float2 q2 = nc_bf162_to_f32x2_dev(qp.z);
        const float2 q3 = nc_bf162_to_f32x2_dev(qp.w);
        *reinterpret_cast<uint4*>(&dst.WQ[48 + t_loc][col]) = make_uint4(
            nc_f32x2_to_bf162_bits(q0.x * gs, q0.y * gs),
            nc_f32x2_to_bf162_bits(q1.x * gs, q1.y * gs),
            nc_f32x2_to_bf162_bits(q2.x * gs, q2.y * gs),
            nc_f32x2_to_bf162_bits(q3.x * gs, q3.y * gs));
    }

    // Step 2: WMMA Gram [K; Q] * K^T -> 3 FP32 diag blocks D[3][16][17], 3 BF16 off-diag A_off[3][16][16], R[16][48]
    {
        nc_f32x8 c0 = {0,0,0,0,0,0,0,0};
        nc_f32x8 c1 = {0,0,0,0,0,0,0,0};
        nc_f32x8 c2 = {0,0,0,0,0,0,0,0};
        const uint16_t* a_row = (wid < 3) ? &u_kq.kq.K[wid * 16 + lane_lo][0] : &u_kq.kq.Q[lane_lo][0];
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const nc_bf16x16 a  = nc_load_bf16x16_lds(a_row + ks);
            const nc_bf16x16 b0 = nc_load_bf16x16_lds(&u_kq.kq.K[lane_lo][ks]);
            const nc_bf16x16 b1 = nc_load_bf16x16_lds(&u_kq.kq.K[16 + lane_lo][ks]);
            const nc_bf16x16 b2 = nc_load_bf16x16_lds(&u_kq.kq.K[32 + lane_lo][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b2, c2);
        }
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl = 2 * i + lane_hi;
                u_work.inv.dp.D[0][rl][lane_lo] = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (s_beta[rl] * c0[i] * s_g[rl / 3][lane_lo / 3 + 1]) : 0.0f);
            }
        } else if (wid == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl  = 2 * i + lane_hi;
                const int row = 16 + rl;
                const int tr  = row / 3;
                const float br = s_beta[row];
                u_work.inv.A_off[0][rl][lane_lo] = nc_f32_to_bf16_bits(br * c0[i] * s_g[tr][lane_lo / 3 + 1]);
                u_work.inv.dp.D[1][rl][lane_lo]  = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (br * c1[i] * s_g[tr][(16 + lane_lo) / 3 + 1]) : 0.0f);
            }
        } else if (wid == 2) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl  = 2 * i + lane_hi;
                const int row = 32 + rl;
                const int tr  = row / 3;
                const float br = s_beta[row];
                u_work.inv.A_off[1][rl][lane_lo] = nc_f32_to_bf16_bits(br * c0[i] * s_g[tr][lane_lo / 3 + 1]);
                u_work.inv.A_off[2][rl][lane_lo] = nc_f32_to_bf16_bits(br * c1[i] * s_g[tr][(16 + lane_lo) / 3 + 1]);
                u_work.inv.dp.D[2][rl][lane_lo]  = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (br * c2[i] * s_g[tr][(32 + lane_lo) / 3 + 1]) : 0.0f);
            }
        } else {
            const int col0 = lane_lo;
            const int col1 = 16 + lane_lo;
            const int col2 = 32 + lane_lo;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tl = 2 * i + lane_hi;
                u_tbf.R[tl][col0] = ((col0 / 3) <= tl) ? nc_f32_to_bf16_bits(s_g[tl][col0 / 3 + 1] * c0[i]) : 0u;
                u_tbf.R[tl][col1] = ((col1 / 3) <= tl) ? nc_f32_to_bf16_bits(s_g[tl][col1 / 3 + 1] * c1[i]) : 0u;
                u_tbf.R[tl][col2] = ((col2 / 3) <= tl) ? nc_f32_to_bf16_bits(s_g[tl][col2 / 3 + 1] * c2[i]) : 0u;
            }
        }
    }
    __syncthreads();

    // Flush u_tbf.R[16][48] -> dst.R_out[16][48] (coalesced uint4 stores), freeing u_tbf for Tbf!
    if (tid < 96) {
        const int rr = tid / 6;
        const int cc = (tid % 6) * 8;
        *reinterpret_cast<uint4*>(&dst.R_out[rr][cc]) = *reinterpret_cast<const uint4*>(&u_tbf.R[rr][cc]);
    }

    // Transpose K[48][128] once: emit coalesced dst.K_dec_t[3][128][16] + build LDS u_kq.Kt[128][56] for Step 4!
    {
        uint32_t k_neg[24];
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            uint32_t k_dec[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k0 = kb * 16 + j * 2;
                const int k1 = k0 + 1;
                const float f0 = nc_bf16_bits_to_f32(u_kq.kq.K[k0][tid]);
                const float f1 = nc_bf16_bits_to_f32(u_kq.kq.K[k1][tid]);
                k_dec[j]          = nc_f32x2_to_bf162_bits(f0 * s_g[15][k0 / 3 + 1], f1 * s_g[15][k1 / 3 + 1]);
                k_neg[kb * 8 + j] = nc_f32x2_to_bf162_bits(f0 * (-s_g[k0 / 3][0]),   f1 * (-s_g[k1 / 3][0]));
            }
            *reinterpret_cast<uint4*>(&dst.K_dec_t[kb][tid][0]) = make_uint4(k_dec[0], k_dec[1], k_dec[2], k_dec[3]);
            *reinterpret_cast<uint4*>(&dst.K_dec_t[kb][tid][8]) = make_uint4(k_dec[4], k_dec[5], k_dec[6], k_dec[7]);
        }
        __syncthreads();
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            *reinterpret_cast<uint4*>(&u_kq.Kt[tid][kb * 16])     = make_uint4(k_neg[kb * 8 + 0], k_neg[kb * 8 + 1], k_neg[kb * 8 + 2], k_neg[kb * 8 + 3]);
            *reinterpret_cast<uint4*>(&u_kq.Kt[tid][kb * 16 + 8]) = make_uint4(k_neg[kb * 8 + 4], k_neg[kb * 8 + 5], k_neg[kb * 8 + 6], k_neg[kb * 8 + 7]);
        }
    }
    __syncthreads();

    // Step 3: Fast 3x3 Block Inverse of 48x48 unit-LT matrix (3 barriers total, zero 48x48 scalar unroll!):
    //   3a) wid 0..2 invert diagonal 16x16 blocks D0, D1, D2 in exact FP32 registers (0 barriers!);
    //       wid 3 zeroes the 3 strictly-upper 16x16 blocks of Tbf in parallel!
    if (wid < 3) {
        if (lane < 16) {
            float inv[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) inv[r] = (r == lane) ? 1.0f : 0.0f;
            for (int r = 1; r < 16; ++r) {
                if (lane < r) {
                    float sum = 0.0f;
                    for (int kk = 0; kk < r; ++kk) {
                        sum = fmaf(u_work.inv.dp.D[wid][r][kk], inv[kk], sum);
                    }
                    inv[r] = -sum;
                }
            }
            const int base = wid * 16;
            const float bc = s_beta[base + lane];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint16_t b_raw = nc_f32_to_bf16_bits(inv[r]);
                u_work.inv.I_blk[wid][r][lane]   = b_raw;
                u_work.inv.It_blk[wid][lane][r]  = b_raw;
                u_tbf.Tbf[base + r][base + lane] = nc_f32_to_bf16_bits(inv[r] * bc);
            }
        }
    } else {
        // Zero upper blocks: [0..15][16..47] (64 uint4s) + [16..31][32..47] (32 uint4s) = 96 uint4s -> 3 per lane!
        const int r0 = lane >> 1;
        const int c0 = (lane & 1) * 8;
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[r0][16 + c0])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[r0][32 + c0])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[16 + r0][32 + c0]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    //   3b) WMMA off-diagonal blocks: L10 = -I1*A10*I0, L21 = -I2*A21*I1, L20 = -I2*(A20*I0 + A21*L10)
    nc_f32x8 p20 = {0,0,0,0,0,0,0,0};
    if (wid == 0) {
        nc_f32x8 p10 = {0,0,0,0,0,0,0,0};
        p10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.A_off[0][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.It_blk[0][lane_lo][0]), p10);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[0][lane_lo][2 * i + lane_hi] = nc_f32_to_bf16_bits(p10[i]);
    } else if (wid == 1) {
        nc_f32x8 p21 = {0,0,0,0,0,0,0,0};
        p21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.A_off[2][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.It_blk[1][lane_lo][0]), p21);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[1][lane_lo][2 * i + lane_hi] = nc_f32_to_bf16_bits(p21[i]);
    } else if (wid == 2) {
        p20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.A_off[1][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.It_blk[0][lane_lo][0]), p20);
    }
    __syncthreads();

    if (wid == 0) {
        nc_f32x8 l10 = {0,0,0,0,0,0,0,0};
        l10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.I_blk[1][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.dp.P_t[0][lane_lo][0]), l10);
        const float bc = -s_beta[lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rl = 2 * i + lane_hi;
            u_work.inv.dp.P_t[2][lane_lo][rl] = nc_f32_to_bf16_bits(-l10[i]);
            u_tbf.Tbf[16 + rl][lane_lo]       = nc_f32_to_bf16_bits(l10[i] * bc);
        }
    } else if (wid == 1) {
        nc_f32x8 l21 = {0,0,0,0,0,0,0,0};
        l21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.I_blk[2][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.dp.P_t[1][lane_lo][0]), l21);
        const float bc = -s_beta[16 + lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_tbf.Tbf[32 + 2 * i + lane_hi][16 + lane_lo] = nc_f32_to_bf16_bits(l21[i] * bc);
        }
    }
    __syncthreads();

    if (wid == 2) {
        p20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.A_off[2][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.dp.P_t[2][lane_lo][0]), p20);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[0][lane_lo][2 * i + lane_hi] = nc_f32_to_bf16_bits(p20[i]);
        __syncwarp();
        nc_f32x8 l20 = {0,0,0,0,0,0,0,0};
        l20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            nc_load_bf16x16_lds(&u_work.inv.I_blk[2][lane_lo][0]),
            nc_load_bf16x16_lds(&u_work.inv.dp.P_t[0][lane_lo][0]), l20);
        const float bc = -s_beta[lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_tbf.Tbf[32 + 2 * i + lane_hi][lane_lo] = nc_f32_to_bf16_bits(l20[i] * bc);
        }
    }
    __syncthreads();

    // Step 4: WMMA W = T_beta * (-G_from_start * K) -> coalesced uint4 stores into dst.WQ[0..47][0..127]
    {
        const int n0 = wid * 32;
        for (int mb = 0; mb < 3; ++mb) {
            const int m0 = mb * 16;
            nc_f32x8 w0 = {0,0,0,0,0,0,0,0};
            nc_f32x8 w1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const int k0 = kb * 16;
                const nc_bf16x16 a  = nc_load_bf16x16_lds(&u_tbf.Tbf[m0 + lane_lo][k0]);
                const nc_bf16x16 b0 = nc_load_bf16x16_lds(&u_kq.Kt[n0 + lane_lo][k0]);
                const nc_bf16x16 b1 = nc_load_bf16x16_lds(&u_kq.Kt[n0 + 16 + lane_lo][k0]);
                w0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, w0);
                w1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, w1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + lane_hi;
                u_work.w_tile[r_loc][n0 + lane_lo]      = nc_f32_to_bf16_bits(w0[i]);
                u_work.w_tile[r_loc][n0 + 16 + lane_lo] = nc_f32_to_bf16_bits(w1[i]);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx   = j * 128 + tid;
                const int r_loc = idx >> 4;
                const int col   = (idx & 15) * 8;
                *reinterpret_cast<uint4*>(&dst.WQ[m0 + r_loc][col]) =
                    *reinterpret_cast<const uint4*>(&u_work.w_tile[r_loc][col]);
            }
            __syncthreads();
        }
    }

    // Step 5: Vectorized uint4 load of V[48][64] transposed into u_kq.Vt[64][56], then WMMA U_t[4][48][16]
    {
        const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int q_idx = j * 128 + tid; // 0..383
            const int i     = q_idx >> 3;    // 0..47
            const int dv0   = (q_idx & 7) * 8;
            const int t     = t0 + (i / 3);
            const int u     = i % 3;
            uint4 vp = make_uint4(0u, 0u, 0u, 0u);
            if (t < sub_T) {
                const int64_t kh_idx = hh_outer
                    ? (((int64_t)t * 3 + u) * H + h)
                    : ((((int64_t)t * H + h) * 3) + u);
                vp = __ldg(reinterpret_cast<const uint4*>(v_u16 + kh_idx * 64 + dv0));
            }
            u_kq.Vt[dv0 + 0][i] = (uint16_t)(vp.x & 0xFFFFu);
            u_kq.Vt[dv0 + 1][i] = (uint16_t)(vp.x >> 16);
            u_kq.Vt[dv0 + 2][i] = (uint16_t)(vp.y & 0xFFFFu);
            u_kq.Vt[dv0 + 3][i] = (uint16_t)(vp.y >> 16);
            u_kq.Vt[dv0 + 4][i] = (uint16_t)(vp.z & 0xFFFFu);
            u_kq.Vt[dv0 + 5][i] = (uint16_t)(vp.z >> 16);
            u_kq.Vt[dv0 + 6][i] = (uint16_t)(vp.w & 0xFFFFu);
            u_kq.Vt[dv0 + 7][i] = (uint16_t)(vp.w >> 16);
        }
    }
    __syncthreads();

    {
        const int dv0 = wid * 16;
        for (int mb = 0; mb < 3; ++mb) {
            const int m0 = mb * 16;
            nc_f32x8 u0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const int k0 = kb * 16;
                const nc_bf16x16 a = nc_load_bf16x16_lds(&u_tbf.Tbf[m0 + lane_lo][k0]);
                const nc_bf16x16 b = nc_load_bf16x16_lds(&u_kq.Vt[dv0 + lane_lo][k0]);
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, u0);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + lane_hi;
                u_work.u_tile[wid][r_loc][lane_lo] = nc_f32_to_bf16_bits(u0[i]);
            }
            __syncthreads();
            const int dvb = tid >> 5;
            const int rem = tid & 31;
            const int rl  = rem >> 1;
            const int cl  = (rem & 1) * 8;
            *reinterpret_cast<uint4*>(&dst.U_t[dvb][m0 + rl][cl]) =
                *reinterpret_cast<const uint4*>(&u_work.u_tile[dvb][rl][cl]);
            __syncthreads();
        }
    }
#else
    (void)q; (void)k; (void)v; (void)decay_raw; (void)beta_raw;
    (void)A_log; (void)dt_bias; (void)chunks; (void)sub_T; (void)n_chunks; (void)H;
    (void)decay_lower_bound; (void)neg_exp_a_prebaked; (void)hh_outer;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gdp_wmma_wy_scan(
    const GdpWmmaChunk* __restrict__ chunks,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int sub_T, int n_chunks, int H) {
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
    const int h       = blockIdx.x;
    const int dv_blk  = blockIdx.y;
    const int dv0     = dv_blk * 16;
    const int tid     = threadIdx.x;   // 0..255
    const int wid     = tid >> 5;      // 0..7 -> dk = wid*16 + 0..15
    const int wid_m   = wid & 3;       // 0..2 = W tiles, 3 = Q_dec
    const int wid_k   = wid >> 2;      // 0 = ks 0..63, 1 = ks 64..127
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ __align__(16) uint16_t s_Sbf[16][136];    //  4,352 B
    __shared__ __align__(16) uint16_t s_WQ[64][136];     // 17,408 B
    __shared__ __align__(16) uint16_t s_Ueff_t[16][56];  //  1,792 B
    __shared__ __align__(16) uint16_t s_R_out[16][56];   //  1,792 B
    __shared__ __align__(16) uint16_t s_U_loc[48][16];   //  1,536 B
    __shared__ float                  s_part[4][16][16]; //  4,096 B  -> Total 30,976 B (<32 KB)

    float* st_head = ssm_state + (int64_t)h * 64 * 128;
    nc_f32x8 s0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dv = dv0 + 2 * i + lane_hi;
        s0[i] = st_head[(int64_t)dv * 128 + wid * 16 + lane_lo];
    }

    const GdpWmmaChunk* h_chunks = chunks + (size_t)h * (size_t)n_chunks;

    // Prologue: coalesced uint4 prefetch of chunk 0's WQ (16 KB), U_t[dv_blk] (1.5 KB), R_out (1.5 KB)
    uint4 pf_wq[4];
    uint4 pf_ur = make_uint4(0u, 0u, 0u, 0u);
    {
        const GdpWmmaChunk& c0 = h_chunks[0];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q_idx = j * 256 + tid;
            pf_wq[j] = __ldg(reinterpret_cast<const uint4*>(&c0.WQ[q_idx >> 4][(q_idx & 15) * 8]));
        }
        if (tid < 96) {
            pf_ur = __ldg(reinterpret_cast<const uint4*>(&c0.U_t[dv_blk][tid >> 1][(tid & 1) * 8]));
        } else if (tid < 192) {
            const int rt = tid - 96;
            pf_ur = __ldg(reinterpret_cast<const uint4*>(&c0.R_out[rt / 6][(rt % 6) * 8]));
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const GdpWmmaChunk& ch = h_chunks[c];
        // Materialize s_Sbf + prefetched WQ, U_loc, R_out into LDS
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_Sbf[2 * i + lane_hi][wid * 16 + lane_lo] = nc_f32_to_bf16_bits(s0[i]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q_idx = j * 256 + tid;
            *reinterpret_cast<uint4*>(&s_WQ[q_idx >> 4][(q_idx & 15) * 8]) = pf_wq[j];
        }
        if (tid < 96) {
            *reinterpret_cast<uint4*>(&s_U_loc[tid >> 1][(tid & 1) * 8]) = pf_ur;
        } else if (tid < 192) {
            const int rt = tid - 96;
            *reinterpret_cast<uint4*>(&s_R_out[rt / 6][(rt % 6) * 8]) = pf_ur;
        }
        __syncthreads();

        // Phase A: Split-K WMMA (only 4 WMMAs/wave, 100% from LDS!)
        nc_f32x8 acc = {0,0,0,0,0,0,0,0};
        const int k_start = wid_k * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const nc_bf16x16 a = nc_load_bf16x16_lds(&s_WQ[wid_m * 16 + lane_lo][k_start + ks]);
            const nc_bf16x16 b = nc_load_bf16x16_lds(&s_Sbf[lane_lo][k_start + ks]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
        if (wid_k == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_part[wid_m][2 * i + lane_hi][lane_lo] = acc[i];
            }
        }
        // Issue coalesced global prefetch for next chunk c+1 right here so it overlaps with Phase B!
        if (c + 1 < n_chunks) {
            const GdpWmmaChunk& cn = h_chunks[c + 1];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q_idx = j * 256 + tid;
                pf_wq[j] = __ldg(reinterpret_cast<const uint4*>(&cn.WQ[q_idx >> 4][(q_idx & 15) * 8]));
            }
            if (tid < 96) {
                pf_ur = __ldg(reinterpret_cast<const uint4*>(&cn.U_t[dv_blk][tid >> 1][(tid & 1) * 8]));
            } else if (tid < 192) {
                const int rt = tid - 96;
                pf_ur = __ldg(reinterpret_cast<const uint4*>(&cn.R_out[rt / 6][(rt % 6) * 8]));
            }
        }
        __syncthreads();

        // Combine Split-K partials on wid_k == 0 -> s_Ueff_t (wid_m < 3) or Y_state in acc (wid_m == 3)
        if (wid_k == 0) {
            if (wid_m < 3) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = 2 * i + lane_hi;
                    const int r     = wid_m * 16 + r_loc;
                    const float tot = acc[i] + s_part[wid_m][r_loc][lane_lo]
                                    + nc_bf16_bits_to_f32(s_U_loc[r][lane_lo]);
                    s_Ueff_t[lane_lo][r] = nc_f32_to_bf16_bits(tot);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] += s_part[3][2 * i + lane_hi][lane_lo];
                }
            }
        }
        __syncthreads();

        // Phase B: wid == 3 completes Y = Y_state + R_out * U_eff -> out; ALL 8 waves update FP32 s0 (3 WMMAs/wave!)
        if (wid == 3) {
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const nc_bf16x16 ra = nc_load_bf16x16_lds(&s_R_out[lane_lo][kb * 16]);
                const nc_bf16x16 ub = nc_load_bf16x16_lds(&s_Ueff_t[lane_lo][kb * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra, ub, acc);
            }
            const int t0 = c * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = t0 + 2 * i + lane_hi;
                if (t < sub_T) {
                    out[((int64_t)t * H + h) * 64 + dv0 + lane_lo] = nc_f32_to_bf16_dev(acc[i]);
                }
            }
        }

        const float gt = ch.g_total;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s0[i] *= gt;
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            const nc_bf16x16 ut = nc_load_bf16x16_lds(&s_Ueff_t[lane_lo][kb * 16]);
            const nc_bf16x16 k0 = nc_load_bf16x16_gmem(&ch.K_dec_t[kb][wid * 16 + lane_lo][0]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ut, k0, s0);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dv = dv0 + 2 * i + lane_hi;
        st_head[(int64_t)dv * 128 + wid * 16 + lane_lo] = s0[i];
    }
#else
    (void)chunks; (void)ssm_state; (void)out; (void)sub_T; (void)n_chunks; (void)H;
#endif
}

size_t nc_gdp_wmma_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 15) / 16;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWmmaChunk);
}

bool nc_gdp_wmma_wy_prefill(void* workspace, size_t workspace_bytes,
                            const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                            const float* A_log, const float* dt_bias,
                            float* ssm_state, __nv_bfloat16* out,
                            int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                            bool neg_exp_a_prebaked, bool hh_outer) {
#if defined(STRATA_USE_HIP)
    if (!workspace || T <= 0 || n_heads <= 0 || !current_hip_has_gfx11_wmma()) return false;
    const size_t per_chunk_set = (size_t)n_heads * sizeof(GdpWmmaChunk);
    const int cap_chunks = (int)(workspace_bytes / per_chunk_set);
    if (cap_chunks < 1) return false;
    static const int max_slice_chunks = []() {
        const char* s = std::getenv("STRATA_NC_GDP_WMMA_SUBT");
        if (!s || !s[0]) return 32; // 32 chunks = 512 tokens (~28 MiB in 96MB L3, 4 launch pairs per 2K!)
        const int tok = std::atoi(s);
        return std::clamp((tok + 15) / 16, 2, 128);
    }();
    static const bool prof_split = []() {
        const char* s = std::getenv("STRATA_NC_GDP_WMMA_PROF");
        return s && s[0] == '1';
    }();
    const int max_sub_T = std::min(cap_chunks, max_slice_chunks) * 16;
    GdpWmmaChunk* chunks = static_cast<GdpWmmaChunk*>(workspace);

    float acc_prep = 0.0f, acc_scan = 0.0f;
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_split) {
        (void)cudaEventCreate(&e0); (void)cudaEventCreate(&e1); (void)cudaEventCreate(&e2);
    }
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int nc = (sub_T + 15) / 16;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub       = out + (int64_t)t_off * n_heads * 64;

        if (prof_split) (void)cudaEventRecord(e0, stream);
        k_gdp_wmma_wy_prep<<<dim3(nc, n_heads), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, chunks,
            sub_T, nc, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        if (prof_split) (void)cudaEventRecord(e1, stream);
        k_gdp_wmma_wy_scan<<<dim3(n_heads, 4), 256, 0, stream>>>(
            chunks, ssm_state, o_sub, sub_T, nc, n_heads);
        if (prof_split) {
            (void)cudaEventRecord(e2, stream);
            (void)cudaEventSynchronize(e2);
            float pms = 0.0f, sms = 0.0f;
            (void)cudaEventElapsedTime(&pms, e0, e1);
            (void)cudaEventElapsedTime(&sms, e1, e2);
            acc_prep += pms; acc_scan += sms;
        }
    }
    if (prof_split) {
        static int printed = 0;
        if (T >= 2048 && printed < 3) {
            std::fprintf(stderr, "[WMMA_WY_PROF] T=%d H=%d sub_T=%d: prep=%.3f ms scan=%.3f ms sum=%.3f ms\n",
                         T, n_heads, max_sub_T, acc_prep, acc_scan, acc_prep + acc_scan);
            printed++;
        }
        (void)cudaEventDestroy(e0); (void)cudaEventDestroy(e1); (void)cudaEventDestroy(e2);
    }
    return true;
#else
    (void)workspace; (void)workspace_bytes; (void)q; (void)k; (void)v;
    (void)decay_raw; (void)beta_raw; (void)A_log; (void)dt_bias;
    (void)ssm_state; (void)out; (void)T; (void)n_heads;
    (void)decay_lower_bound; (void)stream; (void)neg_exp_a_prebaked; (void)hh_outer;
    return false;
#endif
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf(dv == 64 ? fmaf(s_w[0] + s_w[1], 1.0f / 64.0f, eps) : ((s_w[0] + s_w[1]) / (float)dv + eps));
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (head_v_dim & 31) == 0);
    k_gdp_o_norm_gated<<<T * n_heads, head_v_dim, 0, stream>>>(
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// Single-launch fused decode GDP (dk=128, dv=64, n_hh=3, T<=8):
// Fuses conv1d+SiLU(Q,K,V) + 3xHH Wave32 recurrence + gated RMSNorm + Q8_1 epilogue into 1 kernel.
// 512 threads (16 warps) per head: 128 Q + 384 K conv channels = 512 threads exact, 192 V conv channels,
// 16 warps x 4 dv rows = 64 dv rows in registers (zero spills, ~3 KiB LDS), bit-exact with unfused path.
__global__ void __launch_bounds__(512, 2) k_gdp_decode_fused_w32(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ onorm_out,
    int T, int H, float decay_lower_bound, float eps,
    __nv_bfloat16* __restrict__ q_hist,
    __nv_bfloat16* __restrict__ k_hist,
    __nv_bfloat16* __restrict__ v_hist,
    float* __restrict__ ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer, bool skip_last_hist,
    uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {

    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;        // 0..511
    const int wid  = tid >> 5;           // 0..15 -> 4 dv rows/warp
    const int lane = tid & 31;           // 0..31 -> 4 dk cols/lane
    const int dv_base = wid * 4;

    __shared__ alignas(16) float s_q[128];
    __shared__ alignas(16) float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_o[64];
    __shared__ float s_w[2];

    // Setup Q/K conv1d channel owned by this thread (tid 0..127 -> Q, tid 128..511 -> K)
    const __nv_bfloat16* in_qk;
    __nv_bfloat16* st_qk;
    const __nv_bfloat16* w_qk;
    __nv_bfloat16* hist_qk;
    int c_qk, C_qk;
    if (tid < 128) {
        in_qk = q_in; st_qk = q_st; w_qk = q_w; hist_qk = q_hist;
        c_qk = h * 128 + tid;
        C_qk = H * 128;
    } else {
        in_qk = k_in; st_qk = k_st; w_qk = k_w; hist_qk = k_hist;
        const int kk = tid - 128;
        const int hh_k = kk >> 7;
        const int dk_k = kk & 127;
        c_qk = hh_outer ? ((hh_k * H + h) * 128 + dk_k) : ((h * 3 + hh_k) * 128 + dk_k);
        C_qk = H * 384;
    }
    const __nv_bfloat16* qkw_p = w_qk + (int64_t)c_qk * 4;
    const float qw0 = nc_bf16_to_f32_dev(qkw_p[0]);
    const float qw1 = nc_bf16_to_f32_dev(qkw_p[1]);
    const float qw2 = nc_bf16_to_f32_dev(qkw_p[2]);
    const float qw3 = nc_bf16_to_f32_dev(qkw_p[3]);
    __nv_bfloat16* qks_p = st_qk + (int64_t)c_qk * 3;
    float qs0 = nc_bf16_to_f32_dev(qks_p[0]);
    float qs1 = nc_bf16_to_f32_dev(qks_p[1]);
    float qs2 = nc_bf16_to_f32_dev(qks_p[2]);

    // Setup V conv1d channel owned by threads 0..191
    int c_v = 0;
    const int C_v = H * 192;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    __nv_bfloat16* vs_p = nullptr;
    if (tid < 192) {
        const int hh_v = tid >> 6;
        const int dv_v = tid & 63;
        c_v = hh_outer ? ((hh_v * H + h) * 64 + dv_v) : ((h * 3 + hh_v) * 64 + dv_v);
        const __nv_bfloat16* vw_p = v_w + (int64_t)c_v * 4;
        vw0 = nc_bf16_to_f32_dev(vw_p[0]);
        vw1 = nc_bf16_to_f32_dev(vw_p[1]);
        vw2 = nc_bf16_to_f32_dev(vw_p[2]);
        vw3 = nc_bf16_to_f32_dev(vw_p[3]);
        vs_p = v_st + (int64_t)c_v * 3;
        vs0 = nc_bf16_to_f32_dev(vs_p[0]);
        vs1 = nc_bf16_to_f32_dev(vs_p[1]);
        vs2 = nc_bf16_to_f32_dev(vs_p[2]);
    }

    // Load 4 dv rows x 4 dk cols of SSM state into registers
    float4* head_state_v4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * 64 * 128);
    float4 s0 = head_state_v4[(int64_t)(dv_base + 0) * 32 + lane];
    float4 s1 = head_state_v4[(int64_t)(dv_base + 1) * 32 + lane];
    float4 s2 = head_state_v4[(int64_t)(dv_base + 2) * 32 + lane];
    float4 s3 = head_state_v4[(int64_t)(dv_base + 3) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        // 1. Q/K + V conv1d + SiLU -> BF16-rounded into LDS
        {
            const float x = nc_bf16_to_f32_dev(in_qk[(int64_t)t * C_qk + c_qk]);
            const float y = fmaf(qs0, qw0, fmaf(qs1, qw1, fmaf(qs2, qw2, x * qw3)));
            const float o = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(d_silu(y)));
            if (tid < 128) s_q[tid] = o;
            else           s_k[(tid - 128) >> 7][(tid - 128) & 127] = o;
            qs0 = qs1; qs1 = qs2; qs2 = x;
            if (hist_qk != nullptr) {
                __nv_bfloat16* ht = hist_qk + ((int64_t)t * C_qk + c_qk) * 3;
                ht[0] = nc_f32_to_bf16_dev(qs0);
                ht[1] = nc_f32_to_bf16_dev(qs1);
                ht[2] = nc_f32_to_bf16_dev(qs2);
            }
        }
        if (tid < 192) {
            const float x = nc_bf16_to_f32_dev(v_in[(int64_t)t * C_v + c_v]);
            const float y = fmaf(vs0, vw0, fmaf(vs1, vw1, fmaf(vs2, vw2, x * vw3)));
            s_v[tid >> 6][tid & 63] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(d_silu(y)));
            vs0 = vs1; vs1 = vs2; vs2 = x;
            if (v_hist != nullptr) {
                __nv_bfloat16* ht = v_hist + ((int64_t)t * C_v + c_v) * 3;
                ht[0] = nc_f32_to_bf16_dev(vs0);
                ht[1] = nc_f32_to_bf16_dev(vs1);
                ht[2] = nc_f32_to_bf16_dev(vs2);
            }
        }
        __syncthreads();

        // 2. Wave32 3xHH GDP recurrence (all 16 warps in parallel, zero inner barriers)
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;
        s2.x *= decay_f; s2.y *= decay_f; s2.z *= decay_f; s2.w *= decay_f;
        s3.x *= decay_f; s3.y *= decay_f; s3.z *= decay_f; s3.w *= decay_f;

        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * 3 + hh) * H + h)
                : ((((int64_t)t * H + h) * 3) + hh);
            const float4 kv = reinterpret_cast<const float4*>(s_k[hh])[lane];
            const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float inv_kn = rsqrtf(ksq + 1e-6f);
            const float4 kh = make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);

            const float mem0 = warp_reduce_sum(s0.x * kh.x + s0.y * kh.y + s0.z * kh.z + s0.w * kh.w);
            const float mem1 = warp_reduce_sum(s1.x * kh.x + s1.y * kh.y + s1.z * kh.z + s1.w * kh.w);
            const float mem2 = warp_reduce_sum(s2.x * kh.x + s2.y * kh.y + s2.z * kh.z + s2.w * kh.w);
            const float mem3 = warp_reduce_sum(s3.x * kh.x + s3.y * kh.y + s3.z * kh.z + s3.w * kh.w);

            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float del0 = (s_v[hh][dv_base + 0] - mem0) * beta_f;
            const float del1 = (s_v[hh][dv_base + 1] - mem1) * beta_f;
            const float del2 = (s_v[hh][dv_base + 2] - mem2) * beta_f;
            const float del3 = (s_v[hh][dv_base + 3] - mem3) * beta_f;
            s0.x = fmaf(del0, kh.x, s0.x); s0.y = fmaf(del0, kh.y, s0.y);
            s0.z = fmaf(del0, kh.z, s0.z); s0.w = fmaf(del0, kh.w, s0.w);
            s1.x = fmaf(del1, kh.x, s1.x); s1.y = fmaf(del1, kh.y, s1.y);
            s1.z = fmaf(del1, kh.z, s1.z); s1.w = fmaf(del1, kh.w, s1.w);
            s2.x = fmaf(del2, kh.x, s2.x); s2.y = fmaf(del2, kh.y, s2.y);
            s2.z = fmaf(del2, kh.z, s2.z); s2.w = fmaf(del2, kh.w, s2.w);
            s3.x = fmaf(del3, kh.x, s3.x); s3.y = fmaf(del3, kh.y, s3.y);
            s3.z = fmaf(del3, kh.z, s3.z); s3.w = fmaf(del3, kh.w, s3.w);
        }

        const float4 qv = reinterpret_cast<const float4*>(s_q)[lane];
        const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float inv_qn = rsqrtf(qsq + 1e-6f) * q_scale;
        const float4 qh = make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);

        const float o0 = warp_reduce_sum(s0.x * qh.x + s0.y * qh.y + s0.z * qh.z + s0.w * qh.w);
        const float o1 = warp_reduce_sum(s1.x * qh.x + s1.y * qh.y + s1.z * qh.z + s1.w * qh.w);
        const float o2 = warp_reduce_sum(s2.x * qh.x + s2.y * qh.y + s2.z * qh.z + s2.w * qh.w);
        const float o3 = warp_reduce_sum(s3.x * qh.x + s3.y * qh.y + s3.z * qh.z + s3.w * qh.w);
        if (lane == 0) {
            s_o[dv_base + 0] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o0));
            s_o[dv_base + 1] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o1));
            s_o[dv_base + 2] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o2));
            s_o[dv_base + 3] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o3));
        }
        if (ssm_hist != nullptr && !(skip_last_hist && t + 1 == T)) {
            float4* hist_v4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * 64 * 128);
            hist_v4[(int64_t)(dv_base + 0) * 32 + lane] = s0;
            hist_v4[(int64_t)(dv_base + 1) * 32 + lane] = s1;
            hist_v4[(int64_t)(dv_base + 2) * 32 + lane] = s2;
            hist_v4[(int64_t)(dv_base + 3) * 32 + lane] = s3;
        }
        __syncthreads();

        // 3. Fused gated RMSNorm + Q8_1 epilogue (warps 0..1 = 64 dv dims)
        float g = 0.0f;
        if (tid < 64) {
            const int64_t idx = ((int64_t)t * H + h) * 64 + tid;
            g = s_o[tid] * d_silu(nc_bf16_to_f32_dev(gate_in[idx]));
            const float sq = warp_reduce_sum(g * g);
            if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + eps);
            const float wt = nc_bf16_to_f32_dev(o_norm_w[(int64_t)h * 64 + tid]);
            const __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
            onorm_out[((int64_t)t * H + h) * 64 + tid] = ob;
            if (out_act_q8 != nullptr) {
                const int col = h * 64 + tid;
                d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                                      out_act_q8 + (size_t)t * cs, K_tot, dsz);
            }
        }
    }

    // Write back updated conv1d + SSM state once after all T steps
    qks_p[0] = nc_f32_to_bf16_dev(qs0);
    qks_p[1] = nc_f32_to_bf16_dev(qs1);
    qks_p[2] = nc_f32_to_bf16_dev(qs2);
    if (tid < 192) {
        vs_p[0] = nc_f32_to_bf16_dev(vs0);
        vs_p[1] = nc_f32_to_bf16_dev(vs1);
        vs_p[2] = nc_f32_to_bf16_dev(vs2);
    }
    head_state_v4[(int64_t)(dv_base + 0) * 32 + lane] = s0;
    head_state_v4[(int64_t)(dv_base + 1) * 32 + lane] = s1;
    head_state_v4[(int64_t)(dv_base + 2) * 32 + lane] = s2;
    head_state_v4[(int64_t)(dv_base + 3) * 32 + lane] = s3;
}

__global__ void __launch_bounds__(512, 2) k_gdp_decode_fused_batch_w32(
    const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    NcGdpBatchPtrs ptrs,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ onorm_out,
    int H, float decay_lower_bound, float eps,
    bool neg_exp_a_prebaked, bool hh_outer,
    uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {

    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int dv_base = wid * 4;

    __shared__ alignas(16) float s_q[128];
    __shared__ alignas(16) float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_o[64];
    __shared__ float s_w[2];

    // 1. Q/K + V conv1d + SiLU -> BF16-rounded into LDS, and write updated conv state directly
    {
        const __nv_bfloat16* in_qk;
        __nv_bfloat16* st_qk;
        const __nv_bfloat16* w_qk;
        int c_qk, C_qk;
        if (tid < 128) {
            in_qk = q_in; st_qk = ptrs.q_st[b]; w_qk = q_w;
            c_qk = h * 128 + tid;
            C_qk = H * 128;
        } else {
            in_qk = k_in; st_qk = ptrs.k_st[b]; w_qk = k_w;
            const int kk = tid - 128;
            const int hh_k = kk >> 7;
            const int dk_k = kk & 127;
            c_qk = hh_outer ? ((hh_k * H + h) * 128 + dk_k) : ((h * 3 + hh_k) * 128 + dk_k);
            C_qk = H * 384;
        }
        const __nv_bfloat16* wp = w_qk + (int64_t)c_qk * 4;
        __nv_bfloat16* sp = st_qk + (int64_t)c_qk * 3;
        const float s0c = nc_bf16_to_f32_dev(sp[0]);
        const float s1c = nc_bf16_to_f32_dev(sp[1]);
        const float s2c = nc_bf16_to_f32_dev(sp[2]);
        const float x   = nc_bf16_to_f32_dev(in_qk[(int64_t)b * C_qk + c_qk]);
        const float y   = fmaf(s0c, nc_bf16_to_f32_dev(wp[0]),
                          fmaf(s1c, nc_bf16_to_f32_dev(wp[1]),
                          fmaf(s2c, nc_bf16_to_f32_dev(wp[2]), x * nc_bf16_to_f32_dev(wp[3]))));
        const float o = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(d_silu(y)));
        if (tid < 128) s_q[tid] = o;
        else           s_k[(tid - 128) >> 7][(tid - 128) & 127] = o;
        sp[0] = nc_f32_to_bf16_dev(s1c);
        sp[1] = nc_f32_to_bf16_dev(s2c);
        sp[2] = nc_f32_to_bf16_dev(x);
    }
    if (tid < 192) {
        const int hh_v = tid >> 6;
        const int dv_v = tid & 63;
        const int c_v  = hh_outer ? ((hh_v * H + h) * 64 + dv_v) : ((h * 3 + hh_v) * 64 + dv_v);
        const int C_v  = H * 192;
        const __nv_bfloat16* wp = v_w + (int64_t)c_v * 4;
        __nv_bfloat16* sp = ptrs.v_st[b] + (int64_t)c_v * 3;
        const float s0c = nc_bf16_to_f32_dev(sp[0]);
        const float s1c = nc_bf16_to_f32_dev(sp[1]);
        const float s2c = nc_bf16_to_f32_dev(sp[2]);
        const float x   = nc_bf16_to_f32_dev(v_in[(int64_t)b * C_v + c_v]);
        const float y   = fmaf(s0c, nc_bf16_to_f32_dev(wp[0]),
                          fmaf(s1c, nc_bf16_to_f32_dev(wp[1]),
                          fmaf(s2c, nc_bf16_to_f32_dev(wp[2]), x * nc_bf16_to_f32_dev(wp[3]))));
        s_v[hh_v][dv_v] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(d_silu(y)));
        sp[0] = nc_f32_to_bf16_dev(s1c);
        sp[1] = nc_f32_to_bf16_dev(s2c);
        sp[2] = nc_f32_to_bf16_dev(x);
    }
    __syncthreads();

    // 2. Wave32 3xHH GDP recurrence for slot b
    float4* head_state_v4 = reinterpret_cast<float4*>(ptrs.ssm[b] + (int64_t)h * 64 * 128);
    float4 s0 = head_state_v4[(int64_t)(dv_base + 0) * 32 + lane];
    float4 s1 = head_state_v4[(int64_t)(dv_base + 1) * 32 + lane];
    float4 s2 = head_state_v4[(int64_t)(dv_base + 2) * 32 + lane];
    float4 s3 = head_state_v4[(int64_t)(dv_base + 3) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float d_in      = nc_bf16_to_f32_dev(decay_raw[(int64_t)b * H + h]) + dt_bias[h];
    const float decay_f   = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
    s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
    s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;
    s2.x *= decay_f; s2.y *= decay_f; s2.z *= decay_f; s2.w *= decay_f;
    s3.x *= decay_f; s3.y *= decay_f; s3.z *= decay_f; s3.w *= decay_f;

    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)b * 3 + hh) * H + h)
            : ((((int64_t)b * H + h) * 3) + hh);
        const float4 kv = reinterpret_cast<const float4*>(s_k[hh])[lane];
        const float ksq = warp_reduce_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float inv_kn = rsqrtf(ksq + 1e-6f);
        const float4 kh = make_float4(kv.x * inv_kn, kv.y * inv_kn, kv.z * inv_kn, kv.w * inv_kn);

        const float mem0 = warp_reduce_sum(s0.x * kh.x + s0.y * kh.y + s0.z * kh.z + s0.w * kh.w);
        const float mem1 = warp_reduce_sum(s1.x * kh.x + s1.y * kh.y + s1.z * kh.z + s1.w * kh.w);
        const float mem2 = warp_reduce_sum(s2.x * kh.x + s2.y * kh.y + s2.z * kh.z + s2.w * kh.w);
        const float mem3 = warp_reduce_sum(s3.x * kh.x + s3.y * kh.y + s3.z * kh.z + s3.w * kh.w);

        const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        const float del0 = (s_v[hh][dv_base + 0] - mem0) * beta_f;
        const float del1 = (s_v[hh][dv_base + 1] - mem1) * beta_f;
        const float del2 = (s_v[hh][dv_base + 2] - mem2) * beta_f;
        const float del3 = (s_v[hh][dv_base + 3] - mem3) * beta_f;
        s0.x = fmaf(del0, kh.x, s0.x); s0.y = fmaf(del0, kh.y, s0.y);
        s0.z = fmaf(del0, kh.z, s0.z); s0.w = fmaf(del0, kh.w, s0.w);
        s1.x = fmaf(del1, kh.x, s1.x); s1.y = fmaf(del1, kh.y, s1.y);
        s1.z = fmaf(del1, kh.z, s1.z); s1.w = fmaf(del1, kh.w, s1.w);
        s2.x = fmaf(del2, kh.x, s2.x); s2.y = fmaf(del2, kh.y, s2.y);
        s2.z = fmaf(del2, kh.z, s2.z); s2.w = fmaf(del2, kh.w, s2.w);
        s3.x = fmaf(del3, kh.x, s3.x); s3.y = fmaf(del3, kh.y, s3.y);
        s3.z = fmaf(del3, kh.z, s3.z); s3.w = fmaf(del3, kh.w, s3.w);
    }

    const float4 qv = reinterpret_cast<const float4*>(s_q)[lane];
    const float qsq = warp_reduce_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float inv_qn = rsqrtf(qsq + 1e-6f) * rsqrtf(128.0f);
    const float4 qh = make_float4(qv.x * inv_qn, qv.y * inv_qn, qv.z * inv_qn, qv.w * inv_qn);

    const float o0 = warp_reduce_sum(s0.x * qh.x + s0.y * qh.y + s0.z * qh.z + s0.w * qh.w);
    const float o1 = warp_reduce_sum(s1.x * qh.x + s1.y * qh.y + s1.z * qh.z + s1.w * qh.w);
    const float o2 = warp_reduce_sum(s2.x * qh.x + s2.y * qh.y + s2.z * qh.z + s2.w * qh.w);
    const float o3 = warp_reduce_sum(s3.x * qh.x + s3.y * qh.y + s3.z * qh.z + s3.w * qh.w);
    if (lane == 0) {
        s_o[dv_base + 0] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o0));
        s_o[dv_base + 1] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o1));
        s_o[dv_base + 2] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o2));
        s_o[dv_base + 3] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(o3));
    }
    head_state_v4[(int64_t)(dv_base + 0) * 32 + lane] = s0;
    head_state_v4[(int64_t)(dv_base + 1) * 32 + lane] = s1;
    head_state_v4[(int64_t)(dv_base + 2) * 32 + lane] = s2;
    head_state_v4[(int64_t)(dv_base + 3) * 32 + lane] = s3;
    __syncthreads();

    // 3. Fused gated RMSNorm + Q8_1 epilogue
    float g = 0.0f;
    if (tid < 64) {
        const int64_t idx = ((int64_t)b * H + h) * 64 + tid;
        g = s_o[tid] * d_silu(nc_bf16_to_f32_dev(gate_in[idx]));
        const float sq = warp_reduce_sum(g * g);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid < 64) {
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + eps);
        const float wt = nc_bf16_to_f32_dev(o_norm_w[(int64_t)h * 64 + tid]);
        const __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
        onorm_out[((int64_t)b * H + h) * 64 + tid] = ob;
        if (out_act_q8 != nullptr) {
            const int col = h * 64 + tid;
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                                  out_act_q8 + (size_t)b * cs, K_tot, dsz);
        }
    }
}

void nc_gdp_decode_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                         const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                         const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                         const __nv_bfloat16* gate_in,
                         const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                         const float* A_log, const float* dt_bias,
                         float* ssm_state, const __nv_bfloat16* o_norm_w,
                         __nv_bfloat16* onorm_out,
                         int T, int n_heads, float decay_lower_bound, float eps,
                         cudaStream_t stream,
                         __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                         __nv_bfloat16* v_hist, float* ssm_hist,
                         bool neg_exp_a_prebaked, bool hh_outer,
                         uint8_t* out_act_q8) {
    if (T <= 0 || n_heads <= 0) return;
    const int K_tot = n_heads * 64;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8);
    const bool skip_last_hist = (ssm_hist != nullptr && T > 1);
    k_gdp_decode_fused_w32<<<n_heads, 512, 0, stream>>>(
        q_in, q_st, q_w, k_in, k_st, k_w, v_in, v_st, v_w,
        gate_in, decay_raw, beta_raw, A_log, dt_bias, ssm_state, o_norm_w, onorm_out,
        T, n_heads, decay_lower_bound, eps,
        q_hist, k_hist, v_hist, ssm_hist,
        neg_exp_a_prebaked, hh_outer, skip_last_hist,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
        fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

void nc_gdp_decode_fused_batch(const __nv_bfloat16* q_in, const __nv_bfloat16* q_w,
                               const __nv_bfloat16* k_in, const __nv_bfloat16* k_w,
                               const __nv_bfloat16* v_in, const __nv_bfloat16* v_w,
                               const __nv_bfloat16* gate_in,
                               const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                               const float* A_log, const float* dt_bias,
                               const NcGdpBatchPtrs& ptrs, const __nv_bfloat16* o_norm_w,
                               __nv_bfloat16* onorm_out,
                               int B, int n_heads, float decay_lower_bound, float eps,
                               cudaStream_t stream,
                               bool neg_exp_a_prebaked, bool hh_outer,
                               uint8_t* out_act_q8) {
    if (B <= 0 || n_heads <= 0) return;
    const int K_tot = n_heads * 64;
    const bool fuse_q8 = (out_act_q8 != nullptr && B <= 6);
    dim3 grid(n_heads, B);
    k_gdp_decode_fused_batch_w32<<<grid, 512, 0, stream>>>(
        q_in, q_w, k_in, k_w, v_in, v_w,
        gate_in, decay_raw, beta_raw, A_log, dt_bias, ptrs, o_norm_w, onorm_out,
        n_heads, decay_lower_bound, eps, neg_exp_a_prebaked, hh_outer,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
        fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

__global__ void k_gdp_rollback_batched(const GdpRollbackEntry* __restrict__ entries,
                                       int accepted,
                                       size_t q_elems, size_t k_elems,
                                       size_t v_elems, size_t ssm_elems) {
    const GdpRollbackEntry e = entries[blockIdx.y];
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    auto copy_bf16 = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, size_t n) {
        if ((n & 7u) == 0u && (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            const size_t n4 = n >> 3;
            for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
        } else {
            for (size_t i = tid; i < n; i += stride) dst[i] = src[i];
        }
    };
    copy_bf16(e.q_dst, e.q_hist + (size_t)accepted * q_elems, q_elems);
    copy_bf16(e.k_dst, e.k_hist + (size_t)accepted * k_elems, k_elems);
    copy_bf16(e.v_dst, e.v_hist + (size_t)accepted * v_elems, v_elems);
    {
        float* d = e.ssm_dst;
        const float* s = e.ssm_hist + (size_t)accepted * ssm_elems;
        if ((ssm_elems & 3u) == 0u && (((uintptr_t)d | (uintptr_t)s) & 15u) == 0u) {
            uint4* d4 = reinterpret_cast<uint4*>(d);
            const uint4* s4 = reinterpret_cast<const uint4*>(s);
            const size_t n4 = ssm_elems >> 2;
            for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
        } else {
            for (size_t i = tid; i < ssm_elems; i += stride) d[i] = s[i];
        }
    }
}

void nc_gdp_rollback_batched(const GdpRollbackEntry* d_entries, int n_layers, int accepted,
                             size_t q_elems, size_t k_elems, size_t v_elems, size_t ssm_elems,
                             cudaStream_t stream) {
    if (!d_entries || n_layers <= 0) return;
    dim3 grid(16, n_layers);
    k_gdp_rollback_batched<<<grid, 256, 0, stream>>>(
        d_entries, accepted, q_elems, k_elems, v_elems, ssm_elems);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__device__ __forceinline__ uint8_t* nc_dsa_row_ptr_k(
    void* base, const NcDsaPageLayout& pl, int pos, size_t row_bytes) {
    if (pl.page_ptrs) {
        return pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT]
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * row_bytes;
    }
    return static_cast<uint8_t*>(base) + (size_t)pos * row_bytes;
}

__device__ __forceinline__ uint8_t* nc_dsa_row_ptr_v(
    void* base, const NcDsaPageLayout& pl, int pos, size_t row_bytes) {
    if (pl.page_ptrs) {
        return pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT] + pl.off_v
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * row_bytes;
    }
    return static_cast<uint8_t*>(base) + (size_t)pos * row_bytes;
}

__device__ __forceinline__ uint8_t* nc_dsa_row_ptr_ik(
    void* base, const NcDsaPageLayout& pl, int pos, size_t row_bytes) {
    if (pl.page_ptrs) {
        return pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT] + pl.off_ik
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * row_bytes;
    }
    return static_cast<uint8_t*>(base) + (size_t)pos * row_bytes;
}

__device__ __forceinline__ __half* nc_dsa_row_ptr_isc(
    __half* base, const NcDsaPageLayout& pl, int pos, int blocks_per_tok) {
    if (pl.page_ptrs) {
        return reinterpret_cast<__half*>(pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT] + pl.off_isc)
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * blocks_per_tok;
    }
    return base + (size_t)pos * blocks_per_tok;
}

__device__ __forceinline__ const uint8_t* nc_dsa_row_cptr_k(
    const void* base, const NcDsaPageLayout& pl, int pos, size_t row_bytes) {
    if (pl.page_ptrs) {
        return pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT]
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * row_bytes;
    }
    return static_cast<const uint8_t*>(base) + (size_t)pos * row_bytes;
}

__device__ __forceinline__ const uint8_t* nc_dsa_row_cptr_v(
    const void* base, const NcDsaPageLayout& pl, int pos, size_t row_bytes) {
    if (pl.page_ptrs) {
        return pl.page_ptrs[pos >> NcDsaPageLayout::PAGE_SHIFT] + pl.off_v
             + (size_t)(pos & NcDsaPageLayout::PAGE_MASK) * row_bytes;
    }
    return static_cast<const uint8_t*>(base) + (size_t)pos * row_bytes;
}

__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D,
                                  NcDsaPageLayout pl) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    const int pos = pos_start + t;
    const size_t row_b = (size_t)D * sizeof(__nv_bfloat16);
    __nv_bfloat16* kr = reinterpret_cast<__nv_bfloat16*>(nc_dsa_row_ptr_k(k_cache, pl, pos, row_b));
    __nv_bfloat16* vr = reinterpret_cast<__nv_bfloat16*>(nc_dsa_row_ptr_v(v_cache, pl, pos, row_b));
    kr[d] = k[idx];
    vr[d] = v[idx];
}

__global__ void k_kv_cache_append_q8_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D,
                                        NcDsaPageLayout pl) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int pos = pos_start + t;
    const size_t row_b = (size_t)blocks_per_tok * 34u;
    uint8_t* k_row = nc_dsa_row_ptr_k(k_cache, pl, pos, row_b);
    uint8_t* v_row = nc_dsa_row_ptr_v(v_cache, pl, pos, row_b);

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* row) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = row + blk * 34;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_row);
    quant_one(v, v_row);
}

__global__ void k_kv_cache_append_q4_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D,
                                        NcDsaPageLayout pl) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int pos = pos_start + t;
    const size_t row_b = (size_t)blocks_per_tok * 18u;
    uint8_t* k_row = nc_dsa_row_ptr_k(k_cache, pl, pos, row_b);
    uint8_t* v_row = nc_dsa_row_ptr_v(v_cache, pl, pos, row_b);

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* row) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = __float2int_rn(xf * id + 8.0f);
        xi = max(0, min(15, xi));
        const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
        uint8_t* dst = row + blk * 18;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_row);
    quant_one(v, v_row);
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type, NcDsaPageLayout page_layout) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        int64_t total = (int64_t)T * head_dim;
        k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k, v, static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_start, T, head_dim, page_layout);
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim, page_layout);
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q4_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim, page_layout);
    }
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D,
                                     NcDsaPageLayout pl) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(
        nc_dsa_row_ptr_ik(idx_k_cache, pl, pos_start + t, (size_t)D * sizeof(__nv_bfloat16)));
    dst[d] = k_idx[idx];
}

__global__ void k_idx_k_cache_append_q8_0(const __nv_bfloat16* __restrict__ k_idx,
                                          int8_t* __restrict__ idx_k_cache,
                                          __half* __restrict__ idx_k_scale,
                                          int pos_start, int T, int D,
                                          NcDsaPageLayout pl) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const float xf = nc_bf16_to_f32_dev(k_idx[(int64_t)t * D + blk * 32 + lane]);
    float amax = fabsf(xf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(xf * id)));
    const int dst_tok = pos_start + t;
    int8_t* ik_row = reinterpret_cast<int8_t*>(nc_dsa_row_ptr_ik(idx_k_cache, pl, dst_tok, (size_t)D));
    __half* sc_row = nc_dsa_row_ptr_isc(idx_k_scale, pl, dst_tok, blocks_per_tok);
    if (lane == 0) {
        sc_row[blk] = __float2half(sc);
    }
    ik_row[blk * 32 + lane] = static_cast<int8_t>(q);
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, void* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           __half* idx_k_scale, NcIdxKvType idx_kv_type,
                           NcDsaPageLayout page_layout) {
    if (T <= 0) return;
    if (idx_kv_type == NcIdxKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (idx_dim >> 5);
        k_idx_k_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k_idx, static_cast<int8_t*>(idx_k_cache), idx_k_scale, pos_start, T, idx_dim, page_layout);
    } else {
        int64_t total = (int64_t)T * idx_dim;
        k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k_idx, static_cast<__nv_bfloat16*>(idx_k_cache), pos_start, T, idx_dim, page_layout);
    }
}

// Fused multi-slot KV + indexer-K cache append across B<=6 slots in 1 kernel launch
template <NcKvType KV, NcIdxKvType IKV>
__global__ void k_dsa_kv_idx_append_batch(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          const __nv_bfloat16* __restrict__ k_idx,
                                          NcDsaBatchArgs args,
                                          int head_dim, int idx_dim) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int pos = args.pos[b];
    const NcDsaPageLayout pl{args.page_ptrs[b], args.off_v, args.off_ik, args.off_isc};

    if constexpr (KV == NcKvType::BF16) {
        const size_t row_b = (size_t)head_dim * sizeof(__nv_bfloat16);
        __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(nc_dsa_row_ptr_k(args.k_cache[b], pl, pos, row_b));
        __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(nc_dsa_row_ptr_v(args.v_cache[b], pl, pos, row_b));
        const __nv_bfloat16* ks = k + (int64_t)b * head_dim;
        const __nv_bfloat16* vs = v + (int64_t)b * head_dim;
        for (int d = tid; d < head_dim; d += 256) {
            kc[d] = ks[d];
            vc[d] = vs[d];
        }
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blocks_per_tok = head_dim >> 5;
        const int wid  = tid >> 5; // 0..7
        const int lane = tid & 31;
        const size_t row_b = (size_t)blocks_per_tok * 34u;
        uint8_t* kc = nc_dsa_row_ptr_k(args.k_cache[b], pl, pos, row_b);
        uint8_t* vc = nc_dsa_row_ptr_v(args.v_cache[b], pl, pos, row_b);
        const __nv_bfloat16* ks = k + (int64_t)b * head_dim;
        const __nv_bfloat16* vs = v + (int64_t)b * head_dim;
        for (int blk = wid; blk < blocks_per_tok; blk += 8) {
            const int d = blk * 32 + lane;
            auto quant_one = [&](const __nv_bfloat16* src, uint8_t* dst) {
                const float xf = nc_bf16_to_f32_dev(src[d]);
                float amax = fabsf(xf);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                const float sc = amax * (1.0f / 127.0f);
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(xf * id)));
                uint8_t* bp = dst + blk * 34;
                if (lane == 0) *reinterpret_cast<uint16_t*>(bp) = __half_as_ushort(__float2half(sc));
                bp[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
            };
            quant_one(ks, kc);
            quant_one(vs, vc);
        }
    } else {
        const int blocks_per_tok = head_dim >> 5;
        const int wid  = tid >> 5; // 0..7
        const int lane = tid & 31;
        const size_t row_b = (size_t)blocks_per_tok * 18u;
        uint8_t* kc = nc_dsa_row_ptr_k(args.k_cache[b], pl, pos, row_b);
        uint8_t* vc = nc_dsa_row_ptr_v(args.v_cache[b], pl, pos, row_b);
        const __nv_bfloat16* ks = k + (int64_t)b * head_dim;
        const __nv_bfloat16* vs = v + (int64_t)b * head_dim;
        for (int blk = wid; blk < blocks_per_tok; blk += 8) {
            const int d = blk * 32 + lane;
            auto quant_one = [&](const __nv_bfloat16* src, uint8_t* dst) {
                const float xf = nc_bf16_to_f32_dev(src[d]);
                float vmax = xf;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
                    if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
                }
                const float sc = vmax * (-0.125f);
                const float id = (sc != 0.0f) ? (1.0f / sc) : 0.0f;
                int xi = max(0, min(15, __float2int_rn(xf * id + 8.0f)));
                const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
                uint8_t* bp = dst + blk * 18;
                if (lane == 0) *reinterpret_cast<uint16_t*>(bp) = __half_as_ushort(__float2half(sc));
                if (lane < 16) bp[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
            };
            quant_one(ks, kc);
            quant_one(vs, vc);
        }
    }

    const __nv_bfloat16* iks = k_idx + (int64_t)b * idx_dim;
    if constexpr (IKV == NcIdxKvType::BF16) {
        __nv_bfloat16* ikc = reinterpret_cast<__nv_bfloat16*>(
            nc_dsa_row_ptr_ik(args.idx_k_cache[b], pl, pos, (size_t)idx_dim * sizeof(__nv_bfloat16)));
        for (int d = tid; d < idx_dim; d += 256) {
            ikc[d] = iks[d];
        }
    } else {
        const int iblks = idx_dim >> 5;
        const int wid   = tid >> 5;
        const int lane  = tid & 31;
        int8_t* ikc = reinterpret_cast<int8_t*>(nc_dsa_row_ptr_ik(args.idx_k_cache[b], pl, pos, (size_t)idx_dim));
        __half* isc = nc_dsa_row_ptr_isc(args.idx_k_scale[b], pl, pos, iblks);
        for (int blk = wid; blk < iblks; blk += 8) {
            const int d = blk * 32 + lane;
            const float xf = nc_bf16_to_f32_dev(iks[d]);
            float amax = fabsf(xf);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float sc = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(xf * id)));
            if (lane == 0) isc[blk] = __float2half(sc);
            ikc[d] = static_cast<int8_t>(q);
        }
    }
}

void nc_dsa_kv_idx_append_batch(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                const __nv_bfloat16* k_idx,
                                const NcDsaBatchArgs& args, int B,
                                int head_dim, int idx_dim, cudaStream_t stream,
                                NcKvType kv_type, NcIdxKvType idx_kv_type) {
    if (B <= 0) return;
    if (idx_kv_type == NcIdxKvType::Q8_0) {
        if (kv_type == NcKvType::BF16) {
            k_dsa_kv_idx_append_batch<NcKvType::BF16, NcIdxKvType::Q8_0><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        } else if (kv_type == NcKvType::Q8_0) {
            k_dsa_kv_idx_append_batch<NcKvType::Q8_0, NcIdxKvType::Q8_0><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        } else {
            k_dsa_kv_idx_append_batch<NcKvType::Q4_0, NcIdxKvType::Q8_0><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        }
    } else {
        if (kv_type == NcKvType::BF16) {
            k_dsa_kv_idx_append_batch<NcKvType::BF16, NcIdxKvType::BF16><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        } else if (kv_type == NcKvType::Q8_0) {
            k_dsa_kv_idx_append_batch<NcKvType::Q8_0, NcIdxKvType::BF16><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        } else {
            k_dsa_kv_idx_append_batch<NcKvType::Q4_0, NcIdxKvType::BF16><<<B, 256, 0, stream>>>(k, v, k_idx, args, head_dim, idx_dim);
        }
    }
}

__global__ void k_dsa_kv_copy_row(uint8_t* __restrict__ k_cache,
                                  uint8_t* __restrict__ v_cache,
                                  uint8_t* __restrict__ idx_k_cache,
                                  __half* __restrict__ idx_k_scale,
                                  int dst_row, int src_row,
                                  size_t kv_row_b, size_t idx_row_b, size_t sc_row_elems) {
    const int tid = threadIdx.x;
    const size_t k_dst = (size_t)dst_row * kv_row_b;
    const size_t k_src = (size_t)src_row * kv_row_b;
    for (size_t i = (size_t)tid; i < kv_row_b; i += 256u) {
        k_cache[k_dst + i] = k_cache[k_src + i];
        v_cache[k_dst + i] = v_cache[k_src + i];
    }
    const size_t i_dst = (size_t)dst_row * idx_row_b;
    const size_t i_src = (size_t)src_row * idx_row_b;
    for (size_t i = (size_t)tid; i < idx_row_b; i += 256u) {
        idx_k_cache[i_dst + i] = idx_k_cache[i_src + i];
    }
    if (idx_k_scale != nullptr && sc_row_elems > 0u) {
        const size_t s_dst = (size_t)dst_row * sc_row_elems;
        const size_t s_src = (size_t)src_row * sc_row_elems;
        for (size_t i = (size_t)tid; i < sc_row_elems; i += 256u) {
            idx_k_scale[s_dst + i] = idx_k_scale[s_src + i];
        }
    }
}

void nc_dsa_kv_copy_row(void* k_cache, void* v_cache, void* idx_k_cache, __half* idx_k_scale,
                        int dst_row, int src_row, int head_dim, int idx_dim,
                        cudaStream_t stream,
                        NcKvType kv_type, NcIdxKvType idx_kv_type) {
    if (dst_row == src_row || dst_row < 0 || src_row < 0) return;
    const size_t kv_row_b = nc_kv_row_bytes(head_dim, kv_type);
    const size_t idx_row_b = (idx_kv_type == NcIdxKvType::Q8_0)
        ? (size_t)idx_dim
        : ((size_t)idx_dim * sizeof(__nv_bfloat16));
    const size_t sc_row_elems = (idx_kv_type == NcIdxKvType::Q8_0) ? (size_t)(idx_dim >> 5) : 0u;
    k_dsa_kv_copy_row<<<1, 256, 0, stream>>>(
        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
        static_cast<uint8_t*>(idx_k_cache), idx_k_scale,
        dst_row, src_row, kv_row_b, idx_row_b, sc_row_elems);
}

template <NcIdxKvType IKV>
__device__ __forceinline__ void d_load_idx_k8_f32(const void* idx_k_cache, const __half* idx_k_scale,
                                                  int j, int slane, bool valid, float out[8]) {
    if (!valid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = 0.0f;
        return;
    }
    if constexpr (IKV == NcIdxKvType::BF16) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(idx_k_cache);
        const uint4 kb = __ldg(reinterpret_cast<const uint4*>(p + (int64_t)j * 128) + slane);
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = k01.x; out[1] = k01.y;
        out[2] = k23.x; out[3] = k23.y;
        out[4] = k45.x; out[5] = k45.y;
        out[6] = k67.x; out[7] = k67.y;
    } else {
        const int8_t* p = static_cast<const int8_t*>(idx_k_cache);
        const uint2 kb = __ldg(reinterpret_cast<const uint2*>(p + (int64_t)j * 128) + slane);
        const float sc = __half2float(__ldg(idx_k_scale + (int64_t)j * 4 + (slane >> 2)));
        const uint32_t w0 = kb.x, w1 = kb.y;
        out[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * sc;
        out[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)) * sc;
        out[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)) * sc;
        out[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24)) * sc;
        out[4] = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * sc;
        out[5] = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)) * sc;
        out[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)) * sc;
        out[7] = static_cast<float>(static_cast<int8_t>(w1 >> 24)) * sc;
    }
}

template <NcIdxKvType IKV>
__device__ __forceinline__ uint4 d_load_idx_k8_bf16u4(const void* idx_k_cache, const __half* idx_k_scale,
                                                      int j, int slane, bool valid) {
    if (!valid) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (IKV == NcIdxKvType::BF16) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(idx_k_cache);
        return __ldg(reinterpret_cast<const uint4*>(p + (int64_t)j * 128) + slane);
    } else {
        float kv[8];
        d_load_idx_k8_f32<NcIdxKvType::Q8_0>(idx_k_cache, idx_k_scale, j, slane, true, kv);
        uint4 bf;
        bf.x = nc_f32x2_to_bf162_bits(kv[0], kv[1]);
        bf.y = nc_f32x2_to_bf162_bits(kv[2], kv[3]);
        bf.z = nc_f32x2_to_bf162_bits(kv[4], kv[5]);
        bf.w = nc_f32x2_to_bf162_bits(kv[6], kv[7]);
        return bf;
    }
}

// Shared-K multi-query DSA Lightning Indexer scorer (NT=2..8, e.g. MTP verify):
// Loads each idx_k_cache[j] ONCE from DRAM across all NT causal queries (4x-7.5x less bandwidth at 512K!)
template <int NT, NcIdxKvType IKV>
__global__ void __launch_bounds__(128, (NT <= 4 ? 4 : 2))
k_dsa_indexer_scores_vec_mq(const __nv_bfloat16* __restrict__ q_idx,
                            const __nv_bfloat16* __restrict__ w_idx,
                            const void* __restrict__ idx_k_cache,
                            const __half* __restrict__ idx_k_scale,
                            float* __restrict__ scores,
                            int pos_start, int score_stride, int idx_heads, float w_scale,
                            NcDsaPageLayout pl) {
    const int j_base = blockIdx.x * 8;
    const int max_j  = pos_start + NT - 1;
    if (j_base > max_j) return;

    const int tid   = threadIdx.x;
    const int hw    = tid >> 4;    // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;    // 0..15 (16 lanes x 8 dims = 128 dims)

    __shared__ uint4 s_q[NT][8][16];
    __shared__ float s_w[NT][8];

    const int nq_vecs_per_t = idx_heads * 16;
    const int tot_q_vecs    = NT * nq_vecs_per_t;
    for (int i = tid; i < tot_q_vecs; i += 128) {
        const int t = i / nq_vecs_per_t;
        const int r = i - t * nq_vecs_per_t;
        const int h = r >> 4;
        const int v = r & 15;
        const __nv_bfloat16* q_tok = q_idx + ((int64_t)t * idx_heads + h) * 128;
        s_q[t][h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok) + v);
    }
    if (tid < NT * idx_heads) {
        const int t = tid / idx_heads;
        const int h = tid - t * idx_heads;
        s_w[t][h] = nc_bf16_to_f32_dev(w_idx[(int64_t)t * idx_heads + h]) * w_scale;
    }
    __syncthreads();

    const int j = j_base + hw;
    const void*   ik_base  = idx_k_cache;
    const __half* isc_base = idx_k_scale;
    int j_loc = j;
    if (pl.page_ptrs) {
        const uint8_t* pg = pl.page_ptrs[j_base >> NcDsaPageLayout::PAGE_SHIFT];
        ik_base  = pg + pl.off_ik;
        isc_base = reinterpret_cast<const __half*>(pg + pl.off_isc);
        j_loc    = j & NcDsaPageLayout::PAGE_MASK;
    }
    float kv[8];
    d_load_idx_k8_f32<IKV>(ik_base, isc_base, j_loc, slane, j <= max_j, kv);

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4 qb = s_q[t][h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * kv[0] + q01.y * kv[1]
                      + q23.x * kv[2] + q23.y * kv[3]
                      + q45.x * kv[4] + q45.y * kv[5]
                      + q67.x * kv[6] + q67.y * kv[7];
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) {
                total = fmaf(s_w[t][h], fmaxf(0.0f, dot), total);
            }
        }
        if (slane == 0 && j <= pos_start + t) {
            scores[(int64_t)t * score_stride + j] = total;
        }
    }
}

// Multi-slot batched DSA Lightning Indexer scorer across B<=6 independent slots (skips short dense slots)
template <NcIdxKvType IKV>
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_batch(const __nv_bfloat16* __restrict__ q_idx,
                               const __nv_bfloat16* __restrict__ w_idx,
                               NcDsaBatchArgs args,
                               float* __restrict__ scores,
                               int score_stride, int idx_heads, int topk, float w_scale) {
    const int b = blockIdx.y;
    const int q_pos = args.pos[b];
    if (q_pos + 1 <= topk) return;
    const int j_base = blockIdx.x * 8;
    if (j_base > q_pos) return;

    const int tid   = threadIdx.x;
    const int hw    = tid >> 4;
    const int slane = tid & 15;

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)b * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)b * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = j_base + hw;
    const bool valid = (j <= q_pos);
    const void*   ik_base  = args.idx_k_cache[b];
    const __half* isc_base = args.idx_k_scale[b];
    int j_loc = j;
    if (args.page_ptrs[b]) {
        const uint8_t* pg = args.page_ptrs[b][j_base >> NcDsaPageLayout::PAGE_SHIFT];
        ik_base  = pg + args.off_ik;
        isc_base = reinterpret_cast<const __half*>(pg + args.off_isc);
        j_loc    = j & NcDsaPageLayout::PAGE_MASK;
    }
    float kv[8];
    d_load_idx_k8_f32<IKV>(ik_base, isc_base, j_loc, slane, valid, kv);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * kv[0] + q01.y * kv[1]
                  + q23.x * kv[2] + q23.y * kv[3]
                  + q45.x * kv[4] + q45.y * kv[5]
                  + q67.x * kv[6] + q67.y * kv[7];
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)b * score_stride + j] = total;
    }
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, BF16 or Q8_0)
template <NcIdxKvType IKV>
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const void* __restrict__ idx_k_cache,
                         const __half* __restrict__ idx_k_scale,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale,
                         NcDsaPageLayout pl) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int j_base = blockIdx.x * 8;
    if (j_base > q_pos) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 dims = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = j_base + hw;
    const bool valid = (j <= q_pos);
    const void*   ik_base  = idx_k_cache;
    const __half* isc_base = idx_k_scale;
    int j_loc = j;
    if (pl.page_ptrs) {
        const uint8_t* pg = pl.page_ptrs[j_base >> NcDsaPageLayout::PAGE_SHIFT];
        ik_base  = pg + pl.off_ik;
        isc_base = reinterpret_cast<const __half*>(pg + pl.off_isc);
        j_loc    = j & NcDsaPageLayout::PAGE_MASK;
    }
    float kv[8];
    d_load_idx_k8_f32<IKV>(ik_base, isc_base, j_loc, slane, valid, kv);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * kv[0] + q01.y * kv[1]
                  + q23.x * kv[2] + q23.y * kv[3]
                  + q45.x * kv[4] + q45.y * kv[5]
                  + q67.x * kv[6] + q67.y * kv[7];
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

// Tensor Core (sm_80+/sm_89/sm_120a & gfx1100 WMMA) DSA Lightning Indexer prefill scorer (BF16 or Q8_0):
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x-60x less K-cache DRAM traffic + BF16 WMMA TC.
template <NcIdxKvType IKV>
__global__ void __launch_bounds__(64, 8)
k_dsa_indexer_scores_tc(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const void* __restrict__ idx_k_cache,
                        const __half* __restrict__ idx_k_scale,
                        float* __restrict__ scores,
                        int pos_start, int T, int score_stride, int idx_heads, float w_scale,
                        NcDsaPageLayout pl) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    const void*   ik_base  = idx_k_cache;
    const __half* isc_base = idx_k_scale;
    int j0_loc = j0;
    if (pl.page_ptrs) {
        const uint8_t* pg = pl.page_ptrs[j0 >> NcDsaPageLayout::PAGE_SHIFT];
        ik_base  = pg + pl.off_ik;
        isc_base = reinterpret_cast<const __half*>(pg + pl.off_isc);
        j0_loc   = j0 & NcDsaPageLayout::PAGE_MASK;
    }

    __shared__ __nv_bfloat16 s_Q[32][128];
    __shared__ __nv_bfloat16 s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(w_idx[(int64_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (dequantizing Q8_0 on the fly if IKV==Q8_0)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;
        const int sl = idx & 15;
        const int kc = sl << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) =
            d_load_idx_k8_bf16u4<IKV>(ik_base, isc_base, j0_loc + jr, sl, jr < jc);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#elif defined(NC_HIP_GFX11_WMMA_DEVICE)
    // RDNA3 Wave32 WMMA BF16 DSA Indexer scorer: 32 queries x 32 keys per CTA (2 waves = 64 threads).
    const int j0      = blockIdx.x * 32;
    const int t0      = blockIdx.y * 32;
    const int tid     = threadIdx.x;       // 0..63
    const int wid     = tid >> 5;          // 0..1 (16 query tokens each)
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int tc      = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc      = min(32, (pos_start + t0 + tc) - j0);

    const void*   ik_base  = idx_k_cache;
    const __half* isc_base = idx_k_scale;
    int j0_loc = j0;
    if (pl.page_ptrs) {
        const uint8_t* pg = pl.page_ptrs[j0 >> NcDsaPageLayout::PAGE_SHIFT];
        ik_base  = pg + pl.off_ik;
        isc_base = reinterpret_cast<const __half*>(pg + pl.off_isc);
        j0_loc   = j0 & NcDsaPageLayout::PAGE_MASK;
    }

    __shared__ __align__(16) uint16_t s_Q[32][136];
    __shared__ __align__(16) uint16_t s_K[32][136];
    __shared__ float s_W[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(w_idx[(int64_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;
        const int sl = idx & 15;
        const int kc = sl << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) =
            d_load_idx_k8_bf16u4<IKV>(ik_base, isc_base, j0_loc + jr, sl, jr < jc);
    }
    __syncthreads();

    nc_f32x8 tot0 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 tot1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nc_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const nc_bf16x16 a  = nc_load_bf16x16_lds(&s_Q[wid * 16 + lane_lo][k0]);
            const nc_bf16x16 b0 = nc_load_bf16x16_lds(&s_K[lane_lo][k0]);
            const nc_bf16x16 b1 = nc_load_bf16x16_lds(&s_K[16 + lane_lo][k0]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, c1);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = wid * 16 + 2 * i + lane_hi;
            const float wh = s_W[qr][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, c0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, c1[i]), tot1[i]);
        }
        __syncthreads();
    }

    const int jr0 = lane_lo;
    const int jr1 = 16 + lane_lo;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = wid * 16 + 2 * i + lane_hi;
        if (qr < tc) {
            const int max_j = pos_start + t0 + qr;
            if (j0 + jr0 <= max_j) scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr0)] = tot0[i];
            if (j0 + jr1 <= max_j) scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr1)] = tot1[i];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)idx_k_scale; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale; (void)pl;
#endif
}

struct NcInt8 {
    int32_t v[8];
};

struct NcInt32 {
    int32_t v[32];
};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    // NaN sorts strictly below -inf (0u); normalize -0.0f to +0.0f so both tie identically.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Canonical ascending bitonic sort in shared memory (256 threads, topk <= 2048 -> 8 KB LDS).
// Ensures 100% deterministic MQA attention summation order regardless of parallel CU atomic arrival order
// and improves KV cache L2/MALL spatial locality during sparse attention gather.
__device__ __forceinline__ void d_sort_topk_indices_2048(int32_t* __restrict__ dst, int topk,
                                                         int32_t* __restrict__ s_idx) {
    const int tid = threadIdx.x;
    int N = 1;
    while (N < topk) N <<= 1;
    for (int i = tid; i < N; i += 256) {
        s_idx[i] = (i < topk) ? dst[i] : 0x7FFFFFFF;
    }
    __syncthreads();
    const int half = N >> 1;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < half; p += 256) {
                const int lo = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                const int hi = lo | j;
                const int32_t a = s_idx[lo];
                const int32_t b = s_idx[hi];
                const bool asc = ((lo & k) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s_idx[lo] = b;
                    s_idx[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 256) {
        dst[i] = s_idx[i];
    }
}

__device__ __forceinline__ void d_dsa_radix_topk_row(const float* __restrict__ s_row,
                                                     int32_t* __restrict__ dst,
                                                     int kv_len, int topk) {
    const int tid = threadIdx.x;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    __shared__ union {
        struct {
            uint32_t hist[256];
            uint32_t s_grp[16];
        } r;
        int32_t s_idx[2048];
    } smem;
    uint32_t* hist  = smem.r.hist;
    uint32_t* s_grp = smem.r.s_grp;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_zero_cnt;
    __shared__ uint32_t s_early_zero;

    if (tid == 0) {
        s_prefix = 0u; s_rem = (uint32_t)topk; s_write_cnt = 0u;
        s_eq_cnt = 0u; s_zero_cnt = 0u; s_early_zero = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        if (shift == 24) {
            // Avoid 256-way LDS atomic contention on ReLU 0.0f scores while counting exact zeros.
            uint32_t zero_cnt = 0u;
            for (int j = tid; j < kv_len; j += blockDim.x) {
                const uint32_t key = float_to_ordered_u32(__ldg(s_row + j));
                if (key == 0x80000000u) {
                    zero_cnt++;
                } else {
                    atomicAdd(&hist[(key >> 24) & 0xFFu], 1u);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                zero_cnt += __shfl_down_sync(0xFFFFFFFFu, zero_cnt, off);
            }
            if ((tid & 31) == 0 && zero_cnt) {
                atomicAdd(&hist[0x80u], zero_cnt);
                atomicAdd(&s_zero_cnt, zero_cnt);
            }
        } else {
            for (int j = tid; j < kv_len; j += blockDim.x) {
                const uint32_t key = float_to_ordered_u32(__ldg(s_row + j));
                if ((key & mask) == pref) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            if (shift == 24 && chosen == 0x80u && (hist[0x80u] - s_zero_cnt) < rem) {
                // Fewer than topk elements have key > 0x80000000u: threshold is guaranteed to be exact 0.0f!
                s_prefix = 0x80000000u;
                s_early_zero = 1u;
            } else {
                s_prefix = pref | (chosen << shift);
                s_rem = rem;
            }
        }
        __syncthreads();
        if (s_early_zero) break;
    }

    const uint32_t thresh = s_prefix;
    uint32_t local_eq = 0u;
    for (int j = tid; j < kv_len; j += blockDim.x) {
        const uint32_t key = float_to_ordered_u32(__ldg(s_row + j));
        if (key > thresh) {
            const uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        } else if (key == thresh && thresh != 0x80000000u) {
            local_eq++;
        }
    }
    if (thresh != 0x80000000u) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_eq += __shfl_down_sync(0xFFFFFFFFu, local_eq, off);
        }
        if ((tid & 31) == 0 && local_eq) atomicAdd(&s_eq_cnt, local_eq);
    }
    __syncthreads();

    const uint32_t wcnt = s_write_cnt;
    const uint32_t rem_eq = ((int)wcnt < topk) ? ((uint32_t)topk - wcnt) : 0u;
    const uint32_t eq_cnt = s_eq_cnt;
    // Barrier before any thread modifies s_write_cnt in tie-breaking (prevents read-vs-atomicAdd race).
    __syncthreads();

    if (thresh == 0x80000000u && rem_eq > 0u) {
        // Fast zero-atomic sequential lowest-j fill for exact ReLU 0.0f ties.
        uint32_t cur_w = wcnt;
        for (int base = 0; base < kv_len && (int)cur_w < topk; base += 256) {
            const int j = base + tid;
            const uint32_t is_z = (j < kv_len && float_to_ordered_u32(__ldg(s_row + j)) == 0x80000000u) ? 1u : 0u;
            hist[tid] = is_z;
            if (!__syncthreads_or(is_z != 0u)) continue;
            if (tid < 8) {
                uint32_t s = 0u;
                const int g0 = tid * 32;
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const uint32_t v = hist[g0 + k];
                    hist[g0 + k] = s;
                    s += v;
                }
                s_grp[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint32_t c = s_grp[g];
                    s_grp[g] = acc;
                    acc += c;
                }
                s_grp[8] = acc;
            }
            __syncthreads();
            const uint32_t batch_cnt = s_grp[8];
            if (is_z) {
                const uint32_t pos = cur_w + s_grp[tid >> 5] + hist[tid];
                if ((int)pos < topk) dst[pos] = j;
            }
            cur_w += batch_cnt;
            __syncthreads();
        }
    } else if (rem_eq > 0u && eq_cnt > 0u) {
        if (eq_cnt <= rem_eq) {
            for (int j = tid; j < kv_len; j += blockDim.x) {
                if (float_to_ordered_u32(__ldg(s_row + j)) == thresh) {
                    const uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                    if ((int)pos < topk) dst[pos] = j;
                }
            }
        } else {
            // Deterministic lowest-j tie-breaking: find rem_eq-th smallest j among {j : key == thresh}
            if (tid == 0) { s_prefix = 0u; s_rem = rem_eq; }
            __syncthreads();
            const int j_start_shift = (kv_len > 16777216) ? 24 : ((kv_len > 65536) ? 16 : 8);
            for (int shift = j_start_shift; shift >= 0; shift -= 8) {
                hist[tid] = 0u;
                __syncthreads();
                const uint32_t pref = s_prefix;
                const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                for (int j = tid; j < kv_len; j += blockDim.x) {
                    if ((((uint32_t)j) & mask) == pref && float_to_ordered_u32(__ldg(s_row + j)) == thresh) {
                        atomicAdd(&hist[(((uint32_t)j) >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t rem = s_rem;
                    uint32_t chosen = 0u;
                    for (int b = 0; b < 256; ++b) {
                        const uint32_t c = hist[b];
                        if (c >= rem) { chosen = (uint32_t)b; break; }
                        rem -= c;
                    }
                    s_prefix = pref | (chosen << shift);
                    s_rem = rem;
                }
                __syncthreads();
            }
            const uint32_t j_thresh = s_prefix;
            for (int j = tid; j < kv_len; j += blockDim.x) {
                if ((uint32_t)j <= j_thresh && float_to_ordered_u32(__ldg(s_row + j)) == thresh) {
                    const uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                    if ((int)pos < topk) dst[pos] = j;
                }
            }
        }
    }
    __syncthreads();
    if (topk <= 2048) {
        d_sort_topk_indices_2048(dst, topk, smem.s_idx);
    }
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk) {
    const int t = blockIdx.x;
    d_dsa_radix_topk_row(scores + (int64_t)t * score_stride,
                         topk_out + (int64_t)t * topk,
                         pos_start + t + 1, topk);
}

__global__ void k_dsa_radix_topk_batch(const float* __restrict__ scores, int score_stride,
                                       int32_t* __restrict__ topk_out,
                                       NcInt8 kv_lens, int topk) {
    const int b = blockIdx.x;
    d_dsa_radix_topk_row(scores + (int64_t)b * score_stride,
                         topk_out + (int64_t)b * topk,
                         kv_lens.v[b], topk);
}

// Multi-block 96-CU 12-bit parallel radix Top-K for long-context B<=6 decode, MTP verify & T<=32 prefill
// Per-row scratch layout (stride >= 4100 + max_kv):
//   [0..4095] g_hist, [4096..4099] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [4100..] g_cand_idx
__global__ void k_dsa_zero_hist12(NcInt32 kv_lens, int topk,
                                  uint32_t* __restrict__ scratch, size_t scratch_stride,
                                  int32_t* __restrict__ topk_out) {
    const int b = blockIdx.y;
    const int tid_row = blockIdx.x * 256 + threadIdx.x; // 0..1023
    uint32_t* g_hist = scratch + (size_t)b * scratch_stride;
    uint32_t* g_meta = g_hist + 4096u;
    reinterpret_cast<uint4*>(g_hist)[tid_row] = make_uint4(0u, 0u, 0u, 0u);
    const int kv_len = kv_lens.v[b];
    if (kv_len <= topk) {
        int32_t* dst = topk_out + (int64_t)b * topk;
        for (int i = tid_row; i < topk; i += 1024) {
            dst[i] = (i < kv_len) ? i : -1;
        }
        if (tid_row == 0) {
            g_meta[0] = 0u; g_meta[1] = 0u; g_meta[2] = (uint32_t)kv_len; g_meta[3] = 0u;
        }
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_hist12(const float* __restrict__ scores, int score_stride,
             NcInt32 kv_lens, int topk,
             uint32_t* __restrict__ scratch, size_t scratch_stride) {
    const int b = blockIdx.y;
    const int kv_len = kv_lens.v[b];
    if (kv_len <= topk) return;

    __shared__ uint32_t s_hist[4096];
    for (int i = threadIdx.x; i < 4096; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const float* sc = scores + (int64_t)b * score_stride;
    const int stride = gridDim.x * 256;
    uint32_t zero_cnt = 0u;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < kv_len; j += stride) {
        const uint32_t bin = float_to_ordered_u32(__ldg(sc + j)) >> 20;
        if (bin == 0x800u) {
            zero_cnt++;
        } else {
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_down_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if ((threadIdx.x & 31) == 0 && zero_cnt) {
        atomicAdd(&s_hist[0x800u], zero_cnt);
    }
    __syncthreads();

    uint32_t* g_hist = scratch + (size_t)b * scratch_stride;
    for (int i = threadIdx.x; i < 4096; i += 256) {
        const uint32_t c = s_hist[i];
        if (c) atomicAdd(&g_hist[i], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin12(NcInt32 kv_lens, int topk,
                 uint32_t* __restrict__ scratch, size_t scratch_stride) {
    const int b = blockIdx.y;
    const int kv_len = kv_lens.v[b];
    if (kv_len <= topk) return;

    uint32_t* g_hist = scratch + (size_t)b * scratch_stride;
    uint32_t* g_meta = g_hist + 4096u;

    __shared__ uint32_t s_h[4096];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    s4[tid + 512] = __ldg(g4 + tid + 512);
    s4[tid + 768] = __ldg(g4 + tid + 768);
    __syncthreads();

    // Group tid covers 16 bins [4095 - tid*16 .. 4080 - tid*16] in descending order
    const int b_hi = 4095 - tid * 16;
    uint32_t gsum = 0u;
    #pragma unroll
    for (int k = 0; k < 16; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0u;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = 4095 - g * 16;
                for (int k = 0; k < 16; ++k) {
                    const uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0u; // out_cnt
        g_meta[3] = 0u; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_emit12(const float* __restrict__ scores, int score_stride,
             NcInt32 kv_lens, int topk,
             uint32_t* __restrict__ scratch, size_t scratch_stride,
             int32_t* __restrict__ topk_out) {
    const int b = blockIdx.y;
    const int kv_len = kv_lens.v[b];
    if (kv_len <= topk) return;

    uint32_t* g_meta = scratch + (size_t)b * scratch_stride + 4096u;
    uint32_t* g_cand = scratch + (size_t)b * scratch_stride + 4100u;
    const float* sc  = scores + (int64_t)b * score_stride;
    int32_t* dst     = topk_out + (int64_t)b * topk;
    const uint32_t bound_bin = g_meta[0];

    __shared__ uint32_t s_out_buf[512];
    __shared__ uint32_t s_cand_buf[512];
    __shared__ uint32_t s_out_n;
    __shared__ uint32_t s_cand_n;
    __shared__ uint32_t s_out_base;
    __shared__ uint32_t s_cand_base;

    const int tid = threadIdx.x;
    if (tid == 0) { s_out_n = 0u; s_cand_n = 0u; }
    __syncthreads();

    const int stride = gridDim.x * 256;
    for (int base = blockIdx.x * 256; base < kv_len; base += stride) {
        const int j = base + tid;
        if (j < kv_len) {
            const uint32_t key = float_to_ordered_u32(__ldg(sc + j));
            const uint32_t bin = key >> 20;
            if (bin > bound_bin) {
                const uint32_t p = atomicAdd(&s_out_n, 1u);
                s_out_buf[p] = (uint32_t)j;
            } else if (bin == bound_bin && (bound_bin != 0x800u || key != 0x80000000u)) {
                // When bound_bin == 0x800u (ReLU 0.0f bin), emit ONLY positive subnormals into g_cand;
                // exact 0.0f ties (key == 0x80000000u) are filled in lowest-j order by k_dsa_finish12.
                const uint32_t p = atomicAdd(&s_cand_n, 1u);
                s_cand_buf[p] = (uint32_t)j;
            }
        }
        __syncthreads();
        const uint32_t on = s_out_n;
        const uint32_t cn = s_cand_n;
        if (on >= 256u) {
            if (tid == 0) s_out_base = atomicAdd(&g_meta[2], on);
            __syncthreads();
            const uint32_t ob = s_out_base;
            for (uint32_t k = (uint32_t)tid; k < on; k += 256u) {
                if ((int)(ob + k) < topk) dst[ob + k] = (int32_t)s_out_buf[k];
            }
            __syncthreads();
            if (tid == 0) s_out_n = 0u;
        }
        if (cn >= 256u) {
            if (tid == 0) s_cand_base = atomicAdd(&g_meta[3], cn);
            __syncthreads();
            const uint32_t cb = s_cand_base;
            for (uint32_t k = (uint32_t)tid; k < cn; k += 256u) {
                g_cand[cb + k] = s_cand_buf[k];
            }
            __syncthreads();
            if (tid == 0) s_cand_n = 0u;
        }
        __syncthreads();
    }

    const uint32_t on = s_out_n;
    if (on > 0u) {
        if (tid == 0) s_out_base = atomicAdd(&g_meta[2], on);
        __syncthreads();
        const uint32_t ob = s_out_base;
        for (uint32_t k = (uint32_t)tid; k < on; k += 256u) {
            if ((int)(ob + k) < topk) dst[ob + k] = (int32_t)s_out_buf[k];
        }
        __syncthreads();
    }
    const uint32_t cn = s_cand_n;
    if (cn > 0u) {
        if (tid == 0) s_cand_base = atomicAdd(&g_meta[3], cn);
        __syncthreads();
        const uint32_t cb = s_cand_base;
        for (uint32_t k = (uint32_t)tid; k < cn; k += 256u) {
            g_cand[cb + k] = s_cand_buf[k];
        }
    }
}

__global__ void k_dsa_finish12(const float* __restrict__ scores, int score_stride,
                               NcInt32 kv_lens, int topk,
                               uint32_t* __restrict__ scratch, size_t scratch_stride,
                               int32_t* __restrict__ topk_out) {
    const int b = blockIdx.y;
    const int kv_len = kv_lens.v[b];
    if (kv_len <= topk) return;

    const uint32_t* g_meta = scratch + (size_t)b * scratch_stride + 4096u;
    const uint32_t* g_cand = scratch + (size_t)b * scratch_stride + 4100u;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];

    const float* sc = scores + (int64_t)b * score_stride;
    int32_t* dst    = topk_out + (int64_t)b * topk;
    const int tid   = threadIdx.x;

    __shared__ union {
        struct {
            uint32_t hist[1024];
            uint32_t s_grp[256];
        } r;
        int32_t s_idx[2048];
    } smem;
    uint32_t* hist  = smem.r.hist;
    uint32_t* s_grp = smem.r.s_grp;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;
    __shared__ uint32_t s_eq_cnt;

    if (rem0 > 0u && (int)out_base < topk && (n_cand > 0u || bound_bin == 0x800u)) {
        uint32_t wcnt = out_base;
        if (n_cand <= rem0) {
            // All candidates in g_cand (e.g., exact bound_bin fit or positive subnormals when bound_bin==0x800) belong in Top-K.
            for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                const uint32_t pos = out_base + i;
                if ((int)pos < topk) dst[pos] = (int32_t)g_cand[i];
            }
            wcnt = out_base + n_cand;
            __syncthreads();
        } else {
            if (tid == 0) {
                s_prefix = bound_bin << 20;
                s_rem    = rem0;
                s_wcnt   = out_base;
                s_eq_cnt = 0u;
            }
            __syncthreads();

            // 2 radix passes covering remaining 20 bits: [19..10] (10b), [9..0] (10b)
            const int shifts[2] = {10, 0};
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int shift = shifts[p];
                const uint32_t mask = ~0u << (shift + 10);
                for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
                __syncthreads();
                const uint32_t pref = s_prefix;
                for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                    const uint32_t key = float_to_ordered_u32(__ldg(sc + g_cand[i]));
                    if ((key & mask) == pref) {
                        atomicAdd(&hist[(key >> shift) & 0x3FFu], 1u);
                    }
                }
                __syncthreads();
                const int b_hi = 1023 - tid * 4;
                s_grp[tid] = hist[b_hi] + hist[b_hi - 1] + hist[b_hi - 2] + hist[b_hi - 3];
                __syncthreads();
                if (tid == 0) {
                    uint32_t rem = s_rem;
                    uint32_t chosen = 0u;
                    for (int g = 0; g < 256; ++g) {
                        const uint32_t gs = s_grp[g];
                        if (gs >= rem) {
                            const int bh = 1023 - g * 4;
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t c = hist[bh - k];
                                if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                                rem -= c;
                            }
                            break;
                        }
                        rem -= gs;
                    }
                    s_prefix = pref | (chosen << shift);
                    s_rem = rem;
                }
                __syncthreads();
            }

            const uint32_t thresh = s_prefix;
            uint32_t local_eq = 0u;
            for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                const uint32_t j = g_cand[i];
                const uint32_t key = float_to_ordered_u32(__ldg(sc + j));
                if (key > thresh) {
                    const uint32_t pos = atomicAdd(&s_wcnt, 1u);
                    if ((int)pos < topk) dst[pos] = (int32_t)j;
                } else if (key == thresh) {
                    local_eq++;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_eq += __shfl_down_sync(0xFFFFFFFFu, local_eq, off);
            }
            if ((tid & 31) == 0 && local_eq) atomicAdd(&s_eq_cnt, local_eq);
            __syncthreads();

            wcnt = s_wcnt;
            const uint32_t rem_eq = ((int)wcnt < topk) ? ((uint32_t)topk - wcnt) : 0u;
            const uint32_t eq_cnt = s_eq_cnt;
            // Barrier before any thread modifies s_wcnt in tie-breaking (prevents read-vs-atomicAdd race).
            __syncthreads();

            if (rem_eq > 0u && eq_cnt > 0u) {
                if (eq_cnt <= rem_eq) {
                    for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                        const uint32_t j = g_cand[i];
                        if (float_to_ordered_u32(__ldg(sc + j)) == thresh) {
                            const uint32_t pos = atomicAdd(&s_wcnt, 1u);
                            if ((int)pos < topk) dst[pos] = (int32_t)j;
                        }
                    }
                } else {
                    // Deterministic lowest-j tie-breaking over g_cand: find rem_eq-th smallest j with key == thresh
                    if (tid == 0) { s_prefix = 0u; s_rem = rem_eq; }
                    __syncthreads();
                    const int j_start_shift = (kv_len > 16777216) ? 24 : ((kv_len > 65536) ? 16 : 8);
                    for (int shift = j_start_shift; shift >= 0; shift -= 8) {
                        hist[tid] = 0u;
                        __syncthreads();
                        const uint32_t pref = s_prefix;
                        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
                        for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                            const uint32_t j = g_cand[i];
                            if ((j & mask) == pref && float_to_ordered_u32(__ldg(sc + j)) == thresh) {
                                atomicAdd(&hist[(j >> shift) & 0xFFu], 1u);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            uint32_t rem = s_rem;
                            uint32_t chosen = 0u;
                            for (int bb = 0; bb < 256; ++bb) {
                                const uint32_t c = hist[bb];
                                if (c >= rem) { chosen = (uint32_t)bb; break; }
                                rem -= c;
                            }
                            s_prefix = pref | (chosen << shift);
                            s_rem = rem;
                        }
                        __syncthreads();
                    }
                    const uint32_t j_thresh = s_prefix;
                    for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
                        const uint32_t j = g_cand[i];
                        if (j <= j_thresh && float_to_ordered_u32(__ldg(sc + j)) == thresh) {
                            const uint32_t pos = atomicAdd(&s_wcnt, 1u);
                            if ((int)pos < topk) dst[pos] = (int32_t)j;
                        }
                    }
                }
                __syncthreads();
                wcnt = s_wcnt;
            }
        }

        // Fast exact lowest-j fill for ReLU 0.0f ties (key == 0x80000000u) when bound_bin == 0x800u.
        // Zero LDS atomics, zero data races (__syncthreads_or), coalesced sequential reads, exits as soon as topk filled.
        if (bound_bin == 0x800u && (int)wcnt < topk) {
            uint32_t cur_w = wcnt;
            for (int base = 0; base < kv_len && (int)cur_w < topk; base += 256) {
                const int j = base + tid;
                const uint32_t is_z = (j < kv_len && float_to_ordered_u32(__ldg(sc + j)) == 0x80000000u) ? 1u : 0u;
                hist[tid] = is_z;
                if (!__syncthreads_or(is_z != 0u)) continue;
                if (tid < 8) {
                    uint32_t s = 0u;
                    const int g0 = tid * 32;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        const uint32_t v = hist[g0 + k];
                        hist[g0 + k] = s;
                        s += v;
                    }
                    s_grp[tid] = s;
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = 0u;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const uint32_t c = s_grp[g];
                        s_grp[g] = acc;
                        acc += c;
                    }
                    s_grp[8] = acc;
                }
                __syncthreads();
                const uint32_t batch_cnt = s_grp[8];
                if (is_z) {
                    const uint32_t pos = cur_w + s_grp[tid >> 5] + hist[tid];
                    if ((int)pos < topk) dst[pos] = j;
                }
                cur_w += batch_cnt;
                __syncthreads();
            }
        }
    }
    __syncthreads();
    if (topk <= 2048) {
        d_sort_topk_indices_2048(dst, topk, smem.s_idx);
    }
}

void nc_dsa_topk_from_scores(const float* scores, int score_stride,
                             int32_t* topk_out, int pos_start, int T, int topk,
                             cudaStream_t stream, uint32_t* topk_scratch,
                             size_t topk_scratch_stride, int topk_scratch_slots,
                             int force_mode) {
    static const int prefill_min_kv = []() {
        const char* v = std::getenv("STRATA_NC_TOPK12_PREFILL_MIN_KV");
        if (!v || !v[0]) return 65536;
        const int n = std::atoi(v);
        return (n >= 8192) ? n : 65536;
    }();
    const int max_kv = pos_start + T;
    const bool scratch_ok = (max_kv > topk) && (topk_scratch != nullptr) &&
                            ((topk_scratch_stride & 3u) == 0u) &&
                            (topk_scratch_stride >= nc_dsa_topk_scratch_row_u32(max_kv));
    if (force_mode != 1 && scratch_ok && (force_mode == 2 || max_kv > 8192)) {
        const int max_batch = (topk_scratch_slots > 0)
            ? ((topk_scratch_slots < 32) ? topk_scratch_slots : 32)
            : ((T <= 8) ? T : 1);
        // Empirically tuned on gfx1100 (T=32): 1-launch k_dsa_radix_topk beats 6-row mini-batch
        // launches up through 64K; with 32-row scratch (0 extra VRAM via d_fp8_deq), all 32 rows
        // run in 5 launches instead of 30 above prefill_min_kv!
        if (force_mode == 2 || T <= max_batch || (max_batch >= 4 && max_kv > prefill_min_kv)) {
            for (int t0 = 0; t0 < T; t0 += max_batch) {
                const int tb = (T - t0 < max_batch) ? (T - t0) : max_batch;
                NcInt32 kv_lens{};
                int local_max = 0;
                for (int i = 0; i < tb; ++i) {
                    kv_lens.v[i] = pos_start + t0 + i + 1;
                    if (kv_lens.v[i] > local_max) local_max = kv_lens.v[i];
                }
                int nb = (local_max + 4095) / 4096;
                const int nb_cap = (tb == 1) ? 96 : std::max(4, (192 + tb - 1) / tb);
                if (nb > nb_cap) nb = nb_cap;
                if (nb < 1) nb = 1;
                const float* sc_sub = scores + (int64_t)t0 * score_stride;
                int32_t* out_sub    = topk_out + (int64_t)t0 * topk;
                k_dsa_zero_hist12<<<dim3(4, tb), 256, 0, stream>>>(kv_lens, topk, topk_scratch, topk_scratch_stride, out_sub);
                k_dsa_hist12<<<dim3(nb, tb), 256, 0, stream>>>(sc_sub, score_stride, kv_lens, topk, topk_scratch, topk_scratch_stride);
                k_dsa_find_bin12<<<dim3(1, tb), 256, 0, stream>>>(kv_lens, topk, topk_scratch, topk_scratch_stride);
                k_dsa_emit12<<<dim3(nb, tb), 256, 0, stream>>>(sc_sub, score_stride, kv_lens, topk, topk_scratch, topk_scratch_stride, out_sub);
                k_dsa_finish12<<<dim3(1, tb), 256, 0, stream>>>(sc_sub, score_stride, kv_lens, topk, topk_scratch, topk_scratch_stride, out_sub);
            }
            return;
        }
    }
    k_dsa_radix_topk<<<T, 256, 0, stream>>>(
        scores, score_stride, topk_out, pos_start, topk);
}

template <NcIdxKvType IKV>
static void dispatch_dsa_indexer_scores(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                        const void* idx_k_cache, const __half* idx_k_scale,
                                        float* score_scratch, int pos_start, int T, int max_kv,
                                        int idx_heads, int idx_dim, float w_scale,
                                        cudaStream_t stream, bool use_tc,
                                        NcDsaPageLayout pl) {
#if !defined(STRATA_USE_HIP)
    if (use_tc && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<IKV><<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, pl);
    } else
#else
    if (use_tc && current_hip_has_gfx11_wmma() && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<IKV><<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, pl);
    } else
#endif
    if (T >= 2 && T <= 8 && idx_dim == 128 && idx_heads <= 8) {
        int nb_k = (max_kv + 7) / 8;
        switch (T) {
            case 2: k_dsa_indexer_scores_vec_mq<2, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 3: k_dsa_indexer_scores_vec_mq<3, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 4: k_dsa_indexer_scores_vec_mq<4, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 5: k_dsa_indexer_scores_vec_mq<5, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 6: k_dsa_indexer_scores_vec_mq<6, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 7: k_dsa_indexer_scores_vec_mq<7, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
            case 8: k_dsa_indexer_scores_vec_mq<8, IKV><<<nb_k, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl); break;
        }
    } else {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<IKV><<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale, pl);
    }
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const void* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch, bool use_tc,
                         size_t topk_scratch_stride,
                         const __half* idx_k_scale, NcIdxKvType idx_kv_type,
                         int topk_scratch_slots, NcDsaPageLayout page_layout) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    if (idx_kv_type == NcIdxKvType::Q8_0) {
        dispatch_dsa_indexer_scores<NcIdxKvType::Q8_0>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch,
            pos_start, T, max_kv, idx_heads, idx_dim, w_scale, stream, use_tc, page_layout);
    } else {
        dispatch_dsa_indexer_scores<NcIdxKvType::BF16>(
            q_idx, w_idx, idx_k_cache, nullptr, score_scratch,
            pos_start, T, max_kv, idx_heads, idx_dim, w_scale, stream, use_tc, page_layout);
    }
    nc_dsa_topk_from_scores(score_scratch, max_kv, topk_out, pos_start, T, topk,
                            stream, topk_scratch, topk_scratch_stride, topk_scratch_slots);
}

void nc_dsa_indexer_topk_batch(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                               const NcDsaBatchArgs& args, int B,
                               float* score_scratch, int32_t* topk_out,
                               int idx_heads, int idx_dim, int topk,
                               cudaStream_t stream, uint32_t* topk_scratch,
                               size_t topk_scratch_stride,
                               NcIdxKvType idx_kv_type) {
    if (B <= 0) return;
    int max_kv = 0;
    NcInt8 kv_lens{};
    for (int b = 0; b < B; ++b) {
        kv_lens.v[b] = args.pos[b] + 1;
        if (kv_lens.v[b] > max_kv) max_kv = kv_lens.v[b];
    }
    if (max_kv <= topk) return;

    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    dim3 grid_sc((max_kv + 7) / 8, B);
    if (idx_kv_type == NcIdxKvType::Q8_0) {
        k_dsa_indexer_scores_vec_batch<NcIdxKvType::Q8_0><<<grid_sc, 128, 0, stream>>>(
            q_idx, w_idx, args, score_scratch, max_kv, idx_heads, topk, w_scale);
    } else {
        k_dsa_indexer_scores_vec_batch<NcIdxKvType::BF16><<<grid_sc, 128, 0, stream>>>(
            q_idx, w_idx, args, score_scratch, max_kv, idx_heads, topk, w_scale);
    }

    if (max_kv > 8192 && topk_scratch != nullptr &&
        ((topk_scratch_stride & 3u) == 0u) &&
        topk_scratch_stride >= nc_dsa_topk_scratch_row_u32(max_kv)) {
        NcInt32 kv_lens32{};
        for (int b = 0; b < B; ++b) kv_lens32.v[b] = kv_lens.v[b];
        int nb = (max_kv + 4095) / 4096;
        if (nb > 96) nb = 96;
        k_dsa_zero_hist12<<<dim3(4, B), 256, 0, stream>>>(kv_lens32, topk, topk_scratch, topk_scratch_stride, topk_out);
        k_dsa_hist12<<<dim3(nb, B), 256, 0, stream>>>(score_scratch, max_kv, kv_lens32, topk, topk_scratch, topk_scratch_stride);
        k_dsa_find_bin12<<<dim3(1, B), 256, 0, stream>>>(kv_lens32, topk, topk_scratch, topk_scratch_stride);
        k_dsa_emit12<<<dim3(nb, B), 256, 0, stream>>>(score_scratch, max_kv, kv_lens32, topk, topk_scratch, topk_scratch_stride, topk_out);
        k_dsa_finish12<<<dim3(1, B), 256, 0, stream>>>(score_scratch, max_kv, kv_lens32, topk, topk_scratch, topk_scratch_stride, topk_out);
    } else {
        k_dsa_radix_topk_batch<<<B, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, kv_lens, topk);
    }
}

template <NcKvType KV>
__device__ __forceinline__ void d_unpack_smem_kv8(const uint4* smem_row, int lane, float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = p01.x; out[1] = p01.y;
        out[2] = p23.x; out[3] = p23.y;
        out[4] = p45.x; out[5] = p45.y;
        out[6] = p67.x; out[7] = p67.y;
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// RDNA3 Wave32 WMMA BF16 16-Head Shared-KV MQA FlashAttention (head_dim=256, 16 Q heads = M=16 WMMA tile!)
// - 4 waves (128 threads) split D=256 into 4x64 slices; 30.2 KB LDS fits 2 CTAs/CU on gfx1100.
// - Each Q8_0/Q4_0/BF16 KV block of 32 dims is dequantized ONCE into LDS (16x fewer dequants than scalar MQA16!).
// - Replaces scalar FMA + warp_reduce_sum with native __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 for Q@K^T & P@V.
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
template <NcKvType KV>
__device__ __forceinline__ void d_unpack_kv32_to_bf16_lds(
    const uint8_t* __restrict__ k_bytes,
    const uint8_t* __restrict__ v_bytes,
    const NcDsaPageLayout& pl,
    int kv_pos, int kv_r, int blk,
    uint16_t* __restrict__ dst_k32,
    uint16_t (* __restrict__ dst_v_t)[16]) {
    const int d0 = blk << 5;
    if (kv_pos < 0) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<uint4*>(dst_k32 + u * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) dst_v_t[d0 + i][kv_r] = 0u;
        return;
    }
    constexpr size_t ROW_B = (KV == NcKvType::BF16) ? 512u : ((KV == NcKvType::Q8_0) ? 272u : 144u);
    const uint8_t* k_row = nc_dsa_row_cptr_k(k_bytes, pl, kv_pos, ROW_B);
    const uint8_t* v_row = nc_dsa_row_cptr_v(v_bytes, pl, kv_pos, ROW_B);
    if constexpr (KV == NcKvType::BF16) {
        const uint4* kp = reinterpret_cast<const uint4*>(k_row) + (blk << 2);
        const uint4* vp = reinterpret_cast<const uint4*>(v_row) + (blk << 2);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<uint4*>(dst_k32 + u * 8) = __ldg(kp + u);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 vv = __ldg(vp + u);
            const uint32_t w[4] = {vv.x, vv.y, vv.z, vv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst_v_t[d0 + u * 8 + j * 2 + 0][kv_r] = static_cast<uint16_t>(w[j] & 0xFFFFu);
                dst_v_t[d0 + u * 8 + j * 2 + 1][kv_r] = static_cast<uint16_t>(w[j] >> 16);
            }
        }
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* kb = k_row + blk * 34;
        const uint8_t* vb = v_row + blk * 34;
        const float kd = __half2float(__ushort_as_half(
            static_cast<uint16_t>(__ldg(kb)) | (static_cast<uint16_t>(__ldg(kb + 1)) << 8)));
        const float vd = __half2float(__ushort_as_half(
            static_cast<uint16_t>(__ldg(vb)) | (static_cast<uint16_t>(__ldg(vb + 1)) << 8)));
        const int8_t* kq = reinterpret_cast<const int8_t*>(kb + 2);
        const int8_t* vq = reinterpret_cast<const int8_t*>(vb + 2);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b0 = u * 8;
            const uint4 kv4 = make_uint4(
                nc_f32x2_to_bf162_bits(kd * static_cast<float>(__ldg(kq + b0 + 0)), kd * static_cast<float>(__ldg(kq + b0 + 1))),
                nc_f32x2_to_bf162_bits(kd * static_cast<float>(__ldg(kq + b0 + 2)), kd * static_cast<float>(__ldg(kq + b0 + 3))),
                nc_f32x2_to_bf162_bits(kd * static_cast<float>(__ldg(kq + b0 + 4)), kd * static_cast<float>(__ldg(kq + b0 + 5))),
                nc_f32x2_to_bf162_bits(kd * static_cast<float>(__ldg(kq + b0 + 6)), kd * static_cast<float>(__ldg(kq + b0 + 7))));
            *reinterpret_cast<uint4*>(dst_k32 + b0) = kv4;
        }
        #pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const uint32_t vp = nc_f32x2_to_bf162_bits(
                vd * static_cast<float>(__ldg(vq + i + 0)),
                vd * static_cast<float>(__ldg(vq + i + 1)));
            dst_v_t[d0 + i + 0][kv_r] = static_cast<uint16_t>(vp & 0xFFFFu);
            dst_v_t[d0 + i + 1][kv_r] = static_cast<uint16_t>(vp >> 16);
        }
    } else {
        const uint8_t* kb = k_row + blk * 18;
        const uint8_t* vb = v_row + blk * 18;
        const float kd = __half2float(__ushort_as_half(
            static_cast<uint16_t>(__ldg(kb)) | (static_cast<uint16_t>(__ldg(kb + 1)) << 8)));
        const float vd = __half2float(__ushort_as_half(
            static_cast<uint16_t>(__ldg(vb)) | (static_cast<uint16_t>(__ldg(vb + 1)) << 8)));
        const uint8_t* kq = kb + 2;
        const uint8_t* vq = vb + 2;
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const uint8_t b0 = __ldg(kq + i + 0);
            const uint8_t b1 = __ldg(kq + i + 1);
            const uint32_t lo = nc_f32x2_to_bf162_bits(
                kd * static_cast<float>((int)(b0 & 0xFu) - 8),
                kd * static_cast<float>((int)(b1 & 0xFu) - 8));
            const uint32_t hi = nc_f32x2_to_bf162_bits(
                kd * static_cast<float>((int)(b0 >> 4) - 8),
                kd * static_cast<float>((int)(b1 >> 4) - 8));
            dst_k32[i + 0]      = static_cast<uint16_t>(lo & 0xFFFFu);
            dst_k32[i + 1]      = static_cast<uint16_t>(lo >> 16);
            dst_k32[16 + i + 0] = static_cast<uint16_t>(hi & 0xFFFFu);
            dst_k32[16 + i + 1] = static_cast<uint16_t>(hi >> 16);

            const uint8_t vb0 = __ldg(vq + i + 0);
            const uint8_t vb1 = __ldg(vq + i + 1);
            const uint32_t vlo = nc_f32x2_to_bf162_bits(
                vd * static_cast<float>((int)(vb0 & 0xFu) - 8),
                vd * static_cast<float>((int)(vb1 & 0xFu) - 8));
            const uint32_t vhi = nc_f32x2_to_bf162_bits(
                vd * static_cast<float>((int)(vb0 >> 4) - 8),
                vd * static_cast<float>((int)(vb1 >> 4) - 8));
            dst_v_t[d0 + i + 0][kv_r]      = static_cast<uint16_t>(vlo & 0xFFFFu);
            dst_v_t[d0 + i + 1][kv_r]      = static_cast<uint16_t>(vlo >> 16);
            dst_v_t[d0 + 16 + i + 0][kv_r] = static_cast<uint16_t>(vhi & 0xFFFFu);
            dst_v_t[d0 + 16 + i + 1][kv_r] = static_cast<uint16_t>(vhi >> 16);
        }
    }
}
#endif

template <NcKvType KV>
__global__ void __launch_bounds__(128, 2)
k_mqa_attn_mqa16_wmma_gfx11(const __nv_bfloat16* __restrict__ q,
                            const void* __restrict__ k_cache,
                            const void* __restrict__ v_cache,
                            const int32_t* __restrict__ sparse_idx,
                            int topk,
                            __nv_bfloat16* __restrict__ direct_out,
                            float* __restrict__ partial_out,
                            float* __restrict__ partial_ml,
                            int pos_start, int n_heads, int n_splits,
                            NcDsaPageLayout pl) {
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
    const int n_hg    = n_heads >> 4;
    const int t_idx   = blockIdx.x / n_hg;
    const int hg      = blockIdx.x % n_hg;
    const int sp      = blockIdx.y;
    const int tid     = threadIdx.x;  // 0..127
    const int wid     = tid >> 5;     // 0..3 (each wave owns 64 of 256 dims)
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    const int kv_len = sparse_idx ? topk : (pos_start + t_idx + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ __align__(16) uint16_t s_Q[16][264];
    __shared__ __align__(16) uint16_t s_K[16][264];
    __shared__ __align__(16) uint16_t s_V_T[256][16];
    __shared__ float s_part[4][16][17];
    __shared__ __align__(16) uint16_t s_P[16][16];
    __shared__ int32_t s_pos[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    // Load and pre-scale Q[16][256] by 1/sqrt(256) = 1/16 (exact exponent shift in BF16)
    const float scale = 1.0f / 16.0f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int h_loc = idx >> 5;
        const int d8    = idx & 31;
        const uint4 qb  = __ldg(reinterpret_cast<const uint4*>(
            q + ((int64_t)t_idx * n_heads + hg * 16 + h_loc) * 256) + d8);
        const float2 p01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(qb.w);
        *reinterpret_cast<uint4*>(&s_Q[h_loc][d8 << 3]) = make_uint4(
            nc_f32x2_to_bf162_bits(p01.x * scale, p01.y * scale),
            nc_f32x2_to_bf162_bits(p23.x * scale, p23.y * scale),
            nc_f32x2_to_bf162_bits(p45.x * scale, p45.y * scale),
            nc_f32x2_to_bf162_bits(p67.x * scale, p67.y * scale));
    }
    __syncthreads();

    nc_f32x8 o0 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o1 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o2 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32_t* sp_row  = sparse_idx ? (sparse_idx + (int64_t)t_idx * topk) : nullptr;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);
    const int kv_r   = tid >> 3;  // 0..15
    const int blk    = tid & 7;   // 0..7 (32 dims each)
    const int d_base = wid * 64;

    for (int base = i0; base < i1; base += 16) {
        const int cnt = min(16, i1 - base);
        const int kv_pos = (kv_r < cnt) ? (sp_row ? __ldg(sp_row + base + kv_r) : (base + kv_r)) : -1;
        if (blk == 0) s_pos[kv_r] = kv_pos;
        d_unpack_kv32_to_bf16_lds<KV>(k_bytes, v_bytes, pl, kv_pos, kv_r, blk, &s_K[kv_r][blk << 5], s_V_T);
        __syncthreads();

        // Phase 1: Q[16, 64] @ K[16, 64]^T per wave (4 WMMAs/wave)
        nc_f32x8 qk = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            const nc_bf16x16 qa = nc_load_bf16x16_lds(&s_Q[lane_lo][d_base + k]);
            const nc_bf16x16 kb = nc_load_bf16x16_lds(&s_K[lane_lo][d_base + k]);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa, kb, qk);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_part[wid][2 * i + lane_hi][lane_lo] = qk[i];
        }
        __syncthreads();

        // Phase 2: Parallel online softmax (16 heads x 8 threads/head)
        {
            const int h   = tid >> 3;
            const int sub = tid & 7;
            const int j0  = sub * 2;
            const int j1  = j0 + 1;
            const bool v0 = (s_pos[j0] >= 0);
            const bool v1 = (s_pos[j1] >= 0);
            const float sc0 = v0 ? (s_part[0][h][j0] + s_part[1][h][j0] + s_part[2][h][j0] + s_part[3][h][j0]) : -FLT_MAX;
            const float sc1 = v1 ? (s_part[0][h][j1] + s_part[1][h][j1] + s_part[2][h][j1] + s_part[3][h][j1]) : -FLT_MAX;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

            const float old_m = s_m[h];
            const float new_m = fmaxf(old_m, tmax);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
            if (new_m > -FLT_MAX) {
                alpha = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
                p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
                p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
            }
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);

            const uint32_t p01 = nc_f32x2_to_bf162_bits(p0, p1);
            s_P[h][j0] = static_cast<uint16_t>(p01 & 0xFFFFu);
            s_P[h][j1] = static_cast<uint16_t>(p01 >> 16);
            if (sub == 0) {
                s_m[h] = new_m;
                s_l[h] = fmaf(s_l[h], alpha, tsum);
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // Phase 3: O = alpha * O + P[16, 16] @ V[16, 64] (4 WMMAs/wave)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = s_alpha[2 * i + lane_hi];
            o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
        }
        const nc_bf16x16 p_frag = nc_load_bf16x16_lds(&s_P[lane_lo][0]);
        const nc_bf16x16 v0 = nc_load_bf16x16_lds(&s_V_T[d_base +  0 + lane_lo][0]);
        const nc_bf16x16 v1 = nc_load_bf16x16_lds(&s_V_T[d_base + 16 + lane_lo][0]);
        const nc_bf16x16 v2 = nc_load_bf16x16_lds(&s_V_T[d_base + 32 + lane_lo][0]);
        const nc_bf16x16 v3 = nc_load_bf16x16_lds(&s_V_T[d_base + 48 + lane_lo][0]);
        o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v0, o0);
        o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v1, o1);
        o2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v2, o2);
        o3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v3, o3);
        __syncthreads();
    }

    if (n_splits == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = 2 * i + lane_hi;
            const int th    = t_idx * n_heads + hg * 16 + h_loc;
            const float inv_l = (s_l[h_loc] > 0.0f) ? (1.0f / s_l[h_loc]) : 0.0f;
            __nv_bfloat16* row_out = direct_out + (int64_t)th * 256 + d_base + lane_lo;
            row_out[0]  = nc_f32_to_bf16_dev(o0[i] * inv_l);
            row_out[16] = nc_f32_to_bf16_dev(o1[i] * inv_l);
            row_out[32] = nc_f32_to_bf16_dev(o2[i] * inv_l);
            row_out[48] = nc_f32_to_bf16_dev(o3[i] * inv_l);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = 2 * i + lane_hi;
            const int th    = t_idx * n_heads + hg * 16 + h_loc;
            float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + d_base + lane_lo;
            po[0]  = o0[i];
            po[16] = o1[i];
            po[32] = o2[i];
            po[48] = o3[i];
        }
        if (tid < 16) {
            const int th = t_idx * n_heads + hg * 16 + tid;
            const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = s_m[tid];
            partial_ml[ml_idx + 1] = s_l[tid];
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk;
    (void)direct_out; (void)partial_out; (void)partial_ml;
    (void)pos_start; (void)n_heads; (void)n_splits; (void)pl;
#endif
}

static bool nc_hip_mqa_wmma_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_HIP_MQA_WMMA");
        if (!v || !v[0]) return true; // default ON on gfx1100 once verified
        return v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

static bool nc_hip_mqa_wmma_dec_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_HIP_MQA_WMMA_DEC");
        // Phase 10C measured on gfx1100: 2.53x faster unit MQA (1.116->0.441ms), -12.7% full-model
        // DsaIdxAttn (1.648->1.438ms/step), +4.5 tok/s unprofiled d=1, identical B=1/B=4 parity_hash.
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

static bool nc_mqa_high_split_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_MQA_HIGH_SPLIT");
#if defined(STRATA_USE_HIP)
        if (!v || !v[0]) return true; // 64/32/21/16 splits saturate 96 CUs on gfx1100
#else
        if (!v || !v[0]) return false;
#endif
        return v[0] != '0';
    }();
    return on;
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV>
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const void* __restrict__ k_cache,
                 const void* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits,
                 NcDsaPageLayout pl) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            if (!is_v_loader) {
                const uint8_t* kr = nc_dsa_row_cptr_k(k_bytes, pl, kv_pos, (size_t)ROW_BYTES);
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(kr) + ld_d8);
            } else {
                const uint8_t* vr = nc_dsa_row_cptr_v(v_bytes, pl, kv_pos, (size_t)ROW_BYTES);
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(vr) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__device__ __forceinline__ float d_load_kv_elem(const void* cache, const NcDsaPageLayout& pl, bool is_v,
                                                int kv_pos, int d, int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        const size_t row_b = (size_t)head_dim * sizeof(__nv_bfloat16);
        const uint8_t* row = is_v ? nc_dsa_row_cptr_v(cache, pl, kv_pos, row_b)
                                  : nc_dsa_row_cptr_k(cache, pl, kv_pos, row_b);
        return nc_bf16_to_f32_dev(reinterpret_cast<const __nv_bfloat16*>(row)[d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const size_t row_b = (size_t)(head_dim >> 5) * 34u;
        const uint8_t* row = is_v ? nc_dsa_row_cptr_v(cache, pl, kv_pos, row_b)
                                  : nc_dsa_row_cptr_k(cache, pl, kv_pos, row_b);
        const uint8_t* bp = row + blk * 34;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const size_t row_b = (size_t)(head_dim >> 5) * 18u;
        const uint8_t* row = is_v ? nc_dsa_row_cptr_v(cache, pl, kv_pos, row_b)
                                  : nc_dsa_row_cptr_k(cache, pl, kv_pos, row_b);
        const uint8_t* bp = row + blk * 18;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits,
                                 NcDsaPageLayout pl) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, pl, false, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, pl, true, kv_pos, d, 256);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_heads, int head_dim, int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot,
                                 size_t cs, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * head_dim + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * head_dim + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int t = th / n_heads;
        const int h = th % n_heads;
        const int col = h * head_dim + d;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, d & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type,
                      NcDsaPageLayout page_layout) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (nc_mqa_high_split_enabled()) {
            if (T == 1 && max_kv >= 512) n_splits = 64;
            else if (T == 2 && max_kv >= 256) n_splits = 32;
            else if (T == 3 && max_kv >= 256) n_splits = 21;
            else if (T <= 4 && max_kv >= 256) n_splits = 16;
            else if (T <= 8 && max_kv >= 256) n_splits = 8;
            else if (T <= 16 && max_kv >= 512) n_splits = 4;
        } else {
            if (T == 1 && max_kv >= 512) n_splits = 32;
            else if (T <= 4 && max_kv >= 256) n_splits = 16;
            else if (T <= 8 && max_kv >= 256) n_splits = 8;
            else if (T <= 16 && max_kv >= 512) n_splits = 4;
        }
        dim3 grid(T * (n_heads >> 4), n_splits);
#if defined(STRATA_USE_HIP)
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        const bool use_wmma_mqa = nc_hip_has_gfx11_wmma(cur_dev) && (max_kv >= 32) &&
                                  ((T >= 8 && nc_hip_mqa_wmma_enabled()) ||
                                   (T < 8 && nc_hip_mqa_wmma_dec_enabled()));
        if (use_wmma_mqa) {
            if (kv_type == NcKvType::BF16) {
                k_mqa_attn_mqa16_wmma_gfx11<NcKvType::BF16><<<grid, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
            } else if (kv_type == NcKvType::Q8_0) {
                k_mqa_attn_mqa16_wmma_gfx11<NcKvType::Q8_0><<<grid, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
            } else {
                k_mqa_attn_mqa16_wmma_gfx11<NcKvType::Q4_0><<<grid, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
            }
        } else
#endif
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
        } else {
            k_mqa_attn_mqa16<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_heads, 256, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot,
                fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
                fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, page_layout);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 8 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_heads, head_dim, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
        fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// Multi-slot batched 16-Warp Shared-KV MQA FlashAttention across B<=6 independent slots
template <NcKvType KV>
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16_batch(const __nv_bfloat16* __restrict__ q,
                       NcDsaBatchArgs args,
                       const int32_t* __restrict__ sparse_idx,
                       int topk,
                       __nv_bfloat16* __restrict__ direct_out,
                       float* __restrict__ partial_out,
                       float* __restrict__ partial_ml,
                       int n_heads, int n_splits) {
    const int n_hg = n_heads >> 4;
    const int b    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = hg * 16 + wid;
    const int th   = b * n_heads + h;

    const int pos_b       = args.pos[b];
    const bool use_sparse = (sparse_idx != nullptr) && (pos_b + 1 > topk);
    const int kv_len      = use_sparse ? topk : (pos_b + 1);
    const int chunk       = (kv_len + n_splits - 1) / n_splits;
    const int i0          = sp * chunk;
    const int i1          = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16;
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = use_sparse ? (sparse_idx + (int64_t)b * topk) : nullptr;
    const int is_v_loader = tid >> 8;
    const int ld_tk       = (tid >> 5) & 7;
    const int ld_d8       = tid & 31;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(args.k_cache[b]);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(args.v_cache[b]);
    const NcDsaPageLayout pl{args.page_ptrs[b], args.off_v, args.off_ik, args.off_isc};

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            if (!is_v_loader) {
                const uint8_t* kr = nc_dsa_row_cptr_k(k_bytes, pl, kv_pos, (size_t)ROW_BYTES);
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(kr) + ld_d8);
            } else {
                const uint8_t* vr = nc_dsa_row_cptr_v(v_bytes, pl, kv_pos, (size_t)ROW_BYTES);
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(vr) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split_batch(const __nv_bfloat16* __restrict__ q,
                                       NcDsaBatchArgs args,
                                       const int32_t* __restrict__ sparse_idx,
                                       int topk,
                                       float* __restrict__ partial_out,
                                       float* __restrict__ partial_ml,
                                       int n_heads, int head_dim, int n_splits) {
    const int th   = blockIdx.x;
    const int sp   = blockIdx.y;
    const int b    = th / n_heads;
    const int d    = threadIdx.x;
    const int lane = d & 31;
    const int wid  = d >> 5;

    const int pos_b       = args.pos[b];
    const bool use_sparse = (sparse_idx != nullptr) && (pos_b + 1 > topk);
    const int kv_len      = use_sparse ? topk : (pos_b + 1);
    const int chunk       = (kv_len + n_splits - 1) / n_splits;
    const int i0          = sp * chunk;
    const int i1          = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf((float)head_dim);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * head_dim + d]) * scale;
    const int n_warps = head_dim >> 5;
    const NcDsaPageLayout pl{args.page_ptrs[b], args.off_v, args.off_ik, args.off_isc};

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = use_sparse ? (sparse_idx + (int64_t)b * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(args.k_cache[b], pl, false, kv_pos, d, head_dim);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = 0.0f;
        for (int w = 0; w < n_warps; ++w) qk += s_dot[w];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(args.v_cache[b], pl, true, kv_pos, d, head_dim);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * head_dim + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

// Multi-slot batched RDNA3 Wave32 WMMA BF16 16-Head Shared-KV MQA FlashAttention (B<=6 independent slots)
template <NcKvType KV>
__global__ void __launch_bounds__(128, 2)
k_mqa_attn_mqa16_wmma_gfx11_batch(const __nv_bfloat16* __restrict__ q,
                                  NcDsaBatchArgs args,
                                  const int32_t* __restrict__ sparse_idx,
                                  int topk,
                                  __nv_bfloat16* __restrict__ direct_out,
                                  float* __restrict__ partial_out,
                                  float* __restrict__ partial_ml,
                                  int n_heads, int n_splits) {
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
    const int n_hg    = n_heads >> 4;
    const int b       = blockIdx.x / n_hg;
    const int hg      = blockIdx.x % n_hg;
    const int sp      = blockIdx.y;
    const int tid     = threadIdx.x;  // 0..127
    const int wid     = tid >> 5;     // 0..3
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    const int pos_b       = args.pos[b];
    const bool use_sparse = (sparse_idx != nullptr) && (pos_b + 1 > topk);
    const int kv_len      = use_sparse ? topk : (pos_b + 1);
    const int chunk       = (kv_len + n_splits - 1) / n_splits;
    const int i0          = sp * chunk;
    const int i1          = min(i0 + chunk, kv_len);

    __shared__ __align__(16) uint16_t s_Q[16][264];
    __shared__ __align__(16) uint16_t s_K[16][264];
    __shared__ __align__(16) uint16_t s_V_T[256][16];
    __shared__ float s_part[4][16][17];
    __shared__ __align__(16) uint16_t s_P[16][16];
    __shared__ int32_t s_pos[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    const float scale = 1.0f / 16.0f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int h_loc = idx >> 5;
        const int d8    = idx & 31;
        const uint4 qb  = __ldg(reinterpret_cast<const uint4*>(
            q + ((int64_t)b * n_heads + hg * 16 + h_loc) * 256) + d8);
        const float2 p01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(qb.w);
        *reinterpret_cast<uint4*>(&s_Q[h_loc][d8 << 3]) = make_uint4(
            nc_f32x2_to_bf162_bits(p01.x * scale, p01.y * scale),
            nc_f32x2_to_bf162_bits(p23.x * scale, p23.y * scale),
            nc_f32x2_to_bf162_bits(p45.x * scale, p45.y * scale),
            nc_f32x2_to_bf162_bits(p67.x * scale, p67.y * scale));
    }
    __syncthreads();

    nc_f32x8 o0 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o1 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o2 = {0, 0, 0, 0, 0, 0, 0, 0};
    nc_f32x8 o3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32_t* sp_row  = use_sparse ? (sparse_idx + (int64_t)b * topk) : nullptr;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(args.k_cache[b]);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(args.v_cache[b]);
    const NcDsaPageLayout pl{args.page_ptrs[b], args.off_v, args.off_ik, args.off_isc};
    const int kv_r   = tid >> 3;
    const int blk    = tid & 7;
    const int d_base = wid * 64;

    for (int base = i0; base < i1; base += 16) {
        const int cnt = min(16, i1 - base);
        const int kv_pos = (kv_r < cnt) ? (sp_row ? __ldg(sp_row + base + kv_r) : (base + kv_r)) : -1;
        if (blk == 0) s_pos[kv_r] = kv_pos;
        d_unpack_kv32_to_bf16_lds<KV>(k_bytes, v_bytes, pl, kv_pos, kv_r, blk, &s_K[kv_r][blk << 5], s_V_T);
        __syncthreads();

        nc_f32x8 qk = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            const nc_bf16x16 qa = nc_load_bf16x16_lds(&s_Q[lane_lo][d_base + k]);
            const nc_bf16x16 kb = nc_load_bf16x16_lds(&s_K[lane_lo][d_base + k]);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa, kb, qk);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_part[wid][2 * i + lane_hi][lane_lo] = qk[i];
        }
        __syncthreads();

        {
            const int h   = tid >> 3;
            const int sub = tid & 7;
            const int j0  = sub * 2;
            const int j1  = j0 + 1;
            const bool v0 = (s_pos[j0] >= 0);
            const bool v1 = (s_pos[j1] >= 0);
            const float sc0 = v0 ? (s_part[0][h][j0] + s_part[1][h][j0] + s_part[2][h][j0] + s_part[3][h][j0]) : -FLT_MAX;
            const float sc1 = v1 ? (s_part[0][h][j1] + s_part[1][h][j1] + s_part[2][h][j1] + s_part[3][h][j1]) : -FLT_MAX;
            float tmax = fmaxf(sc0, sc1);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

            const float old_m = s_m[h];
            const float new_m = fmaxf(old_m, tmax);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
            if (new_m > -FLT_MAX) {
                alpha = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m);
                p0 = v0 ? __expf(sc0 - new_m) : 0.0f;
                p1 = v1 ? __expf(sc1 - new_m) : 0.0f;
            }
            float tsum = p0 + p1;
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);

            const uint32_t p01 = nc_f32x2_to_bf162_bits(p0, p1);
            s_P[h][j0] = static_cast<uint16_t>(p01 & 0xFFFFu);
            s_P[h][j1] = static_cast<uint16_t>(p01 >> 16);
            if (sub == 0) {
                s_m[h] = new_m;
                s_l[h] = fmaf(s_l[h], alpha, tsum);
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = s_alpha[2 * i + lane_hi];
            o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
        }
        const nc_bf16x16 p_frag = nc_load_bf16x16_lds(&s_P[lane_lo][0]);
        const nc_bf16x16 v0 = nc_load_bf16x16_lds(&s_V_T[d_base +  0 + lane_lo][0]);
        const nc_bf16x16 v1 = nc_load_bf16x16_lds(&s_V_T[d_base + 16 + lane_lo][0]);
        const nc_bf16x16 v2 = nc_load_bf16x16_lds(&s_V_T[d_base + 32 + lane_lo][0]);
        const nc_bf16x16 v3 = nc_load_bf16x16_lds(&s_V_T[d_base + 48 + lane_lo][0]);
        o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v0, o0);
        o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v1, o1);
        o2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v2, o2);
        o3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v3, o3);
        __syncthreads();
    }

    if (n_splits == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = 2 * i + lane_hi;
            const int th    = b * n_heads + hg * 16 + h_loc;
            const float inv_l = (s_l[h_loc] > 0.0f) ? (1.0f / s_l[h_loc]) : 0.0f;
            __nv_bfloat16* row_out = direct_out + (int64_t)th * 256 + d_base + lane_lo;
            row_out[0]  = nc_f32_to_bf16_dev(o0[i] * inv_l);
            row_out[16] = nc_f32_to_bf16_dev(o1[i] * inv_l);
            row_out[32] = nc_f32_to_bf16_dev(o2[i] * inv_l);
            row_out[48] = nc_f32_to_bf16_dev(o3[i] * inv_l);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h_loc = 2 * i + lane_hi;
            const int th    = b * n_heads + hg * 16 + h_loc;
            float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + d_base + lane_lo;
            po[0]  = o0[i];
            po[16] = o1[i];
            po[32] = o2[i];
            po[48] = o3[i];
        }
        if (tid < 16) {
            const int th = b * n_heads + hg * 16 + tid;
            const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = s_m[tid];
            partial_ml[ml_idx + 1] = s_l[tid];
        }
    }
#else
    (void)q; (void)args; (void)sparse_idx; (void)topk;
    (void)direct_out; (void)partial_out; (void)partial_ml;
    (void)n_heads; (void)n_splits;
#endif
}

void nc_mqa_attention_batch(const __nv_bfloat16* q,
                            const NcDsaBatchArgs& args, int B,
                            const int32_t* sparse_idx, int topk,
                            __nv_bfloat16* out,
                            float* split_out_scratch, float* split_ml_scratch,
                            int n_heads, int head_dim,
                            cudaStream_t stream,
                            uint8_t* out_act_q8,
                            NcKvType kv_type) {
    if (B <= 0) return;
    int max_kv = 0;
    for (int b = 0; b < B; ++b) {
        const bool sp = (sparse_idx != nullptr) && (args.pos[b] + 1 > topk);
        const int kv = sp ? topk : (args.pos[b] + 1);
        if (kv > max_kv) max_kv = kv;
    }
    const int K_tot = n_heads * head_dim;
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (nc_mqa_high_split_enabled()) {
            if (B == 1 && max_kv >= 512) n_splits = 64;
            else if (B == 2 && max_kv >= 256) n_splits = 32;
            else if (B == 3 && max_kv >= 256) n_splits = 21;
            else if (B <= 4 && max_kv >= 256) n_splits = 16;
            else if (B <= 6 && max_kv >= 256) n_splits = 10;
            else if (B <= 8 && max_kv >= 256) n_splits = 8;
        } else {
            if (B == 1 && max_kv >= 512) n_splits = 32;
            else if (B <= 4 && max_kv >= 256) n_splits = 16;
            else if (B <= 8 && max_kv >= 256) n_splits = 8;
        }
        dim3 grid(B * (n_heads >> 4), n_splits);
#if defined(STRATA_USE_HIP)
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        const bool use_wmma_b = nc_hip_mqa_wmma_dec_enabled() && nc_hip_has_gfx11_wmma(cur_dev) && (max_kv >= 32);
        if (use_wmma_b) {
            if (kv_type == NcKvType::BF16) {
                k_mqa_attn_mqa16_wmma_gfx11_batch<NcKvType::BF16><<<grid, 128, 0, stream>>>(
                    q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
            } else if (kv_type == NcKvType::Q8_0) {
                k_mqa_attn_mqa16_wmma_gfx11_batch<NcKvType::Q8_0><<<grid, 128, 0, stream>>>(
                    q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
            } else {
                k_mqa_attn_mqa16_wmma_gfx11_batch<NcKvType::Q4_0><<<grid, 128, 0, stream>>>(
                    q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
            }
        } else
#endif
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16_batch<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16_batch<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
        } else {
            k_mqa_attn_mqa16_batch<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, args, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, n_heads, n_splits);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && B <= 8);
            k_mqa_attn_merge<<<B * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_heads, 256, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot,
                fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
                fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (B <= 4 && max_kv >= 128) n_splits = 8;
    else if (B <= 8 && max_kv >= 256) n_splits = 4;

    dim3 grid(B * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split_batch<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, args, sparse_idx, topk, split_out_scratch, split_ml_scratch, n_heads, head_dim, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split_batch<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, args, sparse_idx, topk, split_out_scratch, split_ml_scratch, n_heads, head_dim, n_splits);
    } else {
        k_mqa_attn_split_batch<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, args, sparse_idx, topk, split_out_scratch, split_ml_scratch, n_heads, head_dim, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && B <= 8 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<B * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_heads, head_dim, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0,
        fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space,
                                      const int32_t* __restrict__ allowed_slots) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    const bool ok0 = (e0 < E) && (allowed_slots == nullptr || allowed_slots[e0] >= 0);
    const bool ok1 = (e1 < E) && (allowed_slots == nullptr || allowed_slots[e1] >= 0);
    int32_t id0 = ok0 ? e0 : 0x7FFFFFFF;
    int32_t id1 = ok1 ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (ok0) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b));
    }
    if (ok1) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b));
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        __syncthreads();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                const bool valid_win = (wi >= 0 && wi < E);
                ids[k] = valid_win ? wi : 0;
                const float safe_ws = valid_win ? ws : 0.0f;
                s_out_w[k] = safe_ws;
                sum_w += safe_ws;
            }
        }
        __syncthreads();

        int32_t win = s_win;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream,
                        const int32_t* allowed_slots) {
    k_moe_router_topk_par<<<T, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space, allowed_slots);
}

// ============================================================================
// 6b. Roofline 128-bit uint4 + 2KB LDS 256-Entry Pair-LUT + 2-Row Activation-Reuse MXFP4 Experts
//     - Zero constant-memory serialization: 128 threads init 256-entry float2 pair LUT (2 KB LDS)
//       in 2 cycles -> 1 ds_read_b64 decodes 2 E2M1 weights instead of 16 VALU ops (bit-exact!)
//     - 2-row activation reuse: BF16->F32 unpack amortized across 2 adjacent rows
//     - By-value kernarg overload eliminates WDDM SDMA copies AND uncached PCIe packet reads!
// ============================================================================
__global__ void k_copy_u4(uint4* __restrict__ dst, const uint4* __restrict__ src, int n_u4) {
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void nc_copy_u4(void* dst, const void* src, int n_u4, cudaStream_t stream) {
    if (n_u4 <= 0) return;
    k_copy_u4<<<1, 128, 0, stream>>>(
        reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), n_u4);
}

static bool nc_hip_vdot2_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_HIP_VDOT2");
        if (!v || !v[0]) return false; // opt-in: measured -7% slower on gfx1100 (VOP3P blocks VOPD dual-issue)
        return v[0] != '0';
    }();
    return on && current_hip_has_gfx11_wmma();
#else
    return false;
#endif
}

__device__ __forceinline__ void init_e2m1_pair_lut_128(float2* s_lut) {
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_lut[i] = make_float2(d_e2m1_2x_reg(static_cast<uint32_t>(i & 15)),
                               d_e2m1_2x_reg(static_cast<uint32_t>(i >> 4)));
    }
}

__device__ __forceinline__ uint32_t d_e2m1_2x_bf16_u16(uint32_t nib) {
    // 2 * E2M1(nib) in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12} has <=4 mantissa bits -> exact in BF16!
    return __float_as_uint(d_e2m1_2x_reg(nib)) >> 16;
}

__device__ __forceinline__ void init_e2m1_pair_lut_128(uint32_t* s_lut_bf16) {
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 128) {
        const uint32_t lo = d_e2m1_2x_bf16_u16(static_cast<uint32_t>(i & 15));
        const uint32_t hi = d_e2m1_2x_bf16_u16(static_cast<uint32_t>(i >> 4));
        s_lut_bf16[i] = lo | (hi << 16);
    }
}

__device__ __forceinline__ float nc_fdot2_bf16(uint32_t a_bf16x2, uint32_t b_bf16x2, float c) {
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
    asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(c) : "v"(a_bf16x2), "v"(b_bf16x2));
    return c;
#else
    float2 fa = nc_bf162_to_f32x2_dev(a_bf16x2);
    float2 fb = nc_bf162_to_f32x2_dev(b_bf16x2);
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, c));
#endif
}

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8_lut(uint32_t packed, uint4 xv, const float2* s_lut) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float2 w0 = s_lut[packed & 0xFFu];
    float2 w1 = s_lut[(packed >> 8) & 0xFFu];
    float2 w2 = s_lut[(packed >> 16) & 0xFFu];
    float2 w3 = s_lut[packed >> 24];
    float s = w0.x * x0.x;
    s = fmaf(w0.y, x0.y, s);
    s = fmaf(w1.x, x1.x, s);
    s = fmaf(w1.y, x1.y, s);
    s = fmaf(w2.x, x2.x, s);
    s = fmaf(w2.y, x2.y, s);
    s = fmaf(w3.x, x3.x, s);
    s = fmaf(w3.y, x3.y, s);
    return s;
}

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8_lut(uint32_t packed, uint4 xv, const uint32_t* s_lut) {
    float s = 0.0f;
    s = nc_fdot2_bf16(s_lut[packed & 0xFFu],         xv.x, s);
    s = nc_fdot2_bf16(s_lut[(packed >> 8) & 0xFFu],  xv.y, s);
    s = nc_fdot2_bf16(s_lut[(packed >> 16) & 0xFFu], xv.z, s);
    s = nc_fdot2_bf16(s_lut[packed >> 24],           xv.w, s);
    return s;
}

__device__ __forceinline__ void dot8_mxfp4_2rows_lut(
    uint32_t p0, uint32_t p1, uint4 xv, const float2* s_lut, float& b0, float& b1) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float2 a0 = s_lut[p0 & 0xFFu];
    float2 a1 = s_lut[(p0 >> 8) & 0xFFu];
    float2 a2 = s_lut[(p0 >> 16) & 0xFFu];
    float2 a3 = s_lut[p0 >> 24];
    float s0 = a0.x * x0.x;
    s0 = fmaf(a0.y, x0.y, s0);
    s0 = fmaf(a1.x, x1.x, s0);
    s0 = fmaf(a1.y, x1.y, s0);
    s0 = fmaf(a2.x, x2.x, s0);
    s0 = fmaf(a2.y, x2.y, s0);
    s0 = fmaf(a3.x, x3.x, s0);
    s0 = fmaf(a3.y, x3.y, s0);
    b0 += s0;
    float2 c0 = s_lut[p1 & 0xFFu];
    float2 c1 = s_lut[(p1 >> 8) & 0xFFu];
    float2 c2 = s_lut[(p1 >> 16) & 0xFFu];
    float2 c3 = s_lut[p1 >> 24];
    float s1 = c0.x * x0.x;
    s1 = fmaf(c0.y, x0.y, s1);
    s1 = fmaf(c1.x, x1.x, s1);
    s1 = fmaf(c1.y, x1.y, s1);
    s1 = fmaf(c2.x, x2.x, s1);
    s1 = fmaf(c2.y, x2.y, s1);
    s1 = fmaf(c3.x, x3.x, s1);
    s1 = fmaf(c3.y, x3.y, s1);
    b1 += s1;
}

__device__ __forceinline__ void dot8_mxfp4_2rows_lut(
    uint32_t p0, uint32_t p1, uint4 xv, const uint32_t* s_lut, float& b0, float& b1) {
    uint32_t a0 = s_lut[p0 & 0xFFu];
    uint32_t a1 = s_lut[(p0 >> 8) & 0xFFu];
    uint32_t a2 = s_lut[(p0 >> 16) & 0xFFu];
    uint32_t a3 = s_lut[p0 >> 24];
    b0 = nc_fdot2_bf16(a0, xv.x, b0);
    b0 = nc_fdot2_bf16(a1, xv.y, b0);
    b0 = nc_fdot2_bf16(a2, xv.z, b0);
    b0 = nc_fdot2_bf16(a3, xv.w, b0);
    uint32_t c0 = s_lut[p1 & 0xFFu];
    uint32_t c1 = s_lut[(p1 >> 8) & 0xFFu];
    uint32_t c2 = s_lut[(p1 >> 16) & 0xFFu];
    uint32_t c3 = s_lut[p1 >> 24];
    b1 = nc_fdot2_bf16(c0, xv.x, b1);
    b1 = nc_fdot2_bf16(c1, xv.y, b1);
    b1 = nc_fdot2_bf16(c2, xv.z, b1);
    b1 = nc_fdot2_bf16(c3, xv.w, b1);
}

__device__ __forceinline__ void dot8_mxfp4_4rows_lut(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint4 xv,
    const float2* s_lut, float& b0, float& b1, float& b2, float& b3) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    auto acc_row = [&](uint32_t p, float& b) {
        float2 w0 = s_lut[p & 0xFFu];
        float2 w1 = s_lut[(p >> 8) & 0xFFu];
        float2 w2 = s_lut[(p >> 16) & 0xFFu];
        float2 w3 = s_lut[p >> 24];
        float s = w0.x * x0.x;
        s = fmaf(w0.y, x0.y, s);
        s = fmaf(w1.x, x1.x, s); s = fmaf(w1.y, x1.y, s);
        s = fmaf(w2.x, x2.x, s); s = fmaf(w2.y, x2.y, s);
        s = fmaf(w3.x, x3.x, s); s = fmaf(w3.y, x3.y, s);
        b += s;
    };
    acc_row(p0, b0); acc_row(p1, b1); acc_row(p2, b2); acc_row(p3, b3);
}

__device__ __forceinline__ void dot8_mxfp4_4rows_lut(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint4 xv,
    const uint32_t* s_lut, float& b0, float& b1, float& b2, float& b3) {
    b0 = nc_fdot2_bf16(s_lut[p0 & 0xFFu],         xv.x, b0);
    b0 = nc_fdot2_bf16(s_lut[(p0 >> 8) & 0xFFu],  xv.y, b0);
    b0 = nc_fdot2_bf16(s_lut[(p0 >> 16) & 0xFFu], xv.z, b0);
    b0 = nc_fdot2_bf16(s_lut[p0 >> 24],           xv.w, b0);
    b1 = nc_fdot2_bf16(s_lut[p1 & 0xFFu],         xv.x, b1);
    b1 = nc_fdot2_bf16(s_lut[(p1 >> 8) & 0xFFu],  xv.y, b1);
    b1 = nc_fdot2_bf16(s_lut[(p1 >> 16) & 0xFFu], xv.z, b1);
    b1 = nc_fdot2_bf16(s_lut[p1 >> 24],           xv.w, b1);
    b2 = nc_fdot2_bf16(s_lut[p2 & 0xFFu],         xv.x, b2);
    b2 = nc_fdot2_bf16(s_lut[(p2 >> 8) & 0xFFu],  xv.y, b2);
    b2 = nc_fdot2_bf16(s_lut[(p2 >> 16) & 0xFFu], xv.z, b2);
    b2 = nc_fdot2_bf16(s_lut[p2 >> 24],           xv.w, b2);
    b3 = nc_fdot2_bf16(s_lut[p3 & 0xFFu],         xv.x, b3);
    b3 = nc_fdot2_bf16(s_lut[(p3 >> 8) & 0xFFu],  xv.y, b3);
    b3 = nc_fdot2_bf16(s_lut[(p3 >> 16) & 0xFFu], xv.z, b3);
    b3 = nc_fdot2_bf16(s_lut[p3 >> 24],           xv.w, b3);
}

template <typename LutT>
__device__ __forceinline__ float dot32_mxfp4_bf16_lut(uint4 wv, float sc_half, const uint4* x_blk4, const LutT* s_lut) {
    float b = dot8_mxfp4_2x_bf16x8_lut(wv.x, __ldg(x_blk4 + 0), s_lut)
            + dot8_mxfp4_2x_bf16x8_lut(wv.y, __ldg(x_blk4 + 1), s_lut)
            + dot8_mxfp4_2x_bf16x8_lut(wv.z, __ldg(x_blk4 + 2), s_lut)
            + dot8_mxfp4_2x_bf16x8_lut(wv.w, __ldg(x_blk4 + 3), s_lut);
    return b * sc_half;
}

template <typename LutT>
__device__ __forceinline__ void mxfp4_w1_batched_body(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* w1_ptr, const uint8_t* s1_ptr, int tok, int task_i,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    const LutT* s_lut) {
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (32 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row0     = blockIdx.x * 32 + sub_wid * 2;
    if (row0 >= inter_dim) return;
    const int row1     = row0 + 1;
    const bool has1    = (row1 < inter_dim);

    const int n_blocks = latent_dim >> 5;
    const int64_t rstride_p = latent_dim >> 1;
    const uint4* wp0 = reinterpret_cast<const uint4*>(w1_ptr + (int64_t)row0 * rstride_p);
    const uint8_t* sp0 = s1_ptr + (int64_t)row0 * n_blocks;
    const uint4* wp1 = has1 ? reinterpret_cast<const uint4*>(w1_ptr + (int64_t)row1 * rstride_p) : nullptr;
    const uint8_t* sp1 = has1 ? (s1_ptr + (int64_t)row1 * n_blocks) : nullptr;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has1) {
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv0 = __ldg(wp0 + blk);
            uint4 wv1 = __ldg(wp1 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            const uint4* xb = xp + (blk << 2);
            float b0 = 0.0f, b1 = 0.0f;
            dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
            acc0 = fmaf(b0, sc0, acc0);
            acc1 = fmaf(b1, sc1, acc1);
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 4);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)task_i * inter_dim + row0] =
                nc_f32_to_bf16_dev(d_clamped_relu2(acc0, clamp_scale, inv_clamp));
            inter_out[(int64_t)task_i * inter_dim + row1] =
                nc_f32_to_bf16_dev(d_clamped_relu2(acc1, clamp_scale, inv_clamp));
        }
    } else {
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv0 = __ldg(wp0 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            acc0 += dot32_mxfp4_bf16_lut(wv0, sc0, xp + (blk << 2), s_lut);
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)task_i * inter_dim + row0] =
                nc_f32_to_bf16_dev(d_clamped_relu2(acc0, clamp_scale, inv_clamp));
        }
    }
}

template <typename LutT>
__device__ __forceinline__ void mxfp4_w2_batched_body(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* w2_ptr, const uint8_t* s2_ptr, int tok, float wt, int task_i,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    const LutT* s_lut,
    float* __restrict__ w2_part_out = nullptr,
    int part_task_idx = -1) {
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row0   = blockIdx.x * 8 + wid * 2;
    if (row0 >= latent_dim) return;
    const int row1   = row0 + 1;
    const bool has1  = (row1 < latent_dim);

    const int n_blocks = inter_dim >> 5;
    const int64_t rstride_p = inter_dim >> 1;
    const uint4* wp0 = reinterpret_cast<const uint4*>(w2_ptr + (int64_t)row0 * rstride_p);
    const uint8_t* sp0 = s2_ptr + (int64_t)row0 * n_blocks;
    const uint4* wp1 = has1 ? reinterpret_cast<const uint4*>(w2_ptr + (int64_t)row1 * rstride_p) : nullptr;
    const uint8_t* sp1 = has1 ? (s2_ptr + (int64_t)row1 * n_blocks) : nullptr;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has1) {
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv0 = __ldg(wp0 + blk);
            uint4 wv1 = __ldg(wp1 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            const uint4* xb = xp + (blk << 2);
            float b0 = 0.0f, b1 = 0.0f;
            dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
            dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
            acc0 = fmaf(b0, sc0, acc0);
            acc1 = fmaf(b1, sc1, acc1);
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            if (w2_part_out != nullptr) {
                w2_part_out[(int64_t)part_task_idx * latent_dim + row0] = acc0 * wt;
                w2_part_out[(int64_t)part_task_idx * latent_dim + row1] = acc1 * wt;
            } else {
                nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row0], acc0 * wt);
                nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row1], acc1 * wt);
            }
        }
    } else {
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv0 = __ldg(wp0 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            acc0 += dot32_mxfp4_bf16_lut(wv0, sc0, xp + (blk << 2), s_lut);
        }
        acc0 = warp_reduce_sum(acc0);
        if (lane == 0) {
            if (w2_part_out != nullptr) {
                w2_part_out[(int64_t)part_task_idx * latent_dim + row0] = acc0 * wt;
            } else {
                nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row0], acc0 * wt);
            }
        }
    }
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    mxfp4_w1_batched_body(latent_in, w1_ptrs[task_i], s1_ptrs[task_i], tok_idx[task_i], task_i,
                          inter_out, inter_dim, latent_dim, clamp_scale, inv_clamp, s_lut);
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    mxfp4_w2_batched_body(inter_in, w2_ptrs[task_i], s2_ptrs[task_i], tok_idx[task_i], weights[task_i], task_i,
                          latent_accum, latent_dim, inter_dim, s_lut);
}

struct NcMxfp4W1ValArgs {
    const uint8_t* w1_ptrs[NcMxfp4BatchedArgs::MAX_TASKS];
    const uint8_t* s1_ptrs[NcMxfp4BatchedArgs::MAX_TASKS];
    int32_t        tok_idx[NcMxfp4BatchedArgs::MAX_TASKS];
};

struct NcMxfp4W2ValArgs {
    const uint8_t* w2_ptrs[NcMxfp4BatchedArgs::MAX_TASKS];
    const uint8_t* s2_ptrs[NcMxfp4BatchedArgs::MAX_TASKS];
    int32_t        tok_idx[NcMxfp4BatchedArgs::MAX_TASKS];
    float          weights[NcMxfp4BatchedArgs::MAX_TASKS];
};

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched_val(
    const __nv_bfloat16* __restrict__ latent_in,
    NcMxfp4W1ValArgs args,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    mxfp4_w1_batched_body(latent_in, args.w1_ptrs[task_i], args.s1_ptrs[task_i], args.tok_idx[task_i], task_i,
                          inter_out, inter_dim, latent_dim, clamp_scale, inv_clamp, s_lut);
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched_val(
    const __nv_bfloat16* __restrict__ inter_in,
    NcMxfp4W2ValArgs args,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    mxfp4_w2_batched_body(inter_in, args.w2_ptrs[task_i], args.s2_ptrs[task_i], args.tok_idx[task_i], args.weights[task_i], task_i,
                          latent_accum, latent_dim, inter_dim, s_lut);
}

__global__ void k_zero_f32(float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_from_slots(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ d_topk_ids,
    const int32_t* __restrict__ d_expert_to_slot,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_s1,
    __nv_bfloat16* __restrict__ inter_out,
    int K, int E, int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    const int tok_i  = task_i / K;
    const int e = d_topk_ids[task_i];
    const int slot = (e >= 0 && e < E) ? d_expert_to_slot[e] : -1;
    if (slot < 0) return;
    const uint8_t* base = d_expert_pool + (size_t)slot * slot_stride;
    mxfp4_w1_batched_body(latent_in, base, base + off_s1, tok_i, task_i,
                          inter_out, inter_dim, latent_dim, clamp_scale, inv_clamp, s_lut);
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_from_slots(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const int32_t* __restrict__ d_expert_to_slot,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_w2, size_t off_s2,
    float* __restrict__ latent_accum,
    int K, int E, int latent_dim, int inter_dim) {
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();
    const int task_i = blockIdx.y;
    const int tok_i  = task_i / K;
    const int e = d_topk_ids[task_i];
    const int slot = (e >= 0 && e < E) ? d_expert_to_slot[e] : -1;
    if (slot < 0) return;
    const uint8_t* base = d_expert_pool + (size_t)slot * slot_stride;
    mxfp4_w2_batched_body(inter_in, base + off_w2, base + off_s2, tok_i, d_topk_weights[task_i], task_i,
                          latent_accum, latent_dim, inter_dim, s_lut);
}

// ============================================================================
// Phase 13A: Split-64 Piece-Blocked Column-Major MXFP4 W2 Kernels (Exact ReLU^2 Zero-Skipping)
// Zero-LDS, zero-barrier Wave32 decode kernels (register-only d_e2m1_2x_reg, 64B coalesced active-col reads)
// + paired-bf16x2 LDS WMMA prefill loader. Exact bit-for-bit same byte footprint as row-major!
// ============================================================================
__device__ __forceinline__ uint32_t nc_warp_ballot32(bool pred) {
#if defined(STRATA_USE_HIP)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ float nc_warp_shfl32(float v, int src_lane) {
#if defined(STRATA_USE_HIP)
    return __shfl(v, src_lane);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_colmajor_to_rowmajor(
    const uint8_t* __restrict__ src_w2_cm,
    const uint8_t* __restrict__ src_s2_cm,
    uint8_t* __restrict__ dst_w2_rm,
    uint8_t* __restrict__ dst_s2_rm,
    int latent_dim, int inter_dim) {
    const int blk = blockIdx.x;
    const int pc  = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 = r_in_p
    const int n_blocks = inter_dim >> 5;
    if (blk >= n_blocks || pc * 128 >= latent_dim) return;

    __shared__ uint8_t s_cm[32][64];
    const int c0    = tid >> 6;  // 0 or 1
    const int b_off = tid & 63;  // 0..63
    const uint8_t* src_blk = src_w2_cm + ((size_t)pc * (size_t)inter_dim + (size_t)blk * 32u) * 64u + b_off;
    #pragma unroll 4
    for (int c = c0; c < 32; c += 2) {
        s_cm[c][b_off] = __ldg(src_blk + (size_t)c * 64u);
    }
    __syncthreads();

    const int row = pc * 128 + tid;
    const uint32_t sh = (tid >= 64) ? 4u : 0u;
    uint32_t w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t v = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k0 = (q * 4 + j) * 2;
            const uint32_t lo = (s_cm[k0][b_off] >> sh) & 0xFu;
            const uint32_t hi = (s_cm[k0 + 1][b_off] >> sh) & 0xFu;
            v |= ((lo | (hi << 4)) << (j * 8));
        }
        w[q] = v;
    }
    *reinterpret_cast<uint4*>(dst_w2_rm + ((size_t)row * (size_t)n_blocks + (size_t)blk) * 16u) =
        make_uint4(w[0], w[1], w[2], w[3]);
    dst_s2_rm[(size_t)row * (size_t)n_blocks + (size_t)blk] =
        __ldg(src_s2_cm + ((size_t)pc * (size_t)n_blocks + (size_t)blk) * 128u + tid);
}

void nc_mxfp4_w2_colmajor_to_rowmajor(
    const uint8_t* src_w2_cm, const uint8_t* src_s2_cm,
    uint8_t* dst_w2_rm, uint8_t* dst_s2_rm,
    int latent_dim, int inter_dim, cudaStream_t stream) {
    if (latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 31) != 0) return;
    dim3 grid(inter_dim >> 5, latent_dim >> 7);
    k_mxfp4_w2_colmajor_to_rowmajor<<<grid, 128, 0, stream>>>(
        src_w2_cm, src_s2_cm, dst_w2_rm, dst_s2_rm, latent_dim, inter_dim);
}

static int nc_w2cm_ksplit_for(int n_work, int n_blocks) {
    static const int ov = []() {
        const char* v = std::getenv("STRATA_NC_W2CM_KSPLIT");
        if (!v || !v[0]) return 0;
        const int x = std::atoi(v);
        return (x >= 1 && x <= 8) ? x : 0;
    }();
    if (n_blocks < 16) return 1;
    if (ov > 0) return ov;
    return (n_work <= 16) ? 4 : ((n_work <= 48) ? 2 : 1);
}

__device__ __forceinline__ void mxfp4_w2_colmajor_1tok_w64_body(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* w2_ptr, const uint8_t* s2_ptr,
    int tok, float wt, int task_i,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, int k_splits,
    float* __restrict__ w2_part_out = nullptr,
    int part_task_idx = -1) {

    // 64 threads = 2 independent Wave32s covering 128 rows (tid 0..63 -> 64B cache line, 0 LDS, 0 barriers!)
    const int tid  = threadIdx.x;   // 0..63 -> byte_idx in 64B column
    const int lane = tid & 31;      // 0..31 -> col within 32-col MXFP4 block
    const int pc   = blockIdx.x / k_splits;
    const int ks   = blockIdx.x - pc * k_splits;
    const int row_base = pc * 128;
    if (row_base >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int b_per_sp = (n_blocks + k_splits - 1) / k_splits;
    const int b_start  = ks * b_per_sp;
    const int b_end    = min(n_blocks, b_start + b_per_sp);

    const uint8_t* w2_piece = w2_ptr + (size_t)pc * (size_t)inter_dim * 64u + tid;
    const uint8_t* s2_piece = s2_ptr + (size_t)pc * (size_t)n_blocks * 128u + tid;
    const uint16_t* inter_row = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)task_i * inter_dim);

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const uint16_t raw_act = __ldg(inter_row + (b << 5) + lane);
        const float act_lane = __uint_as_float(static_cast<uint32_t>(raw_act) << 16);
        uint32_t mask = nc_warp_ballot32(act_lane != 0.0f);
        if (mask == 0u) continue;

        const uint8_t* sb = s2_piece + (size_t)b * 128u;
        const float sc_lo = 0.5f * d_e8m0_to_f32(__ldg(sb));
        const float sc_hi = 0.5f * d_e8m0_to_f32(__ldg(sb + 64));

        const uint8_t* bp = w2_piece + (size_t)b * 32u * 64u;
        float b_lo = 0.0f, b_hi = 0.0f;
        while (mask) {
            const int k = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float a = nc_warp_shfl32(act_lane, k);
            const uint32_t raw = __ldg(bp + (size_t)k * 64u);
            b_lo = fmaf(a, d_e2m1_2x_reg(raw & 0xFu), b_lo);
            b_hi = fmaf(a, d_e2m1_2x_reg(raw >> 4),   b_hi);
        }
        acc_lo = fmaf(b_lo, sc_lo, acc_lo);
        acc_hi = fmaf(b_hi, sc_hi, acc_hi);
    }

    const int r_lo = row_base + tid;
    const int r_hi = row_base + 64 + tid;
    if (w2_part_out != nullptr && k_splits == 1) {
        float* dst = w2_part_out + (int64_t)part_task_idx * latent_dim;
        dst[r_lo] = acc_lo * wt;
        dst[r_hi] = acc_hi * wt;
    } else {
        float* dst = latent_accum + (int64_t)tok * latent_dim;
        nc_atomic_add_f32(dst + r_lo, acc_lo * wt);
        nc_atomic_add_f32(dst + r_hi, acc_hi * wt);
    }
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_colmajor_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, int k_splits) {
    const int task_i = blockIdx.y;
    mxfp4_w2_colmajor_1tok_w64_body(inter_in, w2_ptrs[task_i], s2_ptrs[task_i],
                                    tok_idx[task_i], weights[task_i], task_i,
                                    latent_accum, latent_dim, inter_dim, k_splits);
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_colmajor_batched_val(
    const __nv_bfloat16* __restrict__ inter_in,
    NcMxfp4W2ValArgs args,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, int k_splits) {
    const int task_i = blockIdx.y;
    mxfp4_w2_colmajor_1tok_w64_body(inter_in, args.w2_ptrs[task_i], args.s2_ptrs[task_i],
                                    args.tok_idx[task_i], args.weights[task_i], task_i,
                                    latent_accum, latent_dim, inter_dim, k_splits);
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_colmajor_from_slots(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const int32_t* __restrict__ d_expert_to_slot,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_w2, size_t off_s2,
    float* __restrict__ latent_accum,
    int K, int E, int latent_dim, int inter_dim, int k_splits) {
    const int task_i = blockIdx.y;
    const int tok_i  = task_i / K;
    const int e = d_topk_ids[task_i];
    const int slot = (e >= 0 && e < E) ? d_expert_to_slot[e] : -1;
    if (slot < 0) return;
    const uint8_t* base = d_expert_pool + (size_t)slot * slot_stride;
    mxfp4_w2_colmajor_1tok_w64_body(inter_in, base + off_w2, base + off_s2,
                                    tok_i, d_topk_weights[task_i], task_i,
                                    latent_accum, latent_dim, inter_dim, k_splits);
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_colmajor_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, int k_splits,
    int inter_tok_base = 0,
    const int32_t* __restrict__ d_n_groups = nullptr,
    float* __restrict__ w2_part_out = nullptr) {

    if (d_n_groups != nullptr && (int)blockIdx.y >= d_n_groups[0]) return;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int inter_off = grp.tok_offset - inter_tok_base;

    if (cnt == 1) {
        mxfp4_w2_colmajor_1tok_w64_body(inter_in, grp.w2_packed, grp.w2_scale,
                                        group_tok_ids[grp.tok_offset], group_weights[grp.tok_offset],
                                        inter_off, latent_accum, latent_dim, inter_dim, k_splits,
                                        w2_part_out, grp.tok_offset);
        return;
    }

    const int tid  = threadIdx.x;   // 0..63 -> byte_idx in 64B column
    const int lane = tid & 31;      // 0..31 -> col within 32-col MXFP4 block
    const int pc   = blockIdx.x / k_splits;
    const int ks   = blockIdx.x - pc * k_splits;
    const int row_base = pc * 128;
    if (row_base >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int b_per_sp = (n_blocks + k_splits - 1) / k_splits;
    const int b_start  = ks * b_per_sp;
    const int b_end    = min(n_blocks, b_start + b_per_sp);

    const uint8_t* w2_piece = grp.w2_packed + (size_t)pc * (size_t)inter_dim * 64u + tid;
    const uint8_t* s2_piece = grp.w2_scale  + (size_t)pc * (size_t)n_blocks * 128u + tid;
    const uint16_t* inter_u16 = reinterpret_cast<const uint16_t*>(inter_in);

    const int r_lo = row_base + tid;
    const int r_hi = row_base + 64 + tid;

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int tc = (cnt - t0 < 4) ? (cnt - t0) : 4;
        float acc_lo[4] = {0, 0, 0, 0};
        float acc_hi[4] = {0, 0, 0, 0};

        for (int b = b_start; b < b_end; ++b) {
            float act_lane[4] = {0, 0, 0, 0};
            uint32_t any_mask = 0u;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < tc) {
                    const uint16_t raw_act = __ldg(inter_u16 + (int64_t)(inter_off + t0 + m) * inter_dim + (b << 5) + lane);
                    act_lane[m] = __uint_as_float(static_cast<uint32_t>(raw_act) << 16);
                    any_mask |= nc_warp_ballot32(act_lane[m] != 0.0f);
                }
            }
            if (any_mask == 0u) continue;

            const uint8_t* sb = s2_piece + (size_t)b * 128u;
            const float sc_lo = 0.5f * d_e8m0_to_f32(__ldg(sb));
            const float sc_hi = 0.5f * d_e8m0_to_f32(__ldg(sb + 64));

            const uint8_t* bp = w2_piece + (size_t)b * 32u * 64u;
            float b_lo[4] = {0, 0, 0, 0};
            float b_hi[4] = {0, 0, 0, 0};
            while (any_mask) {
                const int k = __ffs(any_mask) - 1;
                any_mask &= any_mask - 1u;
                const uint32_t raw = __ldg(bp + (size_t)k * 64u);
                const float w_lo = d_e2m1_2x_reg(raw & 0xFu);
                const float w_hi = d_e2m1_2x_reg(raw >> 4);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < tc) {
                        const float a = nc_warp_shfl32(act_lane[m], k);
                        b_lo[m] = fmaf(a, w_lo, b_lo[m]);
                        b_hi[m] = fmaf(a, w_hi, b_hi[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < tc) {
                    acc_lo[m] = fmaf(b_lo[m], sc_lo, acc_lo[m]);
                    acc_hi[m] = fmaf(b_hi[m], sc_hi, acc_hi[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= tc) break;
            const int idx = grp.tok_offset + t0 + m;
            const float wt = group_weights[idx];
            if (w2_part_out != nullptr && k_splits == 1) {
                float* dst = w2_part_out + (int64_t)idx * latent_dim;
                dst[r_lo] = acc_lo[m] * wt;
                dst[r_hi] = acc_hi[m] * wt;
            } else {
                float* dst = latent_accum + (int64_t)group_tok_ids[idx] * latent_dim;
                nc_atomic_add_f32(dst + r_lo, acc_lo[m] * wt);
                nc_atomic_add_f32(dst + r_hi, acc_hi[m] * wt);
            }
        }
    }
}

void nc_mxfp4_experts_gpu_from_slots(
    const __nv_bfloat16* latent_in,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const int32_t* d_expert_to_slot,
    const uint8_t* d_expert_pool,
    size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int K, int E, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int T, bool w2_colmajor) {
    if (K <= 0 || T <= 0) return;
    const int n_lat = T * latent_dim;
    k_zero_f32<<<(n_lat + 255) / 256, 256, 0, stream>>>(latent_accum, n_lat);
    dim3 g1((inter_dim + 31) / 32, T * K);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w1_act_from_slots<uint32_t><<<g1, 128, 0, stream>>>(
            latent_in, d_topk_ids, d_expert_to_slot, d_expert_pool,
            slot_stride, off_s1, inter_scratch, K, E, inter_dim, latent_dim,
            clamp_scale, 1.0f / clamp_scale);
    } else {
        k_mxfp4_w1_act_from_slots<float2><<<g1, 128, 0, stream>>>(
            latent_in, d_topk_ids, d_expert_to_slot, d_expert_pool,
            slot_stride, off_s1, inter_scratch, K, E, inter_dim, latent_dim,
            clamp_scale, 1.0f / clamp_scale);
    }
    if (w2_colmajor && (latent_dim & 127) == 0 && (inter_dim & 31) == 0) {
        const int n_t = T * K;
        const int k_splits = nc_w2cm_ksplit_for(n_t, inter_dim >> 5);
        dim3 g2((latent_dim >> 7) * k_splits, n_t);
        k_mxfp4_w2_colmajor_from_slots<<<g2, 64, 0, stream>>>(
            inter_scratch, d_topk_ids, d_topk_weights, d_expert_to_slot, d_expert_pool,
            slot_stride, off_w2, off_s2, latent_accum, K, E, latent_dim, inter_dim, k_splits);
        return;
    }
    dim3 g2((latent_dim + 7) / 8, T * K);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w2_accum_from_slots<uint32_t><<<g2, 128, 0, stream>>>(
            inter_scratch, d_topk_ids, d_topk_weights, d_expert_to_slot, d_expert_pool,
            slot_stride, off_w2, off_s2, latent_accum, K, E, latent_dim, inter_dim);
    } else {
        k_mxfp4_w2_accum_from_slots<float2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_topk_ids, d_topk_weights, d_expert_to_slot, d_expert_pool,
            slot_stride, off_w2, off_s2, latent_accum, K, E, latent_dim, inter_dim);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool w2_colmajor) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 31) / 32, n_tasks);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w1_act_batched<uint32_t><<<g1, 128, 0, stream>>>(
            latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    } else {
        k_mxfp4_w1_act_batched<float2><<<g1, 128, 0, stream>>>(
            latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    }
    if (w2_colmajor && (latent_dim & 127) == 0 && (inter_dim & 31) == 0) {
        const int k_splits = nc_w2cm_ksplit_for(n_tasks, inter_dim >> 5);
        dim3 g2((latent_dim >> 7) * k_splits, n_tasks);
        k_mxfp4_w2_colmajor_batched<<<g2, 64, 0, stream>>>(
            inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
            latent_dim, inter_dim, k_splits);
        return;
    }
    dim3 g2((latent_dim + 7) / 8, n_tasks);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w2_accum_batched<uint32_t><<<g2, 128, 0, stream>>>(
            inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
            latent_dim, inter_dim);
    } else {
        k_mxfp4_w2_accum_batched<float2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
            latent_dim, inter_dim);
    }
}

void nc_mxfp4_experts_gpu_batched_val(
    const __nv_bfloat16* latent_in,
    const NcMxfp4BatchedArgs& args,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool w2_colmajor) {
    if (n_tasks <= 0) return;
    NcMxfp4W1ValArgs w1a{};
    NcMxfp4W2ValArgs w2a{};
    for (int i = 0; i < n_tasks; ++i) {
        w1a.w1_ptrs[i] = args.w1_ptrs[i];
        w1a.s1_ptrs[i] = args.s1_ptrs[i];
        w1a.tok_idx[i] = args.tok_idx[i];
        w2a.w2_ptrs[i] = args.w2_ptrs[i];
        w2a.s2_ptrs[i] = args.s2_ptrs[i];
        w2a.tok_idx[i] = args.tok_idx[i];
        w2a.weights[i] = args.weights[i];
    }
    dim3 g1((inter_dim + 31) / 32, n_tasks);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w1_act_batched_val<uint32_t><<<g1, 128, 0, stream>>>(
            latent_in, w1a, inter_scratch, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    } else {
        k_mxfp4_w1_act_batched_val<float2><<<g1, 128, 0, stream>>>(
            latent_in, w1a, inter_scratch, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    }
    if (w2_colmajor && (latent_dim & 127) == 0 && (inter_dim & 31) == 0) {
        const int k_splits = nc_w2cm_ksplit_for(n_tasks, inter_dim >> 5);
        dim3 g2((latent_dim >> 7) * k_splits, n_tasks);
        k_mxfp4_w2_colmajor_batched_val<<<g2, 64, 0, stream>>>(
            inter_scratch, w2a, latent_accum, latent_dim, inter_dim, k_splits);
        return;
    }
    dim3 g2((latent_dim + 7) / 8, n_tasks);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w2_accum_batched_val<uint32_t><<<g2, 128, 0, stream>>>(
            inter_scratch, w2a, latent_accum, latent_dim, inter_dim);
    } else {
        k_mxfp4_w2_accum_batched_val<float2><<<g2, 128, 0, stream>>>(
            inter_scratch, w2a, latent_accum, latent_dim, inter_dim);
    }
}

// Grouped Prefill/Verify W1: 2-row-per-subwarp activation reuse, cnt==1 direct fast-path,
// deferred block scale (1x mul/32 weights instead of 32x) & tight acc[4] path for MTP verify (cnt<=4)!
template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    int inter_tok_base = 0,
    const int32_t* __restrict__ d_n_groups = nullptr) {

    if (d_n_groups != nullptr && (int)blockIdx.y >= d_n_groups[0]) return;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int inter_off = grp.tok_offset - inter_tok_base;
    __shared__ int32_t s_toks[8];
    __shared__ LutT    s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    if (cnt == 1) {
        mxfp4_w1_batched_body(latent_in, grp.w1_packed, grp.w1_scale, s_toks[0], inter_off,
                              inter_out, inter_dim, latent_dim, clamp_scale, inv_clamp, s_lut);
        return;
    }

    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row0     = blockIdx.x * 32 + sub_wid * 2;
    if (row0 >= inter_dim) return;
    const int row1     = row0 + 1;
    const bool has1    = (row1 < inter_dim);

    const int n_blocks = latent_dim >> 5;
    const int64_t rstride_p = latent_dim >> 1;

    if (cnt <= 4 && has1) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row0 * rstride_p);
        const uint8_t* sp0 = grp.w1_scale + (int64_t)row0 * n_blocks;
        const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row1 * rstride_p);
        const uint8_t* sp1 = grp.w1_scale + (int64_t)row1 * n_blocks;
        float acc0[4] = {0, 0, 0, 0};
        float acc1[4] = {0, 0, 0, 0};
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv0 = __ldg(wp0 + blk);
            uint4 wv1 = __ldg(wp1 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + (blk << 2);
                float b0 = 0.0f, b1 = 0.0f;
                dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
                acc0[m] = fmaf(b0, sc0, acc0[m]);
                acc1[m] = fmaf(b1, sc1, acc1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= cnt) break;
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
            if (sub_lane == 0) {
                const int64_t base = (int64_t)(inter_off + m) * inter_dim;
                inter_out[base + row0] = nc_f32_to_bf16_dev(d_clamped_relu2(s0, clamp_scale, inv_clamp));
                inter_out[base + row1] = nc_f32_to_bf16_dev(d_clamped_relu2(s1, clamp_scale, inv_clamp));
            }
        }
        return;
    }

    #pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const int row = row0 + ri;
        if (row >= inter_dim) break;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * rstride_p);
        const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv = __ldg(wp + blk);
            float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + (blk << 2);
                acc[m] += dot32_mxfp4_bf16_lut(wv, sc_half, xb, s_lut);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            float s = acc[m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (sub_lane == 0) {
                inter_out[(int64_t)(inter_off + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
            }
        }
    }
}

template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    int inter_tok_base = 0,
    const int32_t* __restrict__ d_n_groups = nullptr,
    float* __restrict__ w2_part_out = nullptr) {

    if (d_n_groups != nullptr && (int)blockIdx.y >= d_n_groups[0]) return;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int inter_off = grp.tok_offset - inter_tok_base;
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();

    if (cnt == 1) {
        mxfp4_w2_batched_body(inter_in, grp.w2_packed, grp.w2_scale,
                              group_tok_ids[grp.tok_offset], group_weights[grp.tok_offset],
                              inter_off, latent_accum, latent_dim, inter_dim, s_lut,
                              w2_part_out, grp.tok_offset);
        return;
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + wid * 2;
    if (row0 >= latent_dim) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < latent_dim);

    const int n_blocks = inter_dim >> 5;
    const int64_t rstride_p = inter_dim >> 1;

    if (cnt <= 4 && has1) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row0 * rstride_p);
        const uint8_t* sp0 = grp.w2_scale + (int64_t)row0 * n_blocks;
        const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row1 * rstride_p);
        const uint8_t* sp1 = grp.w2_scale + (int64_t)row1 * n_blocks;
        float acc0[4] = {0, 0, 0, 0};
        float acc1[4] = {0, 0, 0, 0};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv0 = __ldg(wp0 + blk);
            uint4 wv1 = __ldg(wp1 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(inter_in + (int64_t)(inter_off + m) * inter_dim) + (blk << 2);
                float b0 = 0.0f, b1 = 0.0f;
                dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
                dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
                acc0[m] = fmaf(b0, sc0, acc0[m]);
                acc1[m] = fmaf(b1, sc1, acc1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= cnt) break;
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = warp_reduce_sum(acc1[m]);
            if (lane == 0) {
                const int idx = grp.tok_offset + m;
                const float wt = group_weights[idx];
                if (w2_part_out != nullptr) {
                    w2_part_out[(int64_t)idx * latent_dim + row0] = s0 * wt;
                    w2_part_out[(int64_t)idx * latent_dim + row1] = s1 * wt;
                } else {
                    const int tok = group_tok_ids[idx];
                    nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row0], s0 * wt);
                    nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row1], s1 * wt);
                }
            }
        }
        return;
    }

    #pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const int row = row0 + ri;
        if (row >= latent_dim) break;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * rstride_p);
        const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv = __ldg(wp + blk);
            float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(inter_in + (int64_t)(inter_off + m) * inter_dim) + (blk << 2);
                acc[m] += dot32_mxfp4_bf16_lut(wv, sc_half, xb, s_lut);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                const int idx = grp.tok_offset + m;
                const float wt = group_weights[idx];
                if (w2_part_out != nullptr) {
                    w2_part_out[(int64_t)idx * latent_dim + row] = s * wt;
                } else {
                    const int tok = group_tok_ids[idx];
                    nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
                }
            }
        }
    }
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 31) / 32, n_groups);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w1_act_grouped<uint32_t><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_out,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    } else {
        k_mxfp4_w1_act_grouped<float2><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_out,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    }
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16, gfx11 Wave32 WMMA BF16)
#if defined(NC_HIP_GFX11_WMMA_DEVICE)
// Bit-exact pure-integer OCP MXFP4 (E2M1 x UE8M0) -> BF16 decode for 2 <= e <= 251 (zero FP32/RNE/NaN branches!).
// Every E2M1 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} has <= 2 mantissa bits -> exact in BF16 with base_e = (e - 1) << 7.
__device__ __forceinline__ uint32_t d_e2m1_ue8m0_to_bf16_u16(uint32_t nib, uint32_t base_e) {
    const uint32_t m = nib & 7u;
    if (m == 0u) return 0u;
    const uint32_t off = (m & 6u) ? (m << 6) : 0u;
    return (base_e + off) | ((nib & 8u) << 12);
}

__device__ __forceinline__ uint4 d_mxfp4_word_to_bf16x8(uint32_t p, uint32_t base_e) {
    return make_uint4(
        d_e2m1_ue8m0_to_bf16_u16(p,       base_e) | (d_e2m1_ue8m0_to_bf16_u16(p >> 4,  base_e) << 16),
        d_e2m1_ue8m0_to_bf16_u16(p >> 8,  base_e) | (d_e2m1_ue8m0_to_bf16_u16(p >> 12, base_e) << 16),
        d_e2m1_ue8m0_to_bf16_u16(p >> 16, base_e) | (d_e2m1_ue8m0_to_bf16_u16(p >> 20, base_e) << 16),
        d_e2m1_ue8m0_to_bf16_u16(p >> 24, base_e) | (d_e2m1_ue8m0_to_bf16_u16(p >> 28, base_e) << 16));
}

__device__ __forceinline__ void d_mxfp4_dequant32_to_lds_bf16(
    const uint8_t* w_row_p, const uint8_t* w_row_s, int blk, uint16_t* dst32) {
    const uint8_t e = __ldg(w_row_s + blk);
    if (e == 0u) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) *reinterpret_cast<uint4*>(dst32 + u * 8) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row_p + blk * 16));
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    if (e >= 2u && e <= 251u) {
        const uint32_t base_e = static_cast<uint32_t>(e - 1u) << 7;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<uint4*>(dst32 + u * 8) = d_mxfp4_word_to_bf16x8(ww[u], base_e);
        }
    } else {
        const float sc_half = 0.5f * d_e8m0_to_f32(e);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t p = ww[u];
            *reinterpret_cast<uint4*>(dst32 + u * 8) = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p)       * sc_half, d_e2m1_2x_reg(p >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 8)  * sc_half, d_e2m1_2x_reg(p >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 16) * sc_half, d_e2m1_2x_reg(p >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 24) * sc_half, d_e2m1_2x_reg(p >> 28) * sc_half));
        }
    }
}
#endif

#if defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(128, 2) k_mxfp4_w1_tc_grouped(
#else
__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(
#endif
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    int inter_tok_base = 0) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(inter_off + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(inter_off + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(inter_off + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(inter_off + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(inter_off + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(inter_off + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(inter_off + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(inter_off + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            // 1. Load s_A[16][32] (64 threads -> 8 uint4s/warp = 16x32 BF16)
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            // 2. Dequantize 32 rows x 32 MXFP4 weights into s_W[32][32] (2 threads per row -> 16 weights/thread)
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(inter_off + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#elif defined(NC_HIP_GFX11_WMMA_DEVICE)
    // RDNA3 Wave32 WMMA BF16 Grouped Prefill W1+ReLU^2 (128 threads = 4 waves: 32 rows x up to 64 tokens, BK=128).
    // Reads & pure-integer-dequants MXFP4 weights ONCE across all cnt<=64 tokens (eliminates 2x double-read on cnt=33..64!)
    // and reuses s_W fragments across both 32-token halves (c_acc0 + c_acc1). Total LDS = 25.5 KB (2 WGs/CU).
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0    = blockIdx.x * 32;
    const int tid     = threadIdx.x;       // 0..127
    const int wid     = tid >> 5;          // 0..3
    const int w_row   = wid & 1;           // 0..1 (rows 0..15 or 16..31)
    const int w_tok   = wid >> 1;          // 0..1 (toks 0..15 or 16..31 within each 32-tok half)
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int cnt     = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ __align__(16) uint16_t s_A[32][136];
    __shared__ __align__(16) uint16_t s_W[32][136];

    const int n_blocks = latent_dim >> 5;
    const int rr   = tid >> 2;             // 0..31 (row)
    const int blk4 = tid & 3;              // 0..3 (4 consecutive 16B blocks = 64B coalesced L0 cacheline!)
    const int gr   = row0 + rr;
    const uint8_t* w_row_p = (gr < inter_dim) ? (grp.w1_packed + (int64_t)gr * (latent_dim >> 1)) : nullptr;
    const uint8_t* w_row_s = (gr < inter_dim) ? (grp.w1_scale  + (int64_t)gr * n_blocks) : nullptr;

    for (int t0 = 0; t0 < cnt; t0 += 64) {
        const int tc  = (cnt - t0 < 64) ? (cnt - t0) : 64;
        const int tc0 = (tc < 32) ? tc : 32;
        const int tc1 = (tc > 32) ? (tc - 32) : 0;
        const bool has_hi = (tc1 > 0);
        if (tid < tc) s_toks[tid] = group_tok_ids[grp.tok_offset + t0 + tid];
        __syncthreads();

        nc_f32x8 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool do0 = (w_tok * 16 < tc0);
        const bool do1 = has_hi && (w_tok * 16 < tc1);

        for (int blk0 = 0; blk0 < n_blocks; blk0 += 4) {
            const int ac = (tid & 15) << 3;
            const int ar0 = tid >> 4;      // 0..7
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = ar0 + s * 8;
                *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc0 && blk0 * 32 + ac < latent_dim)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          latent_in + (int64_t)s_toks[r] * latent_dim + blk0 * 32 + ac))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const int blk = blk0 + blk4;
            if (w_row_p != nullptr && blk < n_blocks) {
                d_mxfp4_dequant32_to_lds_bf16(w_row_p, w_row_s, blk, &s_W[rr][blk4 * 32]);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<uint4*>(&s_W[rr][blk4 * 32 + u * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (do0) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    const nc_bf16x16 a0 = nc_load_bf16x16_lds(&s_A[w_tok * 16 + lane_lo][ks]);
                    const nc_bf16x16 b  = nc_load_bf16x16_lds(&s_W[w_row * 16 + lane_lo][ks]);
                    c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, c_acc0);
                }
            }
            if (has_hi) {
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r = ar0 + s * 8;
                    *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc1 && blk0 * 32 + ac < latent_dim)
                        ? __ldg(reinterpret_cast<const uint4*>(
                              latent_in + (int64_t)s_toks[32 + r] * latent_dim + blk0 * 32 + ac))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                if (do1) {
                    #pragma unroll
                    for (int ks = 0; ks < 128; ks += 16) {
                        const nc_bf16x16 a1 = nc_load_bf16x16_lds(&s_A[w_tok * 16 + lane_lo][ks]);
                        const nc_bf16x16 b  = nc_load_bf16x16_lds(&s_W[w_row * 16 + lane_lo][ks]);
                        c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, c_acc1);
                    }
                }
            }
            __syncthreads();
        }

        const int out_n = row0 + w_row * 16 + lane_lo;
        if (out_n < inter_dim) {
            if (do0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = w_tok * 16 + 2 * i + lane_hi;
                    if (r < tc0) {
                        inter_out[(int64_t)(inter_off + t0 + r) * inter_dim + out_n] =
                            nc_f32_to_bf16_dev(d_clamped_relu2(c_acc0[i], clamp_scale, inv_clamp));
                    }
                }
            }
            if (do1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = w_tok * 16 + 2 * i + lane_hi;
                    if (r < tc1) {
                        inter_out[(int64_t)(inter_off + t0 + 32 + r) * inter_dim + out_n] =
                            nc_f32_to_bf16_dev(d_clamped_relu2(c_acc1[i], clamp_scale, inv_clamp));
                    }
                }
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp; (void)inter_tok_base;
#endif
}

#if defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(128, 2) k_mxfp4_w2_tc_grouped(
#else
__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
#endif
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    int inter_tok_base = 0) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(inter_off + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(inter_off + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#elif defined(NC_HIP_GFX11_WMMA_DEVICE)
    // RDNA3 Wave32 WMMA BF16 Grouped Prefill W2+accum (128 threads = 4 waves: 32 rows x up to 64 tokens, BK=128).
    // Reads & pure-integer-dequants MXFP4 weights ONCE across all cnt<=64 tokens (eliminates 2x double-read on cnt=33..64!)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0    = blockIdx.x * 32;
    const int tid     = threadIdx.x;       // 0..127
    const int wid     = tid >> 5;          // 0..3
    const int w_row   = wid & 1;           // 0..1
    const int w_tok   = wid >> 1;          // 0..1
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int cnt     = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float   s_wts[64];
    __shared__ __align__(16) uint16_t s_A[32][136];
    __shared__ __align__(16) uint16_t s_W[32][136];

    const int n_blocks = inter_dim >> 5;
    const int rr   = tid >> 2;             // 0..31 (row)
    const int blk4 = tid & 3;              // 0..3 (4 consecutive 16B blocks = 64B coalesced L0 cacheline!)
    const int gr   = row0 + rr;
    const uint8_t* w_row_p = (gr < latent_dim) ? (grp.w2_packed + (int64_t)gr * (inter_dim >> 1)) : nullptr;
    const uint8_t* w_row_s = (gr < latent_dim) ? (grp.w2_scale  + (int64_t)gr * n_blocks) : nullptr;

    for (int t0 = 0; t0 < cnt; t0 += 64) {
        const int tc  = (cnt - t0 < 64) ? (cnt - t0) : 64;
        const int tc0 = (tc < 32) ? tc : 32;
        const int tc1 = (tc > 32) ? (tc - 32) : 0;
        const bool has_hi = (tc1 > 0);
        if (tid < tc) {
            s_toks[tid] = group_tok_ids[grp.tok_offset + t0 + tid];
            s_wts[tid]  = group_weights[grp.tok_offset + t0 + tid];
        }
        __syncthreads();

        nc_f32x8 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool do0 = (w_tok * 16 < tc0);
        const bool do1 = has_hi && (w_tok * 16 < tc1);

        for (int blk0 = 0; blk0 < n_blocks; blk0 += 4) {
            const int ac = (tid & 15) << 3;
            const int ar0 = tid >> 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = ar0 + s * 8;
                *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc0 && blk0 * 32 + ac < inter_dim)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          inter_in + (int64_t)(inter_off + t0 + r) * inter_dim + blk0 * 32 + ac))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const int blk = blk0 + blk4;
            if (w_row_p != nullptr && blk < n_blocks) {
                d_mxfp4_dequant32_to_lds_bf16(w_row_p, w_row_s, blk, &s_W[rr][blk4 * 32]);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<uint4*>(&s_W[rr][blk4 * 32 + u * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (do0) {
                #pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    const nc_bf16x16 a0 = nc_load_bf16x16_lds(&s_A[w_tok * 16 + lane_lo][ks]);
                    const nc_bf16x16 b  = nc_load_bf16x16_lds(&s_W[w_row * 16 + lane_lo][ks]);
                    c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, c_acc0);
                }
            }
            if (has_hi) {
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r = ar0 + s * 8;
                    *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc1 && blk0 * 32 + ac < inter_dim)
                        ? __ldg(reinterpret_cast<const uint4*>(
                              inter_in + (int64_t)(inter_off + t0 + 32 + r) * inter_dim + blk0 * 32 + ac))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                if (do1) {
                    #pragma unroll
                    for (int ks = 0; ks < 128; ks += 16) {
                        const nc_bf16x16 a1 = nc_load_bf16x16_lds(&s_A[w_tok * 16 + lane_lo][ks]);
                        const nc_bf16x16 b  = nc_load_bf16x16_lds(&s_W[w_row * 16 + lane_lo][ks]);
                        c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, c_acc1);
                    }
                }
            }
            __syncthreads();
        }

        const int out_n = row0 + w_row * 16 + lane_lo;
        if (out_n < latent_dim) {
            if (do0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = w_tok * 16 + 2 * i + lane_hi;
                    if (r < tc0) {
                        nc_atomic_add_f32(&latent_accum[(int64_t)s_toks[r] * latent_dim + out_n],
                                          s_wts[r] * c_acc0[i]);
                    }
                }
            }
            if (do1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = w_tok * 16 + 2 * i + lane_hi;
                    if (r < tc1) {
                        nc_atomic_add_f32(&latent_accum[(int64_t)s_toks[32 + r] * latent_dim + out_n],
                                          s_wts[32 + r] * c_acc1[i]);
                    }
                }
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim; (void)inter_tok_base;
#endif
}

// Phase 13A: Prefill WMMA TC grouped W2 reading Split-64 piece-blocked column-major MXFP4 W2.
#if defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(128, 2) k_mxfp4_w2_tc_grouped_colmajor(
#else
__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped_colmajor(
#endif
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    int inter_tok_base = 0) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    const int pc       = row0 >> 7;
    const int r_in_p   = row0 & 127;
    const uint32_t sh  = (r_in_p >= 64) ? 4u : 0u;
    const int byte_off = r_in_p & 63;
    const uint8_t* p_pack = grp.w2_packed + (size_t)pc * (size_t)inter_dim * 64u;
    const uint8_t* p_scl  = grp.w2_scale  + (size_t)pc * (size_t)n_blocks * 128u;
    const int t_row = tid & 7;
    const int t_col = tid >> 3;  // 0..7 -> 4 iters of 8 cols = 32 cols

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                *reinterpret_cast<uint4*>(&s_A[r][ql * 8]) = (r < tc)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          inter_in + (int64_t)(inter_off + t0 + r) * inter_dim + blk * 32 + ql * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const int rr0 = t_row * 4;
                const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(p_scl + (size_t)blk * 128u + r_in_p) + t_row);
                const float sc0 = 0.5f * d_e8m0_to_f32(sc4 & 0xFFu);
                const float sc1 = 0.5f * d_e8m0_to_f32((sc4 >> 8) & 0xFFu);
                const float sc2 = 0.5f * d_e8m0_to_f32((sc4 >> 16) & 0xFFu);
                const float sc3 = 0.5f * d_e8m0_to_f32(sc4 >> 24);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int ck = q * 8 + t_col;
                    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(
                        p_pack + (size_t)(blk * 32 + ck) * 64u + byte_off) + t_row);
                    s_W[rr0 + 0][ck] = nc_f32_to_bf16_dev(d_e2m1_2x_reg((raw4 >> (0u + sh)) & 0xFu) * sc0);
                    s_W[rr0 + 1][ck] = nc_f32_to_bf16_dev(d_e2m1_2x_reg((raw4 >> (8u + sh)) & 0xFu) * sc1);
                    s_W[rr0 + 2][ck] = nc_f32_to_bf16_dev(d_e2m1_2x_reg((raw4 >> (16u + sh)) & 0xFu) * sc2);
                    s_W[rr0 + 3][ck] = nc_f32_to_bf16_dev(d_e2m1_2x_reg((raw4 >> (24u + sh)) & 0xFu) * sc3);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::load_matrix_sync(a_frag, &s_A[0][ks], 32);
                nvcuda::wmma::load_matrix_sync(b_frag, &s_W[wid * 16][ks], 32);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            __syncthreads();
        }
        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = row0 + c;
            if (gr < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + gr], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#elif defined(NC_HIP_GFX11_WMMA_DEVICE)
    // 128-row piece per WG (4 Wave32s x 32 rows), BK=64 (2 MXFP4 blocks):
    // 100% 64B cache-line utilization (both nibbles + all 64 bytes used per column load!),
    // 4x fewer inter_in loads & 64-token weight reuse in LDS, hardware unsafeAtomicAdd epilogue.
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int inter_off = grp.tok_offset - inter_tok_base;
    const int pc      = blockIdx.x;
    const int row0    = pc * 128;
    const int tid     = threadIdx.x;   // 0..127
    const int wid     = tid >> 5;      // 0..3 -> 32 output rows per warp
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int cnt     = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float   s_wts[64];
    __shared__ __align__(16) uint16_t s_A[32][72];
    __shared__ __align__(16) uint16_t s_W[128][72];

    const int n_blocks = inter_dim >> 5;
    const int t_byte   = tid & 63;   // 0..63 -> byte offset within 64B column
    const int t_blk    = tid >> 6;   // 0..1  -> which of the 2 MXFP4 blocks in BK=64
    const uint8_t* p_pack = grp.w2_packed + (size_t)pc * (size_t)inter_dim * 64u + t_byte;
    const uint8_t* p_scl  = grp.w2_scale  + (size_t)pc * (size_t)n_blocks * 128u + t_byte;

    for (int t0 = 0; t0 < cnt; t0 += 64) {
        const int tc  = (cnt - t0 < 64) ? (cnt - t0) : 64;
        const int tc0 = (tc < 32) ? tc : 32;
        const int tc1 = (tc > 32) ? (tc - 32) : 0;
        const bool has_hi = (tc1 > 0);
        if (tid < tc) {
            s_toks[tid] = group_tok_ids[grp.tok_offset + t0 + tid];
            s_wts[tid]  = group_weights[grp.tok_offset + t0 + tid];
        }
        __syncthreads();

        nc_f32x8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c20 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c21 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c30 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f32x8 c31 = {0, 0, 0, 0, 0, 0, 0, 0};

        const int ac  = (tid & 7) << 3;
        const int ar0 = tid >> 3;
        const int k_base = t_blk * 32;

        for (int blk0 = 0; blk0 < n_blocks; blk0 += 2) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int r = ar0 + s * 16;
                *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc0 && blk0 * 32 + ac < inter_dim)
                    ? __ldg(reinterpret_cast<const uint4*>(
                          inter_in + (int64_t)(inter_off + t0 + r) * inter_dim + blk0 * 32 + ac))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const int blk = blk0 + t_blk;
            if (blk < n_blocks) {
                const uint8_t* sb = p_scl + (size_t)blk * 128u;
                const float sc_lo = 0.5f * d_e8m0_to_f32(__ldg(sb));
                const float sc_hi = 0.5f * d_e8m0_to_f32(__ldg(sb + 64));
                const uint8_t* bp = p_pack + (size_t)blk * 32u * 64u;
                #pragma unroll 4
                for (int c = 0; c < 32; c += 2) {
                    const uint32_t b0 = __ldg(bp + (size_t)c * 64u);
                    const uint32_t b1 = __ldg(bp + (size_t)(c + 1) * 64u);
                    *reinterpret_cast<uint32_t*>(&s_W[t_byte][k_base + c]) = nc_f32x2_to_bf162_bits(
                        d_e2m1_2x_reg(b0 & 0xFu) * sc_lo,
                        d_e2m1_2x_reg(b1 & 0xFu) * sc_lo);
                    *reinterpret_cast<uint32_t*>(&s_W[64 + t_byte][k_base + c]) = nc_f32x2_to_bf162_bits(
                        d_e2m1_2x_reg(b0 >> 4) * sc_hi,
                        d_e2m1_2x_reg(b1 >> 4) * sc_hi);
                }
            } else {
                #pragma unroll 4
                for (int c = 0; c < 32; c += 2) {
                    *reinterpret_cast<uint32_t*>(&s_W[t_byte][k_base + c])      = 0u;
                    *reinterpret_cast<uint32_t*>(&s_W[64 + t_byte][k_base + c]) = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const nc_bf16x16 a0 = nc_load_bf16x16_lds(&s_A[lane_lo][ks]);
                const nc_bf16x16 w0 = nc_load_bf16x16_lds(&s_W[wid * 32 + lane_lo][ks]);
                const nc_bf16x16 w1 = nc_load_bf16x16_lds(&s_W[wid * 32 + 16 + lane_lo][ks]);
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w0, c00);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w1, c01);
                if (tc0 > 16) {
                    const nc_bf16x16 a1 = nc_load_bf16x16_lds(&s_A[16 + lane_lo][ks]);
                    c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w0, c10);
                    c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w1, c11);
                }
            }
            if (has_hi) {
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = ar0 + s * 16;
                    *reinterpret_cast<uint4*>(&s_A[r][ac]) = (r < tc1 && blk0 * 32 + ac < inter_dim)
                        ? __ldg(reinterpret_cast<const uint4*>(
                              inter_in + (int64_t)(inter_off + t0 + 32 + r) * inter_dim + blk0 * 32 + ac))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const nc_bf16x16 a2 = nc_load_bf16x16_lds(&s_A[lane_lo][ks]);
                    const nc_bf16x16 w0 = nc_load_bf16x16_lds(&s_W[wid * 32 + lane_lo][ks]);
                    const nc_bf16x16 w1 = nc_load_bf16x16_lds(&s_W[wid * 32 + 16 + lane_lo][ks]);
                    c20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, w0, c20);
                    c21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, w1, c21);
                    if (tc1 > 16) {
                        const nc_bf16x16 a3 = nc_load_bf16x16_lds(&s_A[16 + lane_lo][ks]);
                        c30 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, w0, c30);
                        c31 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, w1, c31);
                    }
                }
            }
            __syncthreads();
        }

        const int out_n0 = row0 + wid * 32 + lane_lo;
        const int out_n1 = out_n0 + 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2 * i + lane_hi;
            if (r < tc0) {
                const int64_t base = (int64_t)s_toks[r] * latent_dim;
                const float w = s_wts[r];
                nc_atomic_add_f32(&latent_accum[base + out_n0], w * c00[i]);
                nc_atomic_add_f32(&latent_accum[base + out_n1], w * c01[i]);
            }
        }
        if (tc0 > 16) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 16 + 2 * i + lane_hi;
                if (r < tc0) {
                    const int64_t base = (int64_t)s_toks[r] * latent_dim;
                    const float w = s_wts[r];
                    nc_atomic_add_f32(&latent_accum[base + out_n0], w * c10[i]);
                    nc_atomic_add_f32(&latent_accum[base + out_n1], w * c11[i]);
                }
            }
        }
        if (has_hi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 2 * i + lane_hi;
                if (r < tc1) {
                    const int64_t base = (int64_t)s_toks[32 + r] * latent_dim;
                    const float w = s_wts[32 + r];
                    nc_atomic_add_f32(&latent_accum[base + out_n0], w * c20[i]);
                    nc_atomic_add_f32(&latent_accum[base + out_n1], w * c21[i]);
                }
            }
            if (tc1 > 16) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = 16 + 2 * i + lane_hi;
                    if (r < tc1) {
                        const int64_t base = (int64_t)s_toks[32 + r] * latent_dim;
                        const float w = s_wts[32 + r];
                        nc_atomic_add_f32(&latent_accum[base + out_n0], w * c30[i]);
                        nc_atomic_add_f32(&latent_accum[base + out_n1], w * c31[i]);
                    }
                }
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim; (void)inter_tok_base;
#endif
}

static bool nc_mxfp4_dec_r4_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_MXFP4_DEC_R4");
        if (!v || !v[0]) return false; // opt-in until same-day A/B proves faster in decode
        return v[0] != '0';
    }();
    return on;
}

// Phase 10C R=4 activation-reuse grouped decode W1 (64 rows/CTA = 4 rows/subwarp, halves CTA count, LUT inits & latent loads)
template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped_r4(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    int inter_tok_base = 0,
    const int32_t* __restrict__ d_n_groups = nullptr) {

    if (d_n_groups != nullptr && (int)blockIdx.y >= d_n_groups[0]) return;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int inter_off = grp.tok_offset - inter_tok_base;
    __shared__ int32_t s_toks[8];
    __shared__ LutT    s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int base_row = blockIdx.x * 64 + sub_wid * 4;
    if (base_row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const int64_t rstride_p = latent_dim >> 1;

    if (cnt == 1 && base_row + 3 < inter_dim) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)(base_row + 0) * rstride_p);
        const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)(base_row + 1) * rstride_p);
        const uint4* wp2 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)(base_row + 2) * rstride_p);
        const uint4* wp3 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)(base_row + 3) * rstride_p);
        const uint8_t* sp0 = grp.w1_scale + (int64_t)(base_row + 0) * n_blocks;
        const uint8_t* sp1 = grp.w1_scale + (int64_t)(base_row + 1) * n_blocks;
        const uint8_t* sp2 = grp.w1_scale + (int64_t)(base_row + 2) * n_blocks;
        const uint8_t* sp3 = grp.w1_scale + (int64_t)(base_row + 3) * n_blocks;
        const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[0] * latent_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 w0 = __ldg(wp0 + blk), w1 = __ldg(wp1 + blk), w2 = __ldg(wp2 + blk), w3 = __ldg(wp3 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            float sc2 = 0.5f * d_e8m0_to_f32(__ldg(sp2 + blk));
            float sc3 = 0.5f * d_e8m0_to_f32(__ldg(sp3 + blk));
            const uint4* xb = xp + (blk << 2);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            dot8_mxfp4_4rows_lut(w0.x, w1.x, w2.x, w3.x, __ldg(xb + 0), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.y, w1.y, w2.y, w3.y, __ldg(xb + 1), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.z, w1.z, w2.z, w3.z, __ldg(xb + 2), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.w, w1.w, w2.w, w3.w, __ldg(xb + 3), s_lut, b0, b1, b2, b3);
            a0 = fmaf(b0, sc0, a0); a1 = fmaf(b1, sc1, a1);
            a2 = fmaf(b2, sc2, a2); a3 = fmaf(b3, sc3, a3);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
            a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
        }
        if (sub_lane == 0) {
            __nv_bfloat16* dst = inter_out + (int64_t)inter_off * inter_dim + base_row;
            dst[0] = nc_f32_to_bf16_dev(d_clamped_relu2(a0, clamp_scale, inv_clamp));
            dst[1] = nc_f32_to_bf16_dev(d_clamped_relu2(a1, clamp_scale, inv_clamp));
            dst[2] = nc_f32_to_bf16_dev(d_clamped_relu2(a2, clamp_scale, inv_clamp));
            dst[3] = nc_f32_to_bf16_dev(d_clamped_relu2(a3, clamp_scale, inv_clamp));
        }
        return;
    }

    if (cnt <= 4) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int row0 = base_row + pair * 2;
            if (row0 >= inter_dim) break;
            const int row1 = row0 + 1;
            const bool has1 = (row1 < inter_dim);
            if (!has1) break;
            const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row0 * rstride_p);
            const uint8_t* sp0 = grp.w1_scale + (int64_t)row0 * n_blocks;
            const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row1 * rstride_p);
            const uint8_t* sp1 = grp.w1_scale + (int64_t)row1 * n_blocks;
            float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
            for (int blk = sub_lane; blk < n_blocks; blk += 8) {
                uint4 wv0 = __ldg(wp0 + blk), wv1 = __ldg(wp1 + blk);
                float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
                float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m >= cnt) break;
                    const uint4* xb = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + (blk << 2);
                    float b0 = 0.0f, b1 = 0.0f;
                    dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
                    acc0[m] = fmaf(b0, sc0, acc0[m]);
                    acc1[m] = fmaf(b1, sc1, acc1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                float s0 = acc0[m], s1 = acc1[m];
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
                if (sub_lane == 0) {
                    const int64_t base = (int64_t)(inter_off + m) * inter_dim;
                    inter_out[base + row0] = nc_f32_to_bf16_dev(d_clamped_relu2(s0, clamp_scale, inv_clamp));
                    inter_out[base + row1] = nc_f32_to_bf16_dev(d_clamped_relu2(s1, clamp_scale, inv_clamp));
                }
            }
        }
        return;
    }

    #pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const int row = base_row + ri;
        if (row >= inter_dim) break;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * rstride_p);
        const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv = __ldg(wp + blk);
            float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + (blk << 2);
                acc[m] += dot32_mxfp4_bf16_lut(wv, sc_half, xb, s_lut);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            float s = acc[m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4); s += __shfl_xor_sync(0xFFFFFFFFu, s, 2); s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (sub_lane == 0) {
                inter_out[(int64_t)(inter_off + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
            }
        }
    }
}

// Phase 10C R=4 activation-reuse grouped decode W2 (16 rows/CTA = 4 rows/warp, halves CTA count, LUT inits & inter_in L1/L2 traffic)
template <typename LutT = float2>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped_r4(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim,
    int inter_tok_base = 0,
    const int32_t* __restrict__ d_n_groups = nullptr,
    float* __restrict__ w2_part_out = nullptr) {

    if (d_n_groups != nullptr && (int)blockIdx.y >= d_n_groups[0]) return;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int inter_off = grp.tok_offset - inter_tok_base;
    __shared__ LutT s_lut[256];
    init_e2m1_pair_lut_128(s_lut);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_row = blockIdx.x * 16 + wid * 4;
    if (base_row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int64_t rstride_p = inter_dim >> 1;

    if (cnt == 1 && base_row + 3 < latent_dim) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)(base_row + 0) * rstride_p);
        const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)(base_row + 1) * rstride_p);
        const uint4* wp2 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)(base_row + 2) * rstride_p);
        const uint4* wp3 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)(base_row + 3) * rstride_p);
        const uint8_t* sp0 = grp.w2_scale + (int64_t)(base_row + 0) * n_blocks;
        const uint8_t* sp1 = grp.w2_scale + (int64_t)(base_row + 1) * n_blocks;
        const uint8_t* sp2 = grp.w2_scale + (int64_t)(base_row + 2) * n_blocks;
        const uint8_t* sp3 = grp.w2_scale + (int64_t)(base_row + 3) * n_blocks;
        const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)inter_off * inter_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 w0 = __ldg(wp0 + blk), w1 = __ldg(wp1 + blk), w2 = __ldg(wp2 + blk), w3 = __ldg(wp3 + blk);
            float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
            float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
            float sc2 = 0.5f * d_e8m0_to_f32(__ldg(sp2 + blk));
            float sc3 = 0.5f * d_e8m0_to_f32(__ldg(sp3 + blk));
            const uint4* xb = xp + (blk << 2);
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            dot8_mxfp4_4rows_lut(w0.x, w1.x, w2.x, w3.x, __ldg(xb + 0), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.y, w1.y, w2.y, w3.y, __ldg(xb + 1), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.z, w1.z, w2.z, w3.z, __ldg(xb + 2), s_lut, b0, b1, b2, b3);
            dot8_mxfp4_4rows_lut(w0.w, w1.w, w2.w, w3.w, __ldg(xb + 3), s_lut, b0, b1, b2, b3);
            a0 = fmaf(b0, sc0, a0); a1 = fmaf(b1, sc1, a1);
            a2 = fmaf(b2, sc2, a2); a3 = fmaf(b3, sc3, a3);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
            a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
        }
        if (lane == 0) {
            const float wt = group_weights[grp.tok_offset];
            if (w2_part_out != nullptr) {
                float* dst = w2_part_out + (int64_t)grp.tok_offset * latent_dim + base_row;
                dst[0] = a0 * wt; dst[1] = a1 * wt; dst[2] = a2 * wt; dst[3] = a3 * wt;
            } else {
                const int tok = group_tok_ids[grp.tok_offset];
                float* dst = latent_accum + (int64_t)tok * latent_dim + base_row;
                nc_atomic_add_f32(dst + 0, a0 * wt);
                nc_atomic_add_f32(dst + 1, a1 * wt);
                nc_atomic_add_f32(dst + 2, a2 * wt);
                nc_atomic_add_f32(dst + 3, a3 * wt);
            }
        }
        return;
    }

    if (cnt <= 4) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int row0 = base_row + pair * 2;
            if (row0 + 1 >= latent_dim) break;
            const int row1 = row0 + 1;
            const uint4* wp0 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row0 * rstride_p);
            const uint8_t* sp0 = grp.w2_scale + (int64_t)row0 * n_blocks;
            const uint4* wp1 = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row1 * rstride_p);
            const uint8_t* sp1 = grp.w2_scale + (int64_t)row1 * n_blocks;
            float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
            for (int blk = lane; blk < n_blocks; blk += 32) {
                uint4 wv0 = __ldg(wp0 + blk), wv1 = __ldg(wp1 + blk);
                float sc0 = 0.5f * d_e8m0_to_f32(__ldg(sp0 + blk));
                float sc1 = 0.5f * d_e8m0_to_f32(__ldg(sp1 + blk));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m >= cnt) break;
                    const uint4* xb = reinterpret_cast<const uint4*>(inter_in + (int64_t)(inter_off + m) * inter_dim) + (blk << 2);
                    float b0 = 0.0f, b1 = 0.0f;
                    dot8_mxfp4_2rows_lut(wv0.x, wv1.x, __ldg(xb + 0), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.y, wv1.y, __ldg(xb + 1), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.z, wv1.z, __ldg(xb + 2), s_lut, b0, b1);
                    dot8_mxfp4_2rows_lut(wv0.w, wv1.w, __ldg(xb + 3), s_lut, b0, b1);
                    acc0[m] = fmaf(b0, sc0, acc0[m]);
                    acc1[m] = fmaf(b1, sc1, acc1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= cnt) break;
                float s0 = warp_reduce_sum(acc0[m]);
                float s1 = warp_reduce_sum(acc1[m]);
                if (lane == 0) {
                    const int idx = grp.tok_offset + m;
                    const float wt = group_weights[idx];
                    if (w2_part_out != nullptr) {
                        w2_part_out[(int64_t)idx * latent_dim + row0] = s0 * wt;
                        w2_part_out[(int64_t)idx * latent_dim + row1] = s1 * wt;
                    } else {
                        const int tok = group_tok_ids[idx];
                        nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row0], s0 * wt);
                        nc_atomic_add_f32(&latent_accum[(int64_t)tok * latent_dim + row1], s1 * wt);
                    }
                }
            }
        }
        return;
    }

    #pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const int row = base_row + ri;
        if (row >= latent_dim) break;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * rstride_p);
        const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv = __ldg(wp + blk);
            float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                const uint4* xb = reinterpret_cast<const uint4*>(inter_in + (int64_t)(inter_off + m) * inter_dim) + (blk << 2);
                acc[m] += dot32_mxfp4_bf16_lut(wv, sc_half, xb, s_lut);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                const int idx = grp.tok_offset + m;
                const float wt = group_weights[idx];
                if (w2_part_out != nullptr) {
                    w2_part_out[(int64_t)idx * latent_dim + row] = s * wt;
                } else {
                    nc_atomic_add_f32(&latent_accum[(int64_t)group_tok_ids[idx] * latent_dim + row], s * wt);
                }
            }
        }
    }
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc, int inter_tok_base, const int32_t* d_n_groups,
    float* w2_part_out, bool w2_colmajor) {
    if (n_groups <= 0) return;
    const bool colm_ok = w2_colmajor && (latent_dim & 127) == 0 && (inter_dim & 31) == 0;
#if !defined(STRATA_USE_HIP)
    if (use_tc && d_n_groups == nullptr && w2_part_out == nullptr && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base);

        dim3 g2((latent_dim + 31) / 32, n_groups);
        if (colm_ok) {
            k_mxfp4_w2_tc_grouped_colmajor<<<g2, 64, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base);
        } else {
            k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base);
        }
        return;
    }
#else
    if (use_tc && d_n_groups == nullptr && w2_part_out == nullptr && current_hip_has_gfx11_wmma() && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base);

        if (colm_ok) {
            dim3 g2((latent_dim + 127) / 128, n_groups);
            k_mxfp4_w2_tc_grouped_colmajor<<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base);
        } else {
            dim3 g2((latent_dim + 31) / 32, n_groups);
            k_mxfp4_w2_tc_grouped<<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base);
        }
        return;
    }
#endif
    if (colm_ok) {
        if (nc_mxfp4_dec_r4_enabled() && (inter_dim & 3) == 0 && (latent_dim & 3) == 0) {
            dim3 g1((inter_dim + 63) / 64, n_groups);
            if (nc_hip_vdot2_enabled()) {
                k_mxfp4_w1_act_grouped_r4<uint32_t><<<g1, 128, 0, stream>>>(
                    latent_in, d_groups, d_group_tok_ids, inter_scratch,
                    inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            } else {
                k_mxfp4_w1_act_grouped_r4<float2><<<g1, 128, 0, stream>>>(
                    latent_in, d_groups, d_group_tok_ids, inter_scratch,
                    inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            }
        } else {
            dim3 g1((inter_dim + 31) / 32, n_groups);
            if (nc_hip_vdot2_enabled()) {
                k_mxfp4_w1_act_grouped<uint32_t><<<g1, 128, 0, stream>>>(
                    latent_in, d_groups, d_group_tok_ids, inter_scratch,
                    inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            } else {
                k_mxfp4_w1_act_grouped<float2><<<g1, 128, 0, stream>>>(
                    latent_in, d_groups, d_group_tok_ids, inter_scratch,
                    inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            }
        }
        const int k_splits = (w2_part_out == nullptr)
            ? nc_w2cm_ksplit_for(n_groups, inter_dim >> 5)
            : 1;
        dim3 g2((latent_dim >> 7) * k_splits, n_groups);
        k_mxfp4_w2_colmajor_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim, k_splits, inter_tok_base, d_n_groups, w2_part_out);
        return;
    }
    if (nc_mxfp4_dec_r4_enabled() && (inter_dim & 3) == 0 && (latent_dim & 3) == 0) {
        dim3 g1((inter_dim + 63) / 64, n_groups);
        dim3 g2((latent_dim + 15) / 16, n_groups);
        if (nc_hip_vdot2_enabled()) {
            k_mxfp4_w1_act_grouped_r4<uint32_t><<<g1, 128, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, inter_scratch,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            k_mxfp4_w2_accum_grouped_r4<uint32_t><<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base, d_n_groups, w2_part_out);
        } else {
            k_mxfp4_w1_act_grouped_r4<float2><<<g1, 128, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, inter_scratch,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
            k_mxfp4_w2_accum_grouped_r4<float2><<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, inter_tok_base, d_n_groups, w2_part_out);
        }
        return;
    }
    dim3 g1((inter_dim + 31) / 32, n_groups);
    dim3 g2((latent_dim + 7) / 8, n_groups);
    if (nc_hip_vdot2_enabled()) {
        k_mxfp4_w1_act_grouped<uint32_t><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
        k_mxfp4_w2_accum_grouped<uint32_t><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim, inter_tok_base, d_n_groups, w2_part_out);
    } else {
        k_mxfp4_w1_act_grouped<float2><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, inter_tok_base, d_n_groups);
        k_mxfp4_w2_accum_grouped<float2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim, inter_tok_base, d_n_groups, w2_part_out);
    }
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

// Phase 13D: Single-pass online softmax argmax + top-1 probability p_max for confidence-calibrated MTP early stop.
__device__ __forceinline__ void d_online_softmax_merge(float& bv, int32_t& bi, float& bs,
                                                       float ov, int32_t oi, float os) {
    if (os <= 0.0f) return;
    if (bs <= 0.0f) {
        bv = ov; bi = oi; bs = os;
    } else if (ov > bv || (ov == bv && oi < bi)) {
        bs = os + bs * __expf(bv - ov);
        bv = ov; bi = oi;
    } else {
        bs = bs + os * __expf(ov - bv);
    }
}

__global__ void k_argmax_conf_f32_p1(const float* __restrict__ logits, int V, float inv_temp,
                                     float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
                                     float* __restrict__ blk_sum) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sum[8];
    const int tid    = threadIdx.x;
    const int gid    = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float   bv = -FLT_MAX;
    int32_t bi = 0;
    float   bs = 0.0f;
    for (int i = gid; i < V; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        const float vs = v * inv_temp;
        if (!isfinite(vs)) continue;
        if (bs <= 0.0f) {
            bv = vs; bi = i; bs = 1.0f;
        } else if (vs > bv || (vs == bv && i < bi)) {
            bs = bs * __expf(bv - vs) + 1.0f;
            bv = vs; bi = i;
        } else {
            bs += __expf(vs - bv);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        const float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
        d_online_softmax_merge(bv, bi, bs, ov, oi, os);
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sum[wid] = bs; }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        float   ws = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            const float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            d_online_softmax_merge(wv, wi, ws, ov, oi, os);
        }
        if (lane == 0) {
            blk_val[blockIdx.x] = wv;
            blk_idx[blockIdx.x] = wi;
            blk_sum[blockIdx.x] = ws;
        }
    }
}

__global__ void k_argmax_conf_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                     const float* __restrict__ blk_sum, int n,
                                     int32_t* __restrict__ out_id, float* __restrict__ out_prob) {
    const int tid = threadIdx.x;
    float   bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    float   bs = (tid < n) ? blk_sum[tid] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        const float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
        d_online_softmax_merge(bv, bi, bs, ov, oi, os);
    }
    if (tid == 0) {
        *out_id   = bi;
        *out_prob = (bs > 0.0f) ? fminf(1.0f, fmaxf(0.0f, 1.0f / bs)) : 0.0f;
    }
}

void nc_argmax_conf_f32(const float* logits, int V, float inv_temp,
                        int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    if (V <= 0) return;
    const float it = (inv_temp > 0.0f && std::isfinite(inv_temp))
        ? std::clamp(inv_temp, 1e-3f, 100.0f)
        : 1.0f;
    constexpr int blocks = 32;
    k_argmax_conf_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, it, d_out_val + 1, d_out_id + 1, d_out_val + 1 + blocks);
    k_argmax_conf_f32_p2<<<1, 32, 0, stream>>>(
        d_out_val + 1, d_out_id + 1, d_out_val + 1 + blocks, blocks, d_out_id, d_out_val);
}

__global__ void k_argmax_f32_p1_batched(const float* __restrict__ logits, int V,
                                        float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int row = blockIdx.y;
    const float* lrow = logits + (int64_t)row * V;
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = lrow[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            const int out_i = row * gridDim.x + blockIdx.x;
            blk_val[out_i] = wv;
            blk_idx[out_i] = wi;
        }
    }
}

__global__ void k_argmax_f32_p2_batched(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                        int n_blocks, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    const int row = blockIdx.y;
    const int base = row * n_blocks;
    int tid = threadIdx.x;
    float bv = (tid < n_blocks) ? blk_val[base + tid] : -FLT_MAX;
    int32_t bi = (tid < n_blocks) ? blk_idx[base + tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { out_id[row] = bi; out_val[row] = bv; }
}

void nc_argmax_f32_batched(const float* logits, int V, int B, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    if (B <= 0) return;
    if (B == 1) {
        nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
        return;
    }
    const int blocks = 32;
    k_argmax_f32_p1_batched<<<dim3(blocks, B), 256, 0, stream>>>(logits, V, d_out_val + B, d_out_id + B);
    k_argmax_f32_p2_batched<<<dim3(1, B), 32, 0, stream>>>(d_out_val + B, d_out_id + B, blocks, d_out_id, d_out_val);
}

__device__ __forceinline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Provably open interval (0, 1): odd integers [1, 2^24-1] * 2^-24, exact in float32, never 0.0f or 1.0f.
    return nc_u23_to_open_u01((uint32_t)(z >> 41));
}

__global__ void k_sample_gumbel_f32_p1(const float* __restrict__ logits, int V,
                                       const float* __restrict__ d_max_val,
                                       float inv_temp, float min_log_cut_off, uint64_t seed,
                                       float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -logf(-logf(u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    k_sample_gumbel_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, d_out_val, inv_t, min_off, seed, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void k_filter_logits_f32(const float* __restrict__ logits, int V,
                                    const float* __restrict__ d_max_val, float min_log_cut_off,
                                    int32_t* __restrict__ d_cand_cnt,
                                    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_id,
                                    int max_cands) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = atomicAdd(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    // Preserve exact disabled min_p semantics: never substitute an arbitrary 1e-6 cutoff.
    // When min_p <= 0, min_off = -1e30f retains the full vocabulary (overflowing max_cands cleanly if V > max_cands).
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    k_filter_logits_f32<<<32, 256, 0, stream>>>(
        logits, V, d_max_val, min_off, d_cand_cnt, d_cand_val, d_cand_id, max_cands);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    // Pascal: Windows drivers refuse to load a sm_6x module that contains system-scope atomics (CUDA_ERROR_NOT_SUPPORTED)
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
    __threadfence_system();
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(const_cast<uint32_t*>(ptr),
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__HIP_DEVICE_COMPILE__)
    // RDNA3 (gfx1100) s_memrealtime / wall_clock64() ticks at 100 MHz (10 ns/tick).
    return static_cast<uint64_t>(wall_clock64()) * 10ULL;
#else
    return 0ULL;
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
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
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
        int ticket = atomicAdd(d_blocks_finished, 1);  // device memory, one GPU: device scope is enough
#else
        int ticket = atomicAdd_system(d_blocks_finished, 1);
#endif
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}

// ---- Single-Submission Queue-Ahead GPU<->CPU Decode Mailbox (Sprint 9B.2) ----
__global__ void __launch_bounds__(32, 1) k_update_slot_table_batch(
    int32_t* __restrict__ d_expert_to_slot, int E, NcSlotUpdateBatch upd) {
    const int i = threadIdx.x;
    if (i < upd.count) {
        const int e = upd.expert[i];
        if (e >= 0 && e < E) d_expert_to_slot[e] = upd.slot[i];
    }
}

void nc_update_slot_table_batch(int32_t* d_expert_to_slot, int E,
                                const NcSlotUpdateBatch& upd, cudaStream_t stream) {
    if (!d_expert_to_slot || E <= 0 || upd.count <= 0) return;
    k_update_slot_table_batch<<<1, 32, 0, stream>>>(d_expert_to_slot, E, upd);
}

__device__ __forceinline__ void nc_mb_partition_and_publish_body(
    const int32_t* __restrict__ s_ids,
    const float* __restrict__ s_wts,
    const int32_t* __restrict__ s_slots,
    int32_t* __restrict__ s_u_exp,
    int32_t* __restrict__ s_u_slot,
    int32_t* __restrict__ s_u_cnt,
    int32_t* __restrict__ s_u_off,
    int16_t* __restrict__ s_pair_grp,
    int32_t& s_n_cold,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
    const __nv_bfloat16* __restrict__ d_latent_in,
    GpuExpertGroup* __restrict__ d_hot_groups,
    int32_t* __restrict__ d_hot_toks,
    float* __restrict__ d_hot_wts,
    int32_t* __restrict__ d_hot_ngrp,
    int32_t* __restrict__ d_n_cold,
    NcMailLayerReq* __restrict__ d_req,
    NcMailTokHot* __restrict__ d_tok_hot,
    int T, int E, int K, int L, uint32_t step_seq) {

    const int tid = threadIdx.x;
    const int total_pairs = T * K;
    const int total_lat   = T * L;

    if (tid == 0) {
        int nc = 0, nh = 0, ng = 0;
        int tok_cnt[NcMailLayerReq::MAX_T];
        if (d_tok_hot != nullptr) {
            for (int t = 0; t < T; ++t) tok_cnt[t] = 0;
        }
        if (T == 1) {
            for (int i = 0; i < total_pairs; ++i) {
                const int32_t e = s_ids[i];
                if (e < 0 || e >= E) continue;
                const int32_t sl = s_slots[i];
                if (sl >= 0) {
                    const uint8_t* base = d_expert_pool + (size_t)sl * slot_stride;
                    GpuExpertGroup grp;
                    grp.w1_packed  = base;
                    grp.w1_scale   = base + off_s1;
                    grp.w2_packed  = base + off_w2;
                    grp.w2_scale   = base + off_s2;
                    grp.tok_offset = nh;
                    grp.count      = 1;
                    d_hot_groups[nh] = grp;
                    d_hot_toks[nh]   = 0;
                    d_hot_wts[nh]    = s_wts[i];
                    if (d_tok_hot != nullptr) {
                        d_tok_hot->task[0][tok_cnt[0]++] = nh;
                    }
                    ++nh;
                } else {
                    d_req->cold_tok[nc] = 0;
                    d_req->cold_exp[nc] = e;
                    d_req->cold_wt[nc]  = s_wts[i];
                    ++nc;
                }
            }
            ng = nh;
        } else {
            for (int i = 0; i < total_pairs; ++i) {
                const int32_t e = s_ids[i];
                if (e < 0 || e >= E) { s_pair_grp[i] = -1; continue; }
                const int32_t tok = i / K;
                const int32_t sl  = s_slots[i];
                if (sl >= 0) {
                    int found = -1;
                    for (int g = 0; g < ng; ++g) {
                        if (s_u_exp[g] == e && s_u_cnt[g] < 8) { found = g; break; }
                    }
                    if (found < 0) {
                        found = ng++;
                        s_u_exp[found]  = e;
                        s_u_slot[found] = sl;
                        s_u_cnt[found]  = 0;
                    }
                    s_pair_grp[i] = (int16_t)found;
                    s_u_cnt[found]++;
                    ++nh;
                } else {
                    s_pair_grp[i] = -1;
                    d_req->cold_tok[nc] = tok;
                    d_req->cold_exp[nc] = e;
                    d_req->cold_wt[nc]  = s_wts[i];
                    ++nc;
                }
            }
            int cur_off = 0;
            for (int g = 0; g < ng; ++g) {
                s_u_off[g] = cur_off;
                const uint8_t* base = d_expert_pool + (size_t)s_u_slot[g] * slot_stride;
                GpuExpertGroup grp;
                grp.w1_packed  = base;
                grp.w1_scale   = base + off_s1;
                grp.w2_packed  = base + off_w2;
                grp.w2_scale   = base + off_s2;
                grp.tok_offset = cur_off;
                grp.count      = s_u_cnt[g];
                d_hot_groups[g] = grp;
                cur_off += s_u_cnt[g];
            }
            for (int i = 0; i < total_pairs; ++i) {
                const int g = (int)s_pair_grp[i];
                if (g >= 0) {
                    const int pos = s_u_off[g]++;
                    const int tok = i / K;
                    d_hot_toks[pos] = tok;
                    d_hot_wts[pos]  = s_wts[i];
                    if (d_tok_hot != nullptr) {
                        d_tok_hot->task[tok][tok_cnt[tok]++] = pos;
                    }
                }
            }
        }
        if (d_tok_hot != nullptr) {
            for (int t = 0; t < T; ++t) d_tok_hot->cnt[t] = tok_cnt[t];
        }
        d_req->T      = T;
        d_req->K      = K;
        d_req->n_cold = nc;
        d_req->n_hot  = nh;
        d_n_cold[0]   = nc;
        d_hot_ngrp[0] = ng;
        s_n_cold      = nc;
    }
    __syncthreads();

    // Only stream BF16->FP32 latent over PCIe when at least one cold CPU expert is needed!
    if (s_n_cold > 0) {
        if ((total_lat & 3) == 0) {
            const uint2* in4 = reinterpret_cast<const uint2*>(d_latent_in);
            float4* out4     = reinterpret_cast<float4*>(d_req->latent);
            const int n4     = total_lat >> 2;
            for (int i = tid; i < n4; i += 256) {
                const uint2 v = in4[i];
                const float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                const float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                out4[i] = make_float4(p0.x, p0.y, p1.x, p1.y);
            }
        } else {
            for (int i = tid; i < total_lat; i += 256) {
                d_req->latent[i] = nc_bf16_to_f32_dev(d_latent_in[i]);
            }
        }
    }

    // System-scope fence on EVERY thread/wave before thread 0 releases req_seq to host CPU!
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        nc_st_release_sys_u32(&d_req->req_seq, step_seq);
    }
}

__global__ void __launch_bounds__(256, 2) k_moe_mail_publish(
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_wts,
    const int32_t* __restrict__ d_expert_to_slot,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
    const __nv_bfloat16* __restrict__ d_latent_in,
    float* __restrict__ d_latent_accum,
    GpuExpertGroup* __restrict__ d_hot_groups,
    int32_t* __restrict__ d_hot_toks,
    float* __restrict__ d_hot_wts,
    int32_t* __restrict__ d_hot_ngrp,
    int32_t* __restrict__ d_n_cold,
    NcMailLayerReq* __restrict__ d_req,
    NcMailTokHot* __restrict__ d_tok_hot,
    int T, int E, int K, int L, uint32_t step_seq) {

    const int tid = threadIdx.x;
    const int total_pairs = T * K;
    const int total_lat   = T * L;

    __shared__ int32_t s_ids[NcMailLayerReq::MAX_PAIRS];
    __shared__ float   s_wts[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_slots[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_exp[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_slot[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_cnt[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_off[NcMailLayerReq::MAX_PAIRS];
    __shared__ int16_t s_pair_grp[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_n_cold;

    for (int i = tid; i < total_pairs; i += 256) {
        const int32_t e = d_topk_ids[i];
        s_ids[i]   = e;
        s_wts[i]   = d_topk_wts[i];
        s_slots[i] = (e >= 0 && e < E) ? d_expert_to_slot[e] : -1;
        d_req->all_ids[i] = e;
    }

    // Fold d_latent_accum zeroing into publish kernel when legacy accum buffer is used
    if (d_latent_accum != nullptr) {
        if ((total_lat & 3) == 0) {
            float4* acc4 = reinterpret_cast<float4*>(d_latent_accum);
            const int n4 = total_lat >> 2;
            for (int i = tid; i < n4; i += 256) acc4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int i = tid; i < total_lat; i += 256) d_latent_accum[i] = 0.0f;
        }
    }
    __syncthreads();

    nc_mb_partition_and_publish_body(
        s_ids, s_wts, s_slots, s_u_exp, s_u_slot, s_u_cnt, s_u_off, s_pair_grp, s_n_cold,
        d_expert_pool, slot_stride, off_s1, off_w2, off_s2,
        d_latent_in, d_hot_groups, d_hot_toks, d_hot_wts, d_hot_ngrp, d_n_cold,
        d_req, d_tok_hot, T, E, K, L, step_seq);
}

void nc_moe_mail_publish(const int32_t* d_topk_ids, const float* d_topk_wts,
                         const int32_t* d_expert_to_slot, const uint8_t* d_expert_pool,
                         size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
                         const __nv_bfloat16* d_latent_in, float* d_latent_accum,
                         GpuExpertGroup* d_hot_groups, int32_t* d_hot_toks, float* d_hot_wts,
                         int32_t* d_hot_ngrp, int32_t* d_n_cold,
                         NcMailLayerReq* d_req,
                         int T, int E, int K, int L, uint32_t step_seq,
                         cudaStream_t stream,
                         NcMailTokHot* d_tok_hot) {
    k_moe_mail_publish<<<1, 256, 0, stream>>>(
        d_topk_ids, d_topk_wts, d_expert_to_slot, d_expert_pool,
        slot_stride, off_s1, off_w2, off_s2,
        d_latent_in, d_latent_accum,
        d_hot_groups, d_hot_toks, d_hot_wts, d_hot_ngrp, d_n_cold,
        d_req, d_tok_hot, T, E, K, L, step_seq);
}

// Single-launch fused router Top-K + hot/cold partition + coherent mailbox publish (E <= 512, T <= 8, K <= 16)
__global__ void __launch_bounds__(256, 2) k_moe_router_topk_and_mail_publish(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    const int32_t* __restrict__ d_expert_to_slot,
    const uint8_t* __restrict__ d_expert_pool,
    size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
    const __nv_bfloat16* __restrict__ d_latent_in,
    float* __restrict__ d_latent_accum,
    GpuExpertGroup* __restrict__ d_hot_groups,
    int32_t* __restrict__ d_hot_toks,
    float* __restrict__ d_hot_wts,
    int32_t* __restrict__ d_hot_ngrp,
    int32_t* __restrict__ d_n_cold,
    NcMailLayerReq* __restrict__ d_req,
    NcMailTokHot* __restrict__ d_tok_hot,
    int T, int E, int K, int L,
    float routed_scale, bool bias_in_score_space, uint32_t step_seq) {

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int e0   = tid;
    const int e1   = tid + 256;

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    __shared__ int32_t s_ids[NcMailLayerReq::MAX_PAIRS];
    __shared__ float   s_wts[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_slots[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_exp[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_slot[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_cnt[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_u_off[NcMailLayerReq::MAX_PAIRS];
    __shared__ int16_t s_pair_grp[NcMailLayerReq::MAX_PAIRS];
    __shared__ int32_t s_n_cold;

    // Load router biases ONCE across all T tokens
    float b0 = (biases != nullptr && e0 < E) ? biases[e0] : 0.0f;
    float b1 = (biases != nullptr && e1 < E) ? biases[e1] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;

    for (int t = 0; t < T; ++t) {
        const float* l_row = logits + (int64_t)t * E;
        int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
        int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
        float ky0 = -FLT_MAX, sc0 = 0.0f;
        float ky1 = -FLT_MAX, sc1 = 0.0f;
        if (e0 < E) {
            const float lg = l_row[e0];
            sc0 = nc_safe_sigmoid(lg);
            ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b0) : (lg + b0));
        }
        if (e1 < E) {
            const float lg = l_row[e1];
            sc1 = nc_safe_sigmoid(lg);
            ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b1) : (lg + b1));
        }

        float sum_w = 0.0f;
        const int base = t * K;
        for (int k = 0; k < K; ++k) {
            float   bv = ky0;
            int32_t bi = id0;
            float   bs = sc0;
            if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
            }
            if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
            __syncthreads();

            if (wid == 0) {
                float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
                int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
                float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                    float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                    if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
                }
                if (lane == 0) {
                    s_win = wi;
                    const bool valid_win = (wi >= 0 && wi < E);
                    s_ids[base + k] = valid_win ? wi : 0;
                    const float safe_ws = valid_win ? ws : 0.0f;
                    s_out_w[k] = safe_ws;
                    sum_w += safe_ws;
                }
            }
            __syncthreads();

            const int32_t win = s_win;
            if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
            if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
        }
        if (tid == 0) {
            const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
            for (int k = 0; k < K; ++k) s_wts[base + k] = s_out_w[k] * inv;
        }
        __syncthreads();
    }

    const int total_pairs = T * K;
    const int total_lat   = T * L;
    for (int i = tid; i < total_pairs; i += 256) {
        const int32_t e = s_ids[i];
        s_slots[i] = (e >= 0 && e < E) ? d_expert_to_slot[e] : -1;
        d_req->all_ids[i] = e;
    }

    if (d_latent_accum != nullptr) {
        if ((total_lat & 3) == 0) {
            float4* acc4 = reinterpret_cast<float4*>(d_latent_accum);
            const int n4 = total_lat >> 2;
            for (int i = tid; i < n4; i += 256) acc4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int i = tid; i < total_lat; i += 256) d_latent_accum[i] = 0.0f;
        }
    }
    __syncthreads();

    nc_mb_partition_and_publish_body(
        s_ids, s_wts, s_slots, s_u_exp, s_u_slot, s_u_cnt, s_u_off, s_pair_grp, s_n_cold,
        d_expert_pool, slot_stride, off_s1, off_w2, off_s2,
        d_latent_in, d_hot_groups, d_hot_toks, d_hot_wts, d_hot_ngrp, d_n_cold,
        d_req, d_tok_hot, T, E, K, L, step_seq);
}

void nc_moe_router_topk_and_mail_publish(const float* router_logits, const float* router_biases,
                                         const int32_t* d_expert_to_slot, const uint8_t* d_expert_pool,
                                         size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
                                         const __nv_bfloat16* d_latent_in, float* d_latent_accum,
                                         GpuExpertGroup* d_hot_groups, int32_t* d_hot_toks, float* d_hot_wts,
                                         int32_t* d_hot_ngrp, int32_t* d_n_cold,
                                         NcMailLayerReq* d_req,
                                         int T, int E, int K, int L,
                                         float routed_scale, bool bias_in_score_space,
                                         uint32_t step_seq, cudaStream_t stream,
                                         NcMailTokHot* d_tok_hot) {
    if (T <= 0 || K <= 0 || E <= 0) return;
    k_moe_router_topk_and_mail_publish<<<1, 256, 0, stream>>>(
        router_logits, router_biases, d_expert_to_slot, d_expert_pool,
        slot_stride, off_s1, off_w2, off_s2,
        d_latent_in, d_latent_accum,
        d_hot_groups, d_hot_toks, d_hot_wts, d_hot_ngrp, d_n_cold,
        d_req, d_tok_hot, T, E, K, L,
        routed_scale, bias_in_score_space, step_seq);
}

__global__ void __launch_bounds__(256, 2) k_moe_mb_wait_and_rmsnorm(
    const float* __restrict__ d_latent_accum,
    const int32_t* __restrict__ d_n_cold,
    const NcMailLayerResp* __restrict__ d_resp,
    NcMailControl* __restrict__ d_ctrl,
    int layer_idx, uint32_t step_seq,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int L, float eps,
    uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz,
    uint64_t timeout_ns,
    const float* __restrict__ d_w2_part,
    const NcMailTokHot* __restrict__ d_tok_hot) {

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_warp[8];
    __shared__ int32_t s_n_cold;
    __shared__ int32_t s_aborted;
    __shared__ int32_t s_nh;
    __shared__ int32_t s_hot_tasks[NcMailLayerReq::MAX_K];

    const bool use_part = (d_w2_part != nullptr && d_tok_hot != nullptr);
    if (use_part) {
        if (tid == 0) s_nh = d_tok_hot->cnt[t];
        if (tid < NcMailLayerReq::MAX_K) s_hot_tasks[tid] = d_tok_hot->task[t][tid];
    }

    if (tid == 0) {
        const int32_t nc = d_n_cold[0];
        s_n_cold  = nc;
        s_aborted = 0;
        if (nc > 0) {
            const uint64_t t0 = nc_globaltimer_ns();
            uint64_t iters = 0;
            constexpr uint64_t kMaxSpinIters = 100000000ULL;
            while ((int32_t)(nc_ld_acquire_sys_u32(&d_resp->resp_seq) - step_seq) < 0) {
                ++iters;
                if ((iters & 63ULL) == 0ULL) {
                    if (d_ctrl != nullptr && nc_ld_acquire_sys_u32(&d_ctrl->abort_flag) != 0u) {
                        s_aborted = 1;
                        break;
                    }
                    if (timeout_ns > 0ULL) {
                        const uint64_t now = nc_globaltimer_ns();
                        if ((now >= t0 && (now - t0) >= timeout_ns) || (iters >= kMaxSpinIters)) {
                            if (d_ctrl != nullptr) {
                                nc_st_release_sys_u32(&d_ctrl->timed_out_layer, (uint32_t)(layer_idx + 1));
                                nc_st_release_sys_u32(&d_ctrl->abort_flag, 1u);
                            }
                            s_aborted = 1;
                            break;
                        }
                    }
                }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(64);
#elif defined(__HIP_DEVICE_COMPILE__)
                if (t == 0) __builtin_amdgcn_s_sleep(1);
                else        __builtin_amdgcn_s_sleep(2);
#endif
            }
        }
    }
    __syncthreads();
    if (s_aborted != 0) return;

    const bool has_cold = (s_n_cold > 0);
    if (has_cold) {
        // Ensure every wave sees fresh host-written cpu_out before loading
        __threadfence_system();
    }

    const int nh = use_part ? s_nh : 0;
    const float* a_row = use_part ? nullptr : (d_latent_accum + (int64_t)t * L);
    const volatile float* b_row = has_cold ? (d_resp->cpu_out + (int64_t)t * L) : nullptr;
    __nv_bfloat16* dst = out + (int64_t)t * L;

    float sumsq = 0.0f;
    float regs[8];
    const bool cache_regs = (L <= 2048);
    if (cache_regs) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = tid + k * 256;
            if (h < L) {
                float x = 0.0f;
                if (use_part) {
                    for (int j = 0; j < nh; ++j) {
                        x += d_w2_part[(int64_t)s_hot_tasks[j] * L + h];
                    }
                } else {
                    x = a_row[h];
                }
                if (has_cold) x += b_row[h];
                regs[k] = x;
                sumsq = fmaf(x, x, sumsq);
            }
        }
    } else {
        for (int h = tid; h < L; h += 256) {
            float x = 0.0f;
            if (use_part) {
                for (int j = 0; j < nh; ++j) {
                    x += d_w2_part[(int64_t)s_hot_tasks[j] * L + h];
                }
            } else {
                x = a_row[h];
            }
            if (has_cold) x += b_row[h];
            sumsq = fmaf(x, x, sumsq);
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)L + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    if (cache_regs) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = tid + k * 256;
            if (h < L) {
                const __nv_bfloat16 ob = nc_f32_to_bf16_dev(regs[k] * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
                dst[h] = ob;
                if (out_act_q8 != nullptr) {
                    d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                          out_act_q8 + (size_t)t * cs, L, dsz);
                }
            }
        }
    } else {
        for (int h = tid; h < L; h += 256) {
            float x = 0.0f;
            if (use_part) {
                for (int j = 0; j < nh; ++j) {
                    x += d_w2_part[(int64_t)s_hot_tasks[j] * L + h];
                }
            } else {
                x = a_row[h];
            }
            if (has_cold) x += b_row[h];
            const __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
            dst[h] = ob;
            if (out_act_q8 != nullptr) {
                d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                      out_act_q8 + (size_t)t * cs, L, dsz);
            }
        }
    }
}

void nc_moe_mb_wait_and_rmsnorm(const float* d_latent_accum,
                                const int32_t* d_n_cold,
                                const NcMailLayerResp* d_resp,
                                NcMailControl* d_ctrl,
                                int layer_idx, uint32_t step_seq,
                                const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int L, float eps,
                                cudaStream_t stream,
                                uint8_t* out_act_q8,
                                uint64_t timeout_ns,
                                const float* d_w2_part,
                                const NcMailTokHot* d_tok_hot) {
    if (T <= 0 || L <= 0) return;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= NcMailLayerReq::MAX_T && (L & 31) == 0);
    k_moe_mb_wait_and_rmsnorm<<<T, 256, 0, stream>>>(
        d_latent_accum, d_n_cold, d_resp, d_ctrl, layer_idx, step_seq,
        norm_w, out, L, eps,
        fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(L) : 0,
        fuse_q8 ? nc_act_img_dsz(L) : 0,
        timeout_ns, d_w2_part, d_tok_hot);
}

__global__ void k_copy_rows_bf16(const __nv_bfloat16* __restrict__ src_base,
                                 __nv_bfloat16* __restrict__ dst_base,
                                 NcCopyRows8 map, int H) {
    const int bi = blockIdx.x;
    const __nv_bfloat16* s = src_base + (size_t)map.src_row[bi] * (size_t)H;
    __nv_bfloat16* d       = dst_base + (size_t)map.dst_row[bi] * (size_t)H;
    if ((H & 7) == 0 && (((uintptr_t)s | (uintptr_t)d) & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4       = reinterpret_cast<uint4*>(d);
        const int n4    = H >> 3;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) d[i] = s[i];
    }
}

void nc_copy_rows_bf16(const __nv_bfloat16* src_base, __nv_bfloat16* dst_base,
                       NcCopyRows8 map, int count, int H, cudaStream_t stream) {
    if (count <= 0 || H <= 0) return;
    if (count > 8) count = 8;
    k_copy_rows_bf16<<<count, 256, 0, stream>>>(src_base, dst_base, map, H);
}

__device__ __forceinline__ uint4 nc_ld_cs_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

template <int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_dual_f32_bf16(const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ W0, float* __restrict__ C0, int N0,
                          const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ C1, int N1,
                          int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N0 + N1) return;
    const bool is0 = (row < N0);
    const int r = is0 ? row : (row - N0);
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>((is0 ? W0 : W1) + (int64_t)r * K);

    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) {
            if (is0) C0[(int64_t)m * N0 + r] = s;
            else     C1[(int64_t)m * N1 + r] = nc_f32_to_bf16_dev(s);
        }
    }
}

void nc_bf16_linear_dual_f32_bf16(const __nv_bfloat16* A,
                                  const __nv_bfloat16* W0, float* C0, int N0,
                                  const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                                  int M, int K, cudaStream_t stream) {
    const int blocks = (N0 + N1 + 3) / 4;
    switch (M) {
        case 1: k_bf16_gemv_dual_f32_bf16<1><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 2: k_bf16_gemv_dual_f32_bf16<2><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 3: k_bf16_gemv_dual_f32_bf16<3><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 4: k_bf16_gemv_dual_f32_bf16<4><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 5: k_bf16_gemv_dual_f32_bf16<5><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 6: k_bf16_gemv_dual_f32_bf16<6><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 7: k_bf16_gemv_dual_f32_bf16<7><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        default: k_bf16_gemv_dual_f32_bf16<8><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_tri_bf16(const __nv_bfloat16* __restrict__ A,
                     const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ C0, int N0,
                     const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ C1, int N1,
                     const __nv_bfloat16* __restrict__ W2, __nv_bfloat16* __restrict__ C2, int N2,
                     int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N0 + N1 + N2) return;
    const int part = (row < N0) ? 0 : (row < N0 + N1 ? 1 : 2);
    const int r = (part == 0) ? row : (part == 1 ? row - N0 : row - N0 - N1);
    const __nv_bfloat16* Wp = (part == 0) ? W0 : (part == 1 ? W1 : W2);
    __nv_bfloat16* Cp = (part == 0) ? C0 : (part == 1 ? C1 : C2);
    const int Np = (part == 0) ? N0 : (part == 1 ? N1 : N2);
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(Wp + (int64_t)r * K);

    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) Cp[(int64_t)m * Np + r] = nc_f32_to_bf16_dev(s);
    }
}

void nc_bf16_linear_tri_bf16(const __nv_bfloat16* A,
                             const __nv_bfloat16* W0, __nv_bfloat16* C0, int N0,
                             const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                             const __nv_bfloat16* W2, __nv_bfloat16* C2, int N2,
                             int M, int K, cudaStream_t stream) {
    const int blocks = (N0 + N1 + N2 + 3) / 4;
    switch (M) {
        case 1: k_bf16_gemv_tri_bf16<1><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 2: k_bf16_gemv_tri_bf16<2><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 3: k_bf16_gemv_tri_bf16<3><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 4: k_bf16_gemv_tri_bf16<4><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 5: k_bf16_gemv_tri_bf16<5><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 6: k_bf16_gemv_tri_bf16<6><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 7: k_bf16_gemv_tri_bf16<7><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        default: k_bf16_gemv_tri_bf16<8><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void mega_reduce8(float (&v)[8]) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}

__global__ void __launch_bounds__(256) k_gdp_t1_fused(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;
    float cw[3][4];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w = (ch < NQ) ? q_w + (int64_t)(h * NQ + ch) * 4
                                   : (ch < NQ + NK) ? k_w + (int64_t)(h * NK + (ch - NQ)) * 4
                                                    : v_w + (int64_t)(h * NV + (ch - NQ - NK)) * 4;
            cw[i][0] = nc_bf16_to_f32_dev(w[0]); cw[i][1] = nc_bf16_to_f32_dev(w[1]); cw[i][2] = nc_bf16_to_f32_dev(w[2]); cw[i][3] = nc_bf16_to_f32_dev(w[3]);
        }
    }
    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];
    const float onw_t = tid < DV ? nc_bf16_to_f32_dev(onw[(int64_t)h * DV + tid]) : 0.f;
    ncpdl::trigger();
    ncpdl::wait();
    const float dec_raw = nc_bf16_to_f32_dev(decay_raw[h]);
    float beta_raw_f[NHH];
    #pragma unroll
    for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = nc_bf16_to_f32_dev(beta_raw[h * NHH + hh]);
    const float gate_t = tid < DV ? nc_bf16_to_f32_dev(gate[(int64_t)h * DV + tid]) : 0.f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            const __nv_bfloat16 *in;
            __nv_bfloat16 *cst, *dst;
            int c;
            if (ch < NQ) { c = h * NQ + ch; in = q_in; cst = q_st; dst = s_q + ch; }
            else if (ch < NQ + NK) { c = h * NK + (ch - NQ); in = k_in; cst = k_st; dst = s_k + (ch - NQ); }
            else { c = h * NV + (ch - NQ - NK); in = v_in; cst = v_st; dst = s_v + (ch - NQ - NK); }
            __nv_bfloat16* st = cst + (int64_t)c * 3;
            const float s0c = nc_bf16_to_f32_dev(st[0]), s1c = nc_bf16_to_f32_dev(st[1]), s2c = nc_bf16_to_f32_dev(st[2]);
            const float x = nc_bf16_to_f32_dev(in[c]);
            const float y = fmaf(s0c, cw[i][0], fmaf(s1c, cw[i][1], fmaf(s2c, cw[i][2], x * cw[i][3])));
            *dst = nc_f32_to_bf16_dev(d_silu(y));
            st[0] = nc_f32_to_bf16_dev(s1c);
            st[1] = nc_f32_to_bf16_dev(s2c);
            st[2] = nc_f32_to_bf16_dev(x);
        }
    }
    __syncthreads();
    {
        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(fmaf(k23.y, k23.y, fmaf(k23.x, k23.x, fmaf(k01.y, k01.y, k01.x * k01.x))));
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = fmaf(s[r].w, kw, fmaf(s[r].z, kz, fmaf(s[r].y, ky, s[r].x * kx)));
            mega_reduce8(kv);
            const float beta_f = d_sigmoid(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y); s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(fmaf(q23.y, q23.y, fmaf(q23.x, q23.x, fmaf(q01.y, q01.y, q01.x * q01.x))));
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = fmaf(s[r].w, qw, fmaf(s[r].z, qz, fmaf(s[r].y, qy, s[r].x * qx)));
        mega_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = nc_f32x2_to_bf162_bits(o[2 * j], o[2 * j + 1]);
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    }
    __syncthreads();
    float g = 0.f;
    if (tid < DV) {
        g = nc_bf16_to_f32_dev(s_o[tid]) * d_silu(gate_t);
        const float sq = warp_reduce_sum(g * g);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid < DV) {
        const float inv_rms = rsqrtf(fmaf(s_w[0] + s_w[1], 1.0f / (float)DV, eps));
        out[(int64_t)h * DV + tid] = nc_f32_to_bf16_dev(g * inv_rms * onw_t);
    }
}

void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream) {
    ncpdl::launch(k_gdp_t1_fused, dim3(n_heads), dim3(256), 0, stream, q_in, q_st, q_w, k_in, k_st, k_w, v_in, v_st, v_w, decay_raw, beta_raw,
                  A_log, dt_bias, ssm_state, gate, o_norm_w, out, n_heads, decay_lower_bound, eps);
}
#else
void nc_gdp_t1_fused(const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const float*, float*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, float, float, cudaStream_t) {}
#endif

__global__ void k_rollback_copy(const NcRollbackDesc* __restrict__ desc, int accepted) {
    const NcRollbackDesc r = desc[blockIdx.y];
    const uint8_t* src = static_cast<const uint8_t*>(r.hist) + (size_t)accepted * r.bytes;
    uint8_t* dst = static_cast<uint8_t*>(r.dst);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)r.bytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < r.bytes / 16; i += stride) d4[i] = s4[i];
    } else {
        for (size_t i = tid; i < r.bytes; i += stride) dst[i] = src[i];
    }
}

void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream) {
    if (n_desc <= 0) return;
    const size_t n16 = (max_bytes + 15) / 16;
    const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>(64, (n16 + 255) / 256));
    k_rollback_copy<<<dim3(gx, (unsigned)n_desc), 256, 0, stream>>>(d_desc, accepted);
}

#include "nc_trunk_fused.inc"

}  // namespace strata::nemochonk
