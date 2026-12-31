// engine/src/glimmer/hip/glimmer_hip_quant.cu - Cleanroom AMD HIP Wave32 DP4A/v_perm_b32/DPP
// K-quant/I-quant/NVFP4/Q2_0 direct Q8_1 GEMV, fused heterogeneous SwiGLU FFN, QKVg, and tiled dequant
// across RDNA2 (gfx103x), RDNA3/3.5 (gfx11xx), and RDNA4 (gfx12xx) with 0 register spills.
#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_quant.cuh"
#include "../nc_iq_tables.hpp"
#include "../glimmer_pdl.cuh"
#include <strata/kernels/raw_buffer.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace strata::nemochonk {

enum class NcQuantType : uint8_t {
    BF16 = 0, FP8_B32 = 1, F32 = 2, F16 = 3,
    Q8_0 = 4, Q3_K = 5, Q4_K = 6, Q5_K = 7, Q6_K = 8,
    MXFP4_OCP = 9, MXFP4_BLK = 10, S4_K = 11, S3_K = 12, S2_K = 13,
    IQ2_XXS = 14, IQ2_XS = 15, IQ3_XXS = 16, Q2_K = 17, IQ1_S = 18,
    IQ4_NL = 19, IQ3_S = 20, IQ2_S = 21, IQ4_XS = 22, IQ1_M = 23,
    Q4_0 = 24, Q4_1 = 25, Q5_0 = 26, Q5_1 = 27, S8_K = 28, S6_K = 29,
    S2_E8P = 30, Q2_0 = 31, NVFP4 = 32,
    RP_Q2 = 33, RP_Q3 = 34, RP_Q4_IQ3S = 35, RP_Q4_IQ3XXS = 36,
    RP_Q8_T16 = 37,
    RP_T16_Q2 = 38, RP_T16_Q3 = 39, RP_T16_IQ3S = 40, RP_T16_IQ3XXS = 41,
    RP_T16_Q3K = 42, RP_T16_Q2K = 43, RP_T16_Q4K = 44, RP_T16_IQ4XS = 45,
    UNKNOWN = 255
};

inline bool nc_qtype_from_gguf(uint32_t qid, NcQuantType& out) noexcept {
    switch (qid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 2:  out = NcQuantType::Q4_0;      return true;
        case 3:  out = NcQuantType::Q4_1;      return true;
        case 6:  out = NcQuantType::Q5_0;      return true;
        case 7:  out = NcQuantType::Q5_1;      return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 10: out = NcQuantType::Q2_K;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 16: out = NcQuantType::IQ2_XXS;   return true;
        case 17: out = NcQuantType::IQ2_XS;    return true;
        case 18: out = NcQuantType::IQ3_XXS;   return true;
        case 19: out = NcQuantType::IQ1_S;     return true;
        case 20: out = NcQuantType::IQ4_NL;    return true;
        case 21: out = NcQuantType::IQ3_S;     return true;
        case 22: out = NcQuantType::IQ2_S;     return true;
        case 23: out = NcQuantType::IQ4_XS;    return true;
        case 29: out = NcQuantType::IQ1_M;     return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        case 40: out = NcQuantType::NVFP4;     return true;
        case 42: out = NcQuantType::Q2_0;      return true;
        case 50: out = NcQuantType::RP_Q2;         return true;
        case 51: out = NcQuantType::RP_Q3;         return true;
        case 52: out = NcQuantType::RP_Q4_IQ3S;    return true;
        case 53: out = NcQuantType::RP_Q4_IQ3XXS;  return true;
        case 54: out = NcQuantType::RP_T16_Q2;     return true;
        case 55: out = NcQuantType::RP_T16_Q3;     return true;
        case 56: out = NcQuantType::RP_T16_IQ3S;   return true;
        case 57: out = NcQuantType::RP_T16_IQ3XXS; return true;
        case 58: out = NcQuantType::RP_T16_Q3K;    return true;
        case 59: out = NcQuantType::RP_T16_Q2K;    return true;
        case 60: out = NcQuantType::RP_T16_Q4K;    return true;
        case 61: out = NcQuantType::RP_T16_IQ4XS;  return true;
        case 62: out = NcQuantType::RP_Q8_T16;     return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

__host__ __device__ inline size_t glimmer_qtype_row_bytes(int qtype, int K) noexcept {
    if (K <= 0) return 0;
    switch (qtype) {
        case 0:  return static_cast<size_t>(K) * 4u;
        case 1:  return static_cast<size_t>(K) * 2u;
        case 30: return static_cast<size_t>(K) * 2u;
        case 2:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;
        case 3:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 20u;
        case 6:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 22u;
        case 7:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 24u;
        case 8:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 34u;
        case 10: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 84u;
        case 11: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;
        case 12: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 144u;
        case 13: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 176u;
        case 14: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 210u;
        case 16: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 66u;
        case 17: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 74u;
        case 18: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 98u;
        case 19: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 50u;
        case 20: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;
        case 21: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;
        case 22: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 82u;
        case 23: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;
        case 29: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 56u;
        case 39: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 17u;
        case 40: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 36u;
        case 42: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 18u;
        case 50: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 80u;
        case 51: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 108u;
        case 52: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;
        case 53: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;
        case 54: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 78u;
        case 55: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 106u;
        case 56: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 134u;
        case 57: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 134u;
        case 58: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;
        case 59: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 84u;
        case 60: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 144u;
        case 61: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;
        case 62: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 34u;
        default: return 0u;
    }
}

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

namespace detail {

struct __align__(4) Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

// Cleanroom IEEE OCP FP8 E4M3FN saturation conversion (exact, zero CUDA headers).
__device__ __forceinline__ uint8_t hip_f32_to_fp8_e4m3fn(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t mag  = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    const int exp = static_cast<int>((mag >> 23) & 0xFFu) - 127;
    const uint32_t frac = mag & 0x7FFFFFu;
    if (exp < -9) return static_cast<uint8_t>(sign);
    if (exp < -6) {
        const uint32_t full = 0x800000u | frac;
        const int shift = -6 - exp + 20;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem  = full & ((1u << shift) - 1u);
        uint32_t q = full >> shift;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t e4 = static_cast<uint32_t>(exp + 7);
    const uint32_t half = 1u << 19;
    const uint32_t rem  = frac & 0xFFFFFu;
    uint32_t m3 = frac >> 20;
    if (rem > half || (rem == half && (m3 & 1u))) ++m3;
    uint32_t code = (e4 << 3) + m3;
    if (code >= 0x7Fu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | code);
}

namespace pdl = strata::glimmer::pdl;
namespace hip_dev = strata::glimmer::hip_dev;
__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float kq_bf16_u16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    return hip_dev::wsum32(v);
}

__device__ __forceinline__ int kq_warp_sum_i32(int v) {
    return hip_dev::wsum32_i32(v);
}

__device__ __forceinline__ float kq_warp_max(float v) {
    return hip_dev::wmax32(v);
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0, 18B Q2_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    return hip_dev::ld_u32_a2(p);
}

// Native 1-cycle AMDGCN v_cvt_f32_i32 (bit-exact with magic-float trick for all |v| < 2^22, zero literal constants).
__device__ __forceinline__ float q81_i32_to_f32(int v) {
    return static_cast<float>(v);
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    return hip_dev::sub32_bytes(x);
}

// Half the E8M0 scale of a GGUF MXFP4 block (2^(e-128)), for the doubled int8 code points.
__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    return e < 2 ? (e ? 0x1p-127f : 0.0f) : __uint_as_float((uint32_t)(e - 1) << 23);
}

// Exact UE4M3 FP8 scale * 0.5f for NVFP4 (paired with doubled E2M1 int8 codes).
__device__ __forceinline__ float nvfp4_ue4m3_half_dev(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

// Native AMD v_perm_b32 unpack helpers.
__device__ __forceinline__ uint32_t kq_unpack_q2_0_4(uint8_t b) {
    const uint32_t sel = (static_cast<uint32_t>(b) & 0x03u) |
                         ((static_cast<uint32_t>(b >> 2) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 0x03u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 0x03u) << 24);
    return __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel);
}

__device__ __forceinline__ uint32_t kq_unpack_e2m1x2_4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    return __builtin_amdgcn_perm(neg, pos, 0x03020100u | ((q & 0x08080808u) >> 1));
}

__device__ __forceinline__ uint32_t kq_unpack_iq4nl_4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi_v = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    return __builtin_amdgcn_perm(hi_v, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
}

__device__ __forceinline__ uint8_t kq_ksigns_iq2xs(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

__device__ __forceinline__ int iq_pack4_signed(uint32_t g, uint32_t signs4) {
    return hip_dev::iq_sign_negate(g, signs4);
}

// ============================================================================
// 1. Activation Quantizers (Legacy act_img + Direct Q8_1 Block)
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

__device__ __forceinline__ float q81_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float q81_div_full(float a, float b) {
    return a / b;
}

__device__ __forceinline__ void kq_q81_epilogue_warp(float xi, int lane, Q81Block* y_blk) {
    float amax = fabsf(xi);
    float sum = xi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(q81_div_full(amax, 127.0f));
        inv_d = (amax != 0.0f && d != 0.0f) ? q81_div_full(1.0f, d) : 0.0f;
    }
    inv_d = __shfl_sync(0xFFFFFFFFu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(xi * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    y_blk->qs[lane] = q;
    if (lane == 0) {
        y_blk->ds = __halves2half2(__float2half(d), __float2half(q81_finite_clamp(sum)));
    }
}

// Single-launch F32 -> Q8_1 (36 B/block: half2(d, sum) + int8[32]) quantizer for arbitrary T.
__global__ void __launch_bounds__(256, 4)
k_glimmer_quantize_q8_1(const float* x, Q81Block* y, int64_t n_total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if ((i & ~31LL) >= n_total) return;
    pdl::wait();
    pdl::trigger();
    const float xi = (i < n_total) ? pdl::ld_act(x + i) : 0.0f;
    kq_q81_epilogue_warp(xi, static_cast<int>(i & 31), y + (i >> 5));
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

template <bool Stream>
__device__ __forceinline__ uint4 kq_ld_w_u4(const uint4* src) {

    return __ldg(src);
}

// ============================================================================
// 2. Legacy act_img Warp Row-Dot Primitives (with Q2_0 & NVFP4 fixed/added!)
// ============================================================================

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qv[r] = kq_ld_w_u4<!Smem>(reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = GLIMMER_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = GLIMMER_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = GLIMMER_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g;
    const int hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qh[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 16 * hf));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 48 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), qa.x, 0);
                        i0 = GLIMMER_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), qa.y, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), qa.z, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), qa.w, i0);
                        int i1 = GLIMMER_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), qb.x, 0);
                        i1 = GLIMMER_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), qb.y, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), qb.z, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sc[r][k] = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 * k + sub);
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * q81_i32_to_f32(sc[r][0]) * da.x, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * q81_i32_to_f32(sc[r][1]) * da.y, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * q81_i32_to_f32(sc[r][2]) * da.z, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * q81_i32_to_f32(sc[r][3]) * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110 * sb;
                const uint32_t hmw = ld_u32_a2(p + 4 * up);
                const uint32_t qsw = ld_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                    const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(sc[r][0] * GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf(q81_i32_to_f32(sc[r][1] * GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf(q81_i32_to_f32(sc[r][2] * GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf(q81_i32_to_f32(sc[r][3] * GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hf = l >> 1;    // 0: elems 0..31, 1: elems 32..63
    const int sub = l & 1;    // 0: +0..15, 1: +16..31
    const int q_off = (hf << 5) + (sub << 4);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 6) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)(2 * b + hf) * 4u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dw[r] = ld_f16_f32(wr[r] + base);
            const uint32_t raw = ld_u32_a2(wr[r] + base + 2u + (size_t)(hf * 8 + sub * 4));
            w0[r] = kq_unpack_q2_0_4(static_cast<uint8_t>(raw & 0xFFu));
            w1[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 8) & 0xFFu));
            w2[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 16) & 0xFFu));
            w3[r] = kq_unpack_q2_0_4(static_cast<uint8_t>((raw >> 24) & 0xFFu));
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xj + a_off));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                    isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                    isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                    isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_nvfp4(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int s = lane & 3;   // 16-elem sub-block 0..3
    const int hf = s >> 1;    // 32-elem Q8_1 half 0..1
    const int q_off = s << 4;
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 36u;
        const size_t a_off = (size_t)(b << 6) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)(2 * b + hf) * 4u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dw[r] = nvfp4_ue4m3_half_dev(__ldg(wr[r] + base + s));
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(s * 8);
            const uint32_t q0 = ld_u32_a2(qp + 0);
            const uint32_t q1 = ld_u32_a2(qp + 4);
            w0[r] = kq_unpack_e2m1x2_4(q0, false);
            w1[r] = kq_unpack_e2m1x2_4(q1, false);
            w2[r] = kq_unpack_e2m1x2_4(q0, true);
            w3[r] = kq_unpack_e2m1x2_4(q1, true);
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xj + a_off));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A((int)w0[r], a4.x, 0);
                    isum = GLIMMER_DP4A((int)w1[r], a4.y, isum);
                    isum = GLIMMER_DP4A((int)w2[r], a4.z, isum);
                    isum = GLIMMER_DP4A((int)w3[r], a4.w, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 66u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t aux0 = ld_u32_a2(wr[r] + base + 2u + (size_t)ib32 * 8u);
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 6u + (size_t)ib32 * 8u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 74u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t q16 = ld_u16(wr[r] + base + 2u + (size_t)(ib32 * 4 + l) * 2u);
            const uint8_t scb = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
            db[r] = d * (0.5f + (float)sc4) * 0.25f;
            const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 98u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
            const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 66u + (size_t)ib32 * 4u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed(g0, signs & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n    = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf   = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 84u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R], sc4[R], m4[R];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]    = ld_f16_f32(wr[r] + base + 80u);
            dmin[r] = ld_f16_f32(wr[r] + base + 82u);
            const uint8_t scb = __ldg(wr[r] + base + (size_t)(2 * ib32 + hf));
            sc4[r] = (int)(scb & 0xFu);
            m4[r]  = (int)(scb >> 4);
            const uint8_t* qp = wr[r] + base + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
            const uint32_t ql = ld_u32_a2(qp + 0);
            const uint32_t qh = ld_u32_a2(qp + 4);
            w_lo[r] = static_cast<int>((ql >> shift) & 0x03030303u);
            w_hi[r] = static_cast<int>((qh >> shift) & 0x03030303u);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    const float term = d[r] * q81_i32_to_f32(sc4[r] * isum) - dmin[r] * q81_i32_to_f32(m4[r] * sa);
                    acc[r][j] = fmaf(da, term, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 82u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t q0 = __ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l));
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = iq::c_iq2s_grid[gidx];
            const uint8_t sbyte = __ldg(wr[r] + base + 34u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 74u + (size_t)ib32);
            db[r] = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            w_lo[r] = iq_pack4_signed((uint32_t)grid, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 110u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t i0 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
            const uint32_t i1 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = iq::c_iq3s_grid[i0];
            const uint32_t g1 = iq::c_iq3s_grid[i1];
            const uint8_t sbyte = __ldg(wr[r] + base + 74u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 106u + (size_t)(ib32 >> 1));
            const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
            db[r] = d * (1.0f + 2.0f * (float)sc4);
            w_lo[r] = iq_pack4_signed(g0, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = ((l >> 1) << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 0), hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 4), hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_mxfp4(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = ((l >> 1) << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 17u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = e8m0_half_dev(__ldg(wr[r] + base));
            const uint8_t* qp = wr[r] + base + 1u + (size_t)(sub8 * 8);
            const uint32_t r0 = (uint32_t)__ldg(qp + 0) | ((uint32_t)__ldg(qp + 1) << 8) |
                                ((uint32_t)__ldg(qp + 2) << 16) | ((uint32_t)__ldg(qp + 3) << 24);
            const uint32_t r1 = (uint32_t)__ldg(qp + 4) | ((uint32_t)__ldg(qp + 5) << 8) |
                                ((uint32_t)__ldg(qp + 6) << 16) | ((uint32_t)__ldg(qp + 7) << 24);
            w_lo[r] = static_cast<int>(kq_unpack_e2m1x2_4(r0, hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_e2m1x2_4(r1, hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + ((l >> 1) << 4) + (sub8 << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 136u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t sh = ld_u16(wr[r] + base + 2u);
            const uint8_t sl_b = __ldg(wr[r] + base + 4u + (size_t)(ib >> 1));
            const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            dl[r] = d * (float)(ls - 32);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(ib * 16 + sub8 * 8);
            w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 0), hi_nib));
            w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(ld_u32_a2(qp + 4), hi_nib));
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), dl[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 50u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t qhv = ld_u16(wr[r] + base + 34u + (size_t)(ib32 * 2));
            dl[r]    = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
            delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum) + delta[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 56u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t sc0 = ld_u16(wr[r] + base + 48u);
            const uint16_t sc1 = ld_u16(wr[r] + base + 50u);
            const uint16_t sc2 = ld_u16(wr[r] + base + 52u);
            const uint16_t sc3 = ld_u16(wr[r] + base + 54u);
            const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                  ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = __half2float(__ushort_as_half(scale_u16));
            const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
            const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
            dl[r] = d * (float)(2 * sc3b + 1);
            const uint8_t qhb = __ldg(wr[r] + base + 32u + (size_t)(2 * ib + hf));
            const uint8_t qsb = __ldg(wr[r] + base + (size_t)(4 * ib + l));
            const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
            delta[r] = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum) + delta[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            const uint32_t raw0 = ld_u32_a2(qp + 0);
            const uint32_t raw1 = ld_u32_a2(qp + 4);
            const uint32_t u0 = (hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu;
            const uint32_t u1 = (hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu;
            // Signed (u - 8) across 4 bytes: bit 3 == 0 -> sign extend 0xF0
            w_lo[r] = static_cast<int>((u0 & 0x07070707u) | (((~u0) & 0x08080808u) * 0x1Fu));
            w_hi[r] = static_cast<int>((u1 & 0x07070707u) | (((~u1) & 0x08080808u) * 0x1Fu));
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 20u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
            const uint32_t raw0 = ld_u32_a2(qp + 0);
            const uint32_t raw1 = ld_u32_a2(qp + 4);
            w_lo[r] = static_cast<int>((hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu);
            w_hi[r] = static_cast<int>((hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * q81_i32_to_f32(isum) + mn[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 22u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= ((q0 - 16) & 0xFF) << (8 * k);
                wh |= ((q1 - 16) & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    (void)dsz;
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 24u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 4u);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= q0 << (8 * k);
                wh |= q1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = GLIMMER_DP4A(0x01010101, a_lo, 0);
                sa = GLIMMER_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                    isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * q81_i32_to_f32(isum) + mn[r] * q81_i32_to_f32(sa), acc[r][j]);
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)           warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K)      warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K)      warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K)      warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_K)      warp_dot_q2k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XXS)   warp_dot_iq2xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XS)    warp_dot_iq2xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_S)     warp_dot_iq2s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_XXS)   warp_dot_iq3xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_S)     warp_dot_iq3s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_NL)    warp_dot_iq4nl<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::MXFP4_BLK) warp_dot_mxfp4<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_XS)    warp_dot_iq4xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_S)     warp_dot_iq1s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_M)     warp_dot_iq1m<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_0)      warp_dot_q4_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_1)      warp_dot_q4_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_0)      warp_dot_q5_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_1)      warp_dot_q5_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_0)      warp_dot_q2_0<NC, R, Smem>(wr, K >> 6, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::NVFP4)     warp_dot_nvfp4<NC, R, Smem>(wr, K >> 6, xb, cs, K, nc, lane, acc);
    else                                             warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)           return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K)      return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K)      return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K)      return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::Q2_K)      return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::IQ2_XXS)   return (size_t)(K >> 8) * 66u;
    else if constexpr (QT == NcQuantType::IQ2_XS)    return (size_t)(K >> 8) * 74u;
    else if constexpr (QT == NcQuantType::IQ2_S)     return (size_t)(K >> 8) * 82u;
    else if constexpr (QT == NcQuantType::IQ3_XXS)   return (size_t)(K >> 8) * 98u;
    else if constexpr (QT == NcQuantType::IQ3_S)     return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::IQ4_NL)    return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::MXFP4_BLK) return (size_t)(K >> 5) * 17u;
    else if constexpr (QT == NcQuantType::IQ4_XS)    return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::IQ1_S)     return (size_t)(K >> 8) * 50u;
    else if constexpr (QT == NcQuantType::IQ1_M)     return (size_t)(K >> 8) * 56u;
    else if constexpr (QT == NcQuantType::Q4_0)      return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::Q4_1)      return (size_t)(K >> 5) * 20u;
    else if constexpr (QT == NcQuantType::Q5_0)      return (size_t)(K >> 5) * 22u;
    else if constexpr (QT == NcQuantType::Q5_1)      return (size_t)(K >> 5) * 24u;
    else if constexpr (QT == NcQuantType::Q2_0)         return (size_t)(K >> 6) * 18u;
    else if constexpr (QT == NcQuantType::NVFP4)        return (size_t)(K >> 6) * 36u;
    else if constexpr (QT == NcQuantType::RP_Q2)         return (size_t)(K >> 8) * 80u;
    else if constexpr (QT == NcQuantType::RP_Q3)         return (size_t)(K >> 8) * 108u;
    else if constexpr (QT == NcQuantType::RP_Q4_IQ3S)    return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::RP_Q4_IQ3XXS)  return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::RP_T16_Q2)     return (size_t)(K >> 8) * 78u;
    else if constexpr (QT == NcQuantType::RP_T16_Q3)     return (size_t)(K >> 8) * 106u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ3S)   return (size_t)(K >> 8) * 134u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ3XXS) return (size_t)(K >> 8) * 134u;
    else if constexpr (QT == NcQuantType::RP_T16_Q3K)    return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::RP_T16_Q2K)    return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::RP_T16_Q4K)    return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ4XS)  return (size_t)(K >> 8) * 136u;
    else                                                 return (size_t)(K >> 5) * 34u;
}

template <NcQuantType QT>
__host__ __device__ constexpr bool is_rp_t16_ct() {
    return QT == NcQuantType::RP_T16_Q2 || QT == NcQuantType::RP_T16_Q3 ||
           QT == NcQuantType::RP_T16_IQ3S || QT == NcQuantType::RP_T16_IQ3XXS ||
           QT == NcQuantType::RP_T16_Q3K || QT == NcQuantType::RP_T16_Q2K ||
           QT == NcQuantType::RP_T16_Q4K || QT == NcQuantType::RP_T16_IQ4XS;
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t rp_t16_tile_bytes_ct() {
    if constexpr (QT == NcQuantType::RP_T16_Q2)          return 1248u;
    else if constexpr (QT == NcQuantType::RP_T16_Q3)     return 1696u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ3S)   return 2144u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ3XXS) return 2144u;
    else if constexpr (QT == NcQuantType::RP_T16_Q3K)    return 1760u;
    else if constexpr (QT == NcQuantType::RP_T16_Q2K)    return 1344u;
    else if constexpr (QT == NcQuantType::RP_T16_Q4K)    return 2304u;
    else if constexpr (QT == NcQuantType::RP_T16_IQ4XS)  return 2176u;
    else return 0u;
}

// ============================================================================
// 2B. Roofline Direct Q8_1 Warp Row-Dot Primitives (ALL 22 Quant Types!)
//     - Split 32-bit SMEM codebook staging for IQ1/IQ2/IQ3 (0 global LUT misses)
//     - 4-superblock/warp (sbl = lane >> 3, ib32 = lane & 7) zero-redundancy IQ & Q2_K/IQ4_XS
//     - 16-block/warp Q2_0 & Q8_0, aligned 32-bit ld.global.cs streaming weight loads
//     - Balanced K-split bijection (NW_K=8 for N<=512), WPB=8 for N>=8192
//     - Specialized per-QT mixed SwiGLU (zero megakernel!) + fused SwiGLU->Q8_1 epilogue
//     - Full Programmatic Dependent Launch (PDL, sm_90+) & 0 spills across sm_70..sm_121!
// ============================================================================

template <NcQuantType QT>
struct IqSmemLayout {
    uint32_t dummy[1];
};

// Only tiny (<= 2 KiB) IQ codebooks are SMEM-staged; larger codebooks (IQ1_M/IQ1_S 16 KiB,
// IQ2_S 8 KiB, IQ2_XS 4 KiB) use zero-SMEM L1/L2-cached __ldg for full-grid 6-8 CTAs/SM occupancy!
template <> struct IqSmemLayout<NcQuantType::IQ2_XXS> {
    alignas(16) uint32_t lo[256];
    alignas(16) uint32_t hi[256];
};
template <> struct IqSmemLayout<NcQuantType::IQ3_XXS> {
    alignas(16) uint32_t g[256];
};
template <> struct IqSmemLayout<NcQuantType::IQ3_S> {
    alignas(16) uint32_t g[512];
};

template <size_t N_U64>
__device__ __forceinline__ void iq_stage_u64_split(
    uint32_t (&lo)[N_U64], uint32_t (&hi)[N_U64],
    const uint64_t* src, int tid, int nthreads) {
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((N_U64 & 1u) == 0u)) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        constexpr int n4 = static_cast<int>(N_U64 >> 1);
        for (int i = tid; i < n4; i += nthreads) {
            const uint4 v = __ldg(src4 + i);
            const int j = i << 1;
            lo[j + 0] = v.x;
            hi[j + 0] = v.y;
            lo[j + 1] = v.z;
            hi[j + 1] = v.w;
        }
    } else {
        const uint2* src2 = reinterpret_cast<const uint2*>(src);
        for (int i = tid; i < static_cast<int>(N_U64); i += nthreads) {
            const uint2 v = __ldg(src2 + i);
            lo[i] = v.x;
            hi[i] = v.y;
        }
    }
}

template <NcQuantType QT>
__device__ __forceinline__ void iq_stage_smem(IqSmemLayout<QT>& sm, int tid, int nthreads) {
    if constexpr (QT == NcQuantType::IQ2_XXS) {
        iq_stage_u64_split<256>(sm.lo, sm.hi, iq::c_iq2xxs_grid, tid, nthreads);
        __syncthreads();
    } else if constexpr (QT == NcQuantType::IQ3_XXS) {
        for (int i = tid; i < 256; i += nthreads) {
            sm.g[i] = __ldg(&iq::c_iq3xxs_grid[i]);
        }
        __syncthreads();
    } else if constexpr (QT == NcQuantType::IQ3_S) {
        for (int i = tid; i < 512; i += nthreads) {
            sm.g[i] = __ldg(&iq::c_iq3s_grid[i]);
        }
        __syncthreads();
    } else {
        (void)sm; (void)tid; (void)nthreads;
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144u * sb;
                const uint4 hdr = pdl::ld_cs_u4(p);
                qv[r] = pdl::ld_cs_u4(p + 16 + 32 * g + 16 * hf);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const int blk = 8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb0 = xq + (size_t)j * nb32 + blk;
                    const Q81Block* xb1 = xb0 + 1;
                    const half2 ds0 = pdl::ld_act(&xb0->ds);
                    const half2 ds1 = pdl::ld_act(&xb1->ds);
                    const int* qa = reinterpret_cast<const int*>(xb0->qs) + 4 * hf;
                    const int* qb = reinterpret_cast<const int*>(xb1->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int b0 = pdl::ld_act(qb + 0), b1 = pdl::ld_act(qb + 1), b2 = pdl::ld_act(qb + 2), b3 = pdl::ld_act(qb + 3);
                    const float d0 = __low2float(ds0), s0 = __high2float(ds0);
                    const float d1 = __low2float(ds1), s1 = __high2float(ds1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), a0, 0);
                        i0 = GLIMMER_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), a1, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), a2, i0);
                        i0 = GLIMMER_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), a3, i0);
                        int i1 = GLIMMER_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), b0, 0);
                        i1 = GLIMMER_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), b1, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), b2, i1);
                        i1 = GLIMMER_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), b3, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * d0, a);
                        a = fmaf(-mm0[r], s0, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * d1, a);
                        a = fmaf(-mm1[r], s1, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g, hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176u * sb;
                const uint4 hdr = pdl::ld_cs_u4(p);
                qh[r] = pdl::ld_cs_u4(p + 16 + 16 * hf);
                qv[r] = pdl::ld_cs_u4(p + 48 + 32 * g + 16 * hf);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const int blk = 8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb0 = xq + (size_t)j * nb32 + blk;
                    const Q81Block* xb1 = xb0 + 1;
                    const half2 ds0 = pdl::ld_act(&xb0->ds);
                    const half2 ds1 = pdl::ld_act(&xb1->ds);
                    const int* qa = reinterpret_cast<const int*>(xb0->qs) + 4 * hf;
                    const int* qb = reinterpret_cast<const int*>(xb1->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int b0 = pdl::ld_act(qb + 0), b1 = pdl::ld_act(qb + 1), b2 = pdl::ld_act(qb + 2), b3 = pdl::ld_act(qb + 3);
                    const float d0 = __low2float(ds0), s0 = __high2float(ds0);
                    const float d1 = __low2float(ds1), s1 = __high2float(ds1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = GLIMMER_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), a0, 0);
                        i0 = GLIMMER_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), a1, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), a2, i0);
                        i0 = GLIMMER_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), a3, i0);
                        int i1 = GLIMMER_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), b0, 0);
                        i1 = GLIMMER_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), b1, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), b2, i1);
                        i1 = GLIMMER_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), b3, i1);
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(i0), dsc0[r] * d0, a);
                        a = fmaf(-mm0[r], s0, a);
                        a = fmaf(q81_i32_to_f32(i1), dsc1[r] * d1, a);
                        a = fmaf(-mm1[r], s1, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int h = lane >> 4, u = lane & 15, n = u >> 3, up = u & 7, sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 2) {
        const int sb = sb0 + k_start * 2 + h;
        if (sb < nsb) {
            int qv[R][4];
            float ds[R][4];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210u * sb;
                const uint32_t qla = pdl::ld_cs_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = pdl::ld_cs_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = pdl::ld_cs_u32_a2(p + 128 + 32 * n + 4 * up);
                const float d = pdl::ld_cs_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ds[r][k] = d * static_cast<float>(static_cast<int8_t>(pdl::ld_cs_u8(p + 192 + 8 * n + 2 * k + sub)));
                }
            }
            const int blk = 8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float d0 = __low2float(pdl::ld_act(&xb[0].ds));
                    const float d1 = __low2float(pdl::ld_act(&xb[1].ds));
                    const float d2 = __low2float(pdl::ld_act(&xb[2].ds));
                    const float d3 = __low2float(pdl::ld_act(&xb[3].ds));
                    const int aq0 = pdl::ld_act(reinterpret_cast<const int*>(xb[0].qs) + up);
                    const int aq1 = pdl::ld_act(reinterpret_cast<const int*>(xb[1].qs) + up);
                    const int aq2 = pdl::ld_act(reinterpret_cast<const int*>(xb[2].qs) + up);
                    const int aq3 = pdl::ld_act(reinterpret_cast<const int*>(xb[3].qs) + up);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][0], aq0, 0)), ds[r][0] * d0, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][1], aq1, 0)), ds[r][1] * d1, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][2], aq2, 0)), ds[r][2] * d2, a);
                        a = fmaf(q81_i32_to_f32(GLIMMER_DP4A(qv[r][3], aq3, 0)), ds[r][3] * d3, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int h = lane >> 4, u = lane & 15, n = u >> 3, up = u & 7, sub = up >> 2;
    const uint32_t n_sh = static_cast<uint32_t>(n) << 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 2) {
        const int sb = sb0 + k_start * 2 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110u * sb;
                const uint32_t hmw = pdl::ld_cs_u32_a2(p + 4 * up);
                const uint32_t qsw = pdl::ld_cs_u32_a2(p + 32 + 32 * n + 4 * up);
                const uint32_t scw0 = pdl::ld_cs_u32_a2(p + 96);
                const uint32_t scw1 = pdl::ld_cs_u32_a2(p + 100);
                const uint32_t scwh = pdl::ld_cs_u32_a2(p + 104);
                const uint32_t sw_a = ((scw0 >> n_sh) & 0x0F0F0F0Fu) | (((scwh >> n_sh) & 0x03030303u) << 4);
                const uint32_t sw_b = ((scw1 >> n_sh) & 0x0F0F0F0Fu) | (((scwh >> (n_sh + 2u)) & 0x03030303u) << 4);
                d[r] = pdl::ld_cs_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const uint32_t sw = (k < 2) ? sw_a : sw_b;
                    const int bi = ((k & 1) << 1) + sub;
                    sc[r][k] = static_cast<int>((sw >> (8 * bi)) & 0xFFu) - 32;
                }
            }
            const int blk = 8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float d0 = __low2float(pdl::ld_act(&xb[0].ds));
                    const float d1 = __low2float(pdl::ld_act(&xb[1].ds));
                    const float d2 = __low2float(pdl::ld_act(&xb[2].ds));
                    const float d3 = __low2float(pdl::ld_act(&xb[3].ds));
                    const int aq0 = pdl::ld_act(reinterpret_cast<const int*>(xb[0].qs) + up);
                    const int aq1 = pdl::ld_act(reinterpret_cast<const int*>(xb[1].qs) + up);
                    const int aq2 = pdl::ld_act(reinterpret_cast<const int*>(xb[2].qs) + up);
                    const int aq3 = pdl::ld_act(reinterpret_cast<const int*>(xb[3].qs) + up);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf(q81_i32_to_f32(sc[r][0] * GLIMMER_DP4A(qv[r][0], aq0, 0)), d[r] * d0, a);
                        a = fmaf(q81_i32_to_f32(sc[r][1] * GLIMMER_DP4A(qv[r][1], aq1, 0)), d[r] * d1, a);
                        a = fmaf(q81_i32_to_f32(sc[r][2] * GLIMMER_DP4A(qv[r][2], aq2, 0)), d[r] * d2, a);
                        a = fmaf(q81_i32_to_f32(sc[r][3] * GLIMMER_DP4A(qv[r][3], aq3, 0)), d[r] * d3, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// 4-superblock/warp Q2_K (84B, 4B-aligned): reads every byte of scales & qs ONCE with zero redundancy!
template <int NC, int R>
__device__ __forceinline__ void q81_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                            const Q81Block* xq, int nb32, int nc, int lane,
                                            int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int n = (lane >> 2) & 1;
    const int q4 = lane & 3;
    const int grp0 = sbl << 3;
    const int ngrp = grp0 + (n << 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t qs_lo[R], qs_hi[R], sc_s[R][4];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)84u * (ok ? sb : 0);
            const uint32_t dm_src = (ok && ib32 == 0) ? pdl::ld_cs_u32(p + 80u) : 0u;
            const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, dm_src, grp0);
            d[r]    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
            dmin[r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
            const uint32_t sc_pair = ok ? static_cast<uint32_t>(pdl::ld_cs_u16(p + (size_t)ib32 * 2u)) : 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                sc_s[r][s] = __shfl_sync(0xFFFFFFFFu, sc_pair, ngrp + s);
            }
            qs_lo[r] = ok ? pdl::ld_cs_u32(p + 16u + (size_t)(32 * n + 4 * q4)) : 0u;
            qs_hi[r] = ok ? pdl::ld_cs_u32(p + 32u + (size_t)(32 * n + 4 * q4)) : 0u;
        }
        if (ok) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int blk = (sb << 3) + 4 * n + s;
                const uint32_t sh = static_cast<uint32_t>(2 * s);
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) {
                        const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                        const float da = __low2float(pdl::ld_act(&xb->ds));
                        const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                        const int a_lo = pdl::ld_act(xq32 + q4);
                        const int a_hi = pdl::ld_act(xq32 + 4 + q4);
                        const int sa_lo = GLIMMER_DP4A(0x01010101, a_lo, 0);
                        const int sa_hi = GLIMMER_DP4A(0x01010101, a_hi, 0);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int i_lo = GLIMMER_DP4A(static_cast<int>((qs_lo[r] >> sh) & 0x03030303u), a_lo, 0);
                            const int i_hi = GLIMMER_DP4A(static_cast<int>((qs_hi[r] >> sh) & 0x03030303u), a_hi, 0);
                            const uint32_t scp = sc_s[r][s];
                            const int sc0 = static_cast<int>(scp & 0xFu);
                            const int m0  = static_cast<int>((scp >> 4) & 0xFu);
                            const int sc1 = static_cast<int>((scp >> 8) & 0xFu);
                            const int m1  = static_cast<int>((scp >> 12) & 0xFu);
                            const float term = d[r] * q81_i32_to_f32(sc0 * i_lo + sc1 * i_hi) -
                                               dmin[r] * q81_i32_to_f32(m0 * sa_lo + m1 * sa_hi);
                            acc[r][j] = fmaf(da, term, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    const int src_lane = bl << 1;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 16) {
        const int b = b0 + k_start * 16 + bl;
        const bool ok = (b < nb);
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)34u * (ok ? b : 0);
            float d_src = 0.0f;
            if (ok) {
                const uint8_t* q = p + 2 + 16 * hf;
                const uintptr_t mis = reinterpret_cast<uintptr_t>(q) & 2u;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(q - mis);
                const uint32_t u0 = pdl::ld_cs_u32(qp + 0);
                const uint32_t u1 = pdl::ld_cs_u32(qp + 1);
                const uint32_t u2 = pdl::ld_cs_u32(qp + 2);
                const uint32_t u3 = pdl::ld_cs_u32(qp + 3);
                const uint32_t u4 = mis ? ((hf == 0) ? pdl::ld_cs_u32(qp + 4)
                                                     : static_cast<uint32_t>(pdl::ld_cs_u16(q + 14)))
                                        : 0u;
                w0[r] = mis ? ((u0 >> 16) | (u1 << 16)) : u0;
                w1[r] = mis ? ((u1 >> 16) | (u2 << 16)) : u1;
                w2[r] = mis ? ((u2 >> 16) | (u3 << 16)) : u2;
                w3[r] = mis ? ((u3 >> 16) | (u4 << 16)) : u3;
                if (hf == 0) {
                    const uint16_t dh = mis ? static_cast<uint16_t>(u0) : pdl::ld_cs_u16(p);
                    d_src = __half2float(__ushort_as_half(dh));
                }
            }
            dw[r] = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
        }
        if (ok) {
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * hf;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a0, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a1, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a2, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a3, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 16-block/warp Q2_0 (18B/64w): 2 lanes per block, zero redundant d loads, 1 fmaf/32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_q2_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    const int src_lane = bl << 1;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 16) {
        const int b = b0 + k_start * 16 + bl;
        const bool ok = (b < nb);
        uint32_t raw0[R], raw1[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)18u * (ok ? b : 0);
            const float d_src = (ok && hf == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            dw[r] = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
            if (ok) {
                raw0[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)hf * 8u);
                raw1[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)hf * 8u);
            }
        }
        if (ok) {
            const int blk = 2 * b + hf;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs);
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    const int a4 = pdl::ld_act(qa + 4), a5 = pdl::ld_act(qa + 5), a6 = pdl::ld_act(qa + 6), a7 = pdl::ld_act(qa + 7);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t r0 = raw0[r], r1 = raw1[r];
                        int isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r0 & 0xFFu)), a0, 0);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r0 >> 8) & 0xFFu)), a1, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r0 >> 16) & 0xFFu)), a2, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r0 >> 24)), a3, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r1 & 0xFFu)), a4, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r1 >> 8) & 0xFFu)), a5, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)((r1 >> 16) & 0xFFu)), a6, isum);
                        isum = GLIMMER_DP4A((int)kq_unpack_q2_0_4((uint8_t)(r1 >> 24)), a7, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// Aligned 32-bit ld.global.cs NVFP4 (36B/64w, 4B-aligned) with register-only branchless PRMT E2M1 unpack.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_nvfp4(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int s = lane & 3;
    const int hf = s >> 1;
    const int sub = s & 1;
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 36u;
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                dw[r] = nvfp4_ue4m3_half_dev(pdl::ld_cs_u8(wr[r] + base + s));
                const uint8_t* qp = wr[r] + base + 4u + (size_t)(s * 8);
                const uint32_t q0 = pdl::ld_cs_u32(qp + 0);
                const uint32_t q1 = pdl::ld_cs_u32(qp + 4);
                w0[r] = kq_unpack_e2m1x2_4(q0, false);
                w1[r] = kq_unpack_e2m1x2_4(q1, false);
                w2[r] = kq_unpack_e2m1x2_4(q0, true);
                w3[r] = kq_unpack_e2m1x2_4(q1, true);
            }
            const int blk = 2 * b + hf;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * sub;
                    const int a0 = pdl::ld_act(qa + 0), a1 = pdl::ld_act(qa + 1), a2 = pdl::ld_act(qa + 2), a3 = pdl::ld_act(qa + 3);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A((int)w0[r], a0, 0);
                        isum = GLIMMER_DP4A((int)w1[r], a1, isum);
                        isum = GLIMMER_DP4A((int)w2[r], a2, isum);
                        isum = GLIMMER_DP4A((int)w3[r], a3, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ2_XXS (66B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                               const Q81Block* xq, int nb32, int nc, int lane,
                                               int k_start, int k_step,
                                               const IqSmemLayout<NcQuantType::IQ2_XXS>& sm,
                                               float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t aux0[R], aux1[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)66u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                aux0[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                aux1[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a0 = aux0[r], a1 = aux1[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = (a0 >> (8 * l)) & 0xFFu;
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.lo[idx], sg & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.hi[idx], sg >> 4), a[2 * l + 1], isum);
                    }
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a0 = aux0[r], a1 = aux1[r];
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = (a0 >> (8 * l)) & 0xFFu;
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        const int w_lo = iq_pack4_signed(sm.lo[idx], sg & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.hi[idx], sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ2_XS (74B/256w): 1 lane = 32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step,
                                              const IqSmemLayout<NcQuantType::IQ2_XS>* sm,
                                              float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q01[R], q23[R];
        uint8_t scb[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)74u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q01[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q23[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                scb[r] = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum0 = 0, isum1 = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t q16 = ((l < 2) ? (q01[r] >> (16 * l)) : (q23[r] >> (16 * (l - 2)))) & 0xFFFFu;
                        const uint32_t idx = q16 & 511u;
                        const uint32_t sg = kq_ksigns_iq2xs(q16 >> 9);
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2xs_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sg & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sg >> 4);
                        if (l < 2) {
                            isum0 = GLIMMER_DP4A(w_lo, a[2 * l], isum0);
                            isum0 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum0);
                        } else {
                            isum1 = GLIMMER_DP4A(w_lo, a[2 * l], isum1);
                            isum1 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum1);
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    acc[r][0] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0), sc0, q81_i32_to_f32(isum1) * sc1), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum0[NC] = {}, isum1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t q16 = ((l < 2) ? (q01[r] >> (16 * l)) : (q23[r] >> (16 * (l - 2)))) & 0xFFFFu;
                        const uint32_t idx = q16 & 511u;
                        const uint32_t sg = kq_ksigns_iq2xs(q16 >> 9);
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2xs_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sg & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int a0 = pdl::ld_act(xq32 + 0);
                                const int a1 = pdl::ld_act(xq32 + 1);
                                if (l < 2) {
                                    isum0[j] = GLIMMER_DP4A(w_lo, a0, isum0[j]);
                                    isum0[j] = GLIMMER_DP4A(w_hi, a1, isum0[j]);
                                } else {
                                    isum1[j] = GLIMMER_DP4A(w_lo, a0, isum1[j]);
                                    isum1[j] = GLIMMER_DP4A(w_hi, a1, isum1[j]);
                                }
                            }
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0[j]), sc0, q81_i32_to_f32(isum1[j]) * sc1), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ2_S (82B/256w): every weight byte read ONCE.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ2_S>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R], s4[R];
        uint8_t qh[R], scb[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)82u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q4[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 4u);
                s4[r]  = pdl::ld_cs_u32_a2(p + 34u + (size_t)ib32 * 4u);
                qh[r]  = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
                scb[r] = pdl::ld_cs_u8(p + 74u + (size_t)ib32);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], sr = s4[r], qhr = qh[r];
                    int isum0 = 0, isum1 = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2s_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sb8 >> 4);
                        if (l < 2) {
                            isum0 = GLIMMER_DP4A(w_lo, a[2 * l], isum0);
                            isum0 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum0);
                        } else {
                            isum1 = GLIMMER_DP4A(w_lo, a[2 * l], isum1);
                            isum1 = GLIMMER_DP4A(w_hi, a[2 * l + 1], isum1);
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    acc[r][0] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0), sc0, q81_i32_to_f32(isum1) * sc1), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], sr = s4[r], qhr = qh[r];
                    int isum0[NC] = {}, isum1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qr >> (8 * l)) & 0xFFu) | (((qhr >> (2 * l)) & 3u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(&iq::c_iq2s_grid[idx]));
                        const int w_lo = iq_pack4_signed(gv.x, sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(gv.y, sb8 >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int a0 = pdl::ld_act(xq32 + 0);
                                const int a1 = pdl::ld_act(xq32 + 1);
                                if (l < 2) {
                                    isum0[j] = GLIMMER_DP4A(w_lo, a0, isum0[j]);
                                    isum0[j] = GLIMMER_DP4A(w_hi, a1, isum0[j]);
                                } else {
                                    isum1[j] = GLIMMER_DP4A(w_lo, a0, isum1[j]);
                                    isum1[j] = GLIMMER_DP4A(w_hi, a1, isum1[j]);
                                }
                            }
                        }
                    }
                    const float sc0 = 0.5f + static_cast<float>(scb[r] & 0xFu);
                    const float sc1 = 0.5f + static_cast<float>(scb[r] >> 4);
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(d[r] * 0.25f * da, fmaf(q81_i32_to_f32(isum0[j]), sc0, q81_i32_to_f32(isum1[j]) * sc1), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ3_XXS (98B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                               const Q81Block* xq, int nb32, int nc, int lane,
                                               int k_start, int k_step,
                                               const IqSmemLayout<NcQuantType::IQ3_XXS>& sm,
                                               float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q03[R], q47[R], aux1[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)98u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q03[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q47[r]  = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                aux1[r] = pdl::ld_cs_u32_a2(p + 66u + (size_t)ib32 * 4u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a1 = aux1[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[qp & 0xFFu], sg & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[(qp >> 8) & 0xFFu], sg >> 4), a[2 * l + 1], isum);
                    }
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.5f;
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a1 = aux1[r];
                    const float db = d[r] * (0.5f + static_cast<float>(a1 >> 28)) * 0.5f;
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t sg = kq_ksigns_iq2xs((a1 >> (7 * l)) & 127u);
                        const int w_lo = iq_pack4_signed(sm.g[qp & 0xFFu], sg & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.g[(qp >> 8) & 0xFFu], sg >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp SMEM-staged IQ3_S (110B/256w): zero global LUT reads, 1 lane = 32 elems.
template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ3_S>& sm,
                                             float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q03[R], q47[R], s4[R];
        uint8_t qh[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)110u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            const float dr = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q03[r] = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 8u);
                q47[r] = pdl::ld_cs_u32_a2(p + 6u + (size_t)ib32 * 8u);
                qh[r]  = pdl::ld_cs_u8(p + 66u + (size_t)ib32);
                s4[r]  = pdl::ld_cs_u32_a2(p + 74u + (size_t)ib32 * 4u);
                const uint8_t scb = pdl::ld_cs_u8(p + 106u + (size_t)(ib32 >> 1));
                const uint32_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
                db[r] = dr * static_cast<float>(1u + 2u * sc4);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t sr = s4[r], qhr = qh[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t i0 = (qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8);
                        const uint32_t i1 = ((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[i0], sb8 & 0xFu), a[2 * l], isum);
                        isum = GLIMMER_DP4A(iq_pack4_signed(sm.g[i1], sb8 >> 4), a[2 * l + 1], isum);
                    }
                    acc[r][0] = fmaf(q81_i32_to_f32(isum), db[r] * da, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t sr = s4[r], qhr = qh[r];
                    int isum[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qp = (l < 2) ? (q03[r] >> (16 * l)) : (q47[r] >> (16 * (l - 2)));
                        const uint32_t i0 = (qp & 0xFFu) | (((qhr >> (2 * l)) & 1u) << 8);
                        const uint32_t i1 = ((qp >> 8) & 0xFFu) | (((qhr >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t sb8 = (sr >> (8 * l)) & 0xFFu;
                        const int w_lo = iq_pack4_signed(sm.g[i0], sb8 & 0xFu);
                        const int w_hi = iq_pack4_signed(sm.g[i1], sb8 >> 4);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                isum[j] = GLIMMER_DP4A(w_lo, pdl::ld_act(xq32 + 0), isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, pdl::ld_act(xq32 + 1), isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(q81_i32_to_f32(isum[j]), db[r] * da, acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp streaming ld_cs_u32 x4 IQ4_XS / RP_Q4_IQ3S / RP_Q4_IQ3XXS (zero L1/L2 weight pollution!).
__device__ __forceinline__ uint4 ld_cs_u128_a8(const void* p) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return make_uint4(pdl::ld_cs_u32(b + 0u), pdl::ld_cs_u32(b + 4u),
                      pdl::ld_cs_u32(b + 8u), pdl::ld_cs_u32(b + 12u));
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint4 qv[R];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)136u * (ok ? sb : 0);
            const uint32_t h0_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 0u) : 0u;
            const uint32_t sl_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 4u) : 0u;
            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, h0_src, grp0);
            const uint32_t sl = __shfl_sync(0xFFFFFFFFu, sl_src, grp0);
            if (ok) {
                const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
                const uint32_t sh = h0 >> 16;
                const int ls = static_cast<int>(((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
                dl[r] = d * static_cast<float>(ls - 32);
                qv[r] = ld_cs_u128_a8(p + 8u + (size_t)ib * 16u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    const int a0 = pdl::ld_act(xq32 + 0), a1 = pdl::ld_act(xq32 + 1), a2 = pdl::ld_act(xq32 + 2), a3 = pdl::ld_act(xq32 + 3);
                    const int a4 = pdl::ld_act(xq32 + 4), a5 = pdl::ld_act(xq32 + 5), a6 = pdl::ld_act(xq32 + 6), a7 = pdl::ld_act(xq32 + 7);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int2 v0 = hip_dev::iq4_lut16(qv[r].x);
                        const int2 v1 = hip_dev::iq4_lut16(qv[r].y);
                        const int2 v2 = hip_dev::iq4_lut16(qv[r].z);
                        const int2 v3 = hip_dev::iq4_lut16(qv[r].w);
                        int isum = GLIMMER_DP4A(v0.x, a0, 0);
                        isum = GLIMMER_DP4A(v1.x, a1, isum);
                        isum = GLIMMER_DP4A(v2.x, a2, isum);
                        isum = GLIMMER_DP4A(v3.x, a3, isum);
                        isum = GLIMMER_DP4A(v0.y, a4, isum);
                        isum = GLIMMER_DP4A(v1.y, a5, isum);
                        isum = GLIMMER_DP4A(v2.y, a6, isum);
                        isum = GLIMMER_DP4A(v3.y, a7, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), dl[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ1_S (50B/256w): only 2 weight loads/lane, 1 fmaf/32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ1_S>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib32 = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R];
        uint16_t qhv[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)50u * (ok ? sb : 0);
            const float d_src = (ok && ib32 == 0) ? pdl::ld_cs_f16_f32(p) : 0.0f;
            d[r] = __shfl_sync(0xFFFFFFFFu, d_src, grp0);
            if (ok) {
                q4[r]  = pdl::ld_cs_u32_a2(p + 2u + (size_t)ib32 * 4u);
                qhv[r] = pdl::ld_cs_u16(p + 34u + (size_t)ib32 * 2u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib32;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                int sa = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    a[k] = pdl::ld_act(xq32 + k);
                    sa = GLIMMER_DP4A(0x01010101, a[k], sa);
                }
                const float sa_f = q81_i32_to_f32(sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], qh = qhv[r];
                    int isum = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
                        const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                        isum = GLIMMER_DP4A(static_cast<int>(gv.x), a[2 * l], isum);
                        isum = GLIMMER_DP4A(static_cast<int>(gv.y), a[2 * l + 1], isum);
                    }
                    const float dl = d[r] * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                    acc[r][0] = fmaf(dl * da, fmaf(delta, sa_f, q81_i32_to_f32(isum)), acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r], qh = qhv[r];
                    const float dl = d[r] * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
                    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                    int isum[NC] = {}, sa[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = ((qr >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
                        const uint2 gv = iq::c_iq1s_grid.load_u2(gidx);
                        const int w_lo = static_cast<int>(gv.x);
                        const int w_hi = static_cast<int>(gv.y);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int alo = pdl::ld_act(xq32 + 0);
                                const int ahi = pdl::ld_act(xq32 + 1);
                                sa[j] = GLIMMER_DP4A(0x01010101, alo, sa[j]);
                                sa[j] = GLIMMER_DP4A(0x01010101, ahi, sa[j]);
                                isum[j] = GLIMMER_DP4A(w_lo, alo, isum[j]);
                                isum[j] = GLIMMER_DP4A(w_hi, ahi, isum[j]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(dl * da, fmaf(delta, q81_i32_to_f32(sa[j]), q81_i32_to_f32(isum[j])), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// 4-superblock/warp zero-SMEM L1-cached IQ1_M (56B/256w, 4B-aligned): 2 aligned u32 scale loads/sb, 1 lane = 32 elems.
template <int NC, int R, bool USE_SMEM = false>
__device__ __forceinline__ void q81_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step,
                                             const IqSmemLayout<NcQuantType::IQ1_M>* sm,
                                             float (&acc)[R][NC]) {
    (void)sm;
    const int sbl = lane >> 3;
    const int ib = lane & 7;
    const int grp0 = sbl << 3;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        const bool ok = (sb < nsb);
        uint32_t q4[R];
        uint16_t qh2[R];
        float dl0[R], dl1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)56u * (ok ? sb : 0);
            const uint32_t s01_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 48u) : 0u;
            const uint32_t s23_src = (ok && ib == 0) ? pdl::ld_cs_u32(p + 52u) : 0u;
            const uint32_t s01 = __shfl_sync(0xFFFFFFFFu, s01_src, grp0);
            const uint32_t s23 = __shfl_sync(0xFFFFFFFFu, s23_src, grp0);
            if (ok) {
                const uint32_t sc0 = s01 & 0xFFFFu, sc1 = s01 >> 16;
                const uint32_t sc2 = s23 & 0xFFFFu, sc3 = s23 >> 16;
                const uint16_t scale_u16 = static_cast<uint16_t>(
                    (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
                const float d = __half2float(__ushort_as_half(scale_u16));
                const uint32_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
                const uint32_t sc_ib = sc_pair >> (6 * (ib & 1));
                dl0[r] = d * static_cast<float>(2u * (sc_ib & 7u) + 1u);
                dl1[r] = d * static_cast<float>(2u * ((sc_ib >> 3) & 7u) + 1u);
                q4[r]  = pdl::ld_cs_u32(p + (size_t)ib * 4u);
                qh2[r] = pdl::ld_cs_u16(p + 32u + (size_t)ib * 2u);
            }
        }
        if (ok) {
            const int blk = (sb << 3) + ib;
            if constexpr (NC == 1) {
                const Q81Block* xb = xq + blk;
                const float da = __low2float(pdl::ld_act(&xb->ds));
                const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                int a[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                const float sa0 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[1], GLIMMER_DP4A(0x01010101, a[0], 0)));
                const float sa1 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[3], GLIMMER_DP4A(0x01010101, a[2], 0)));
                const float sa2 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[5], GLIMMER_DP4A(0x01010101, a[4], 0)));
                const float sa3 = q81_i32_to_f32(GLIMMER_DP4A(0x01010101, a[7], GLIMMER_DP4A(0x01010101, a[6], 0)));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r];
                    const uint32_t qhb0 = qh2[r] & 0xFFu;
                    const uint32_t qhb1 = qh2[r] >> 8;
                    const uint32_t i0 = (qr & 0xFFu) | ((qhb0 << 8) & 0x700u);
                    const uint32_t i1 = ((qr >> 8) & 0xFFu) | ((qhb0 << 4) & 0x700u);
                    const uint32_t i2 = ((qr >> 16) & 0xFFu) | ((qhb1 << 8) & 0x700u);
                    const uint32_t i3 = (qr >> 24) | ((qhb1 << 4) & 0x700u);
                    const uint2 g0 = iq::c_iq1s_grid.load_u2(i0);
                    const uint2 g1 = iq::c_iq1s_grid.load_u2(i1);
                    const uint2 g2 = iq::c_iq1s_grid.load_u2(i2);
                    const uint2 g3 = iq::c_iq1s_grid.load_u2(i3);
                    int isum0 = GLIMMER_DP4A(static_cast<int>(g0.x), a[0], 0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g0.y), a[1], isum0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g1.x), a[2], isum0);
                    isum0 = GLIMMER_DP4A(static_cast<int>(g1.y), a[3], isum0);
                    int isum1 = GLIMMER_DP4A(static_cast<int>(g2.x), a[4], 0);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g2.y), a[5], isum1);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g3.x), a[6], isum1);
                    isum1 = GLIMMER_DP4A(static_cast<int>(g3.y), a[7], isum1);
                    const float d0a = (qhb0 & 0x08u) ? -0.125f : 0.125f;
                    const float d0b = (qhb0 & 0x80u) ? -0.125f : 0.125f;
                    const float d1a = (qhb1 & 0x08u) ? -0.125f : 0.125f;
                    const float d1b = (qhb1 & 0x80u) ? -0.125f : 0.125f;
                    const float t0 = dl0[r] * (q81_i32_to_f32(isum0) + d0a * sa0 + d0b * sa1);
                    const float t1 = dl1[r] * (q81_i32_to_f32(isum1) + d1a * sa2 + d1b * sa3);
                    acc[r][0] = fmaf(da, t0 + t1, acc[r][0]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qr = q4[r];
                    const uint32_t qhb0 = qh2[r] & 0xFFu;
                    const uint32_t qhb1 = qh2[r] >> 8;
                    const float d0a = (qhb0 & 0x08u) ? -0.125f : 0.125f;
                    const float d0b = (qhb0 & 0x80u) ? -0.125f : 0.125f;
                    const float d1a = (qhb1 & 0x08u) ? -0.125f : 0.125f;
                    const float d1b = (qhb1 & 0x80u) ? -0.125f : 0.125f;
                    const uint32_t idx4[4] = {
                        (qr & 0xFFu) | ((qhb0 << 8) & 0x700u),
                        ((qr >> 8) & 0xFFu) | ((qhb0 << 4) & 0x700u),
                        ((qr >> 16) & 0xFFu) | ((qhb1 << 8) & 0x700u),
                        (qr >> 24) | ((qhb1 << 4) & 0x700u)
                    };
                    const float del4[4] = { d0a, d0b, d1a, d1b };
                    float acc_t0[NC] = {}, acc_t1[NC] = {};
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint2 gv = iq::c_iq1s_grid.load_u2(idx4[l]);
                        const int w_lo = static_cast<int>(gv.x);
                        const int w_hi = static_cast<int>(gv.y);
                        #pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            if (j < nc) {
                                const int* xq32 = reinterpret_cast<const int*>(xq[(size_t)j * nb32 + blk].qs) + 2 * l;
                                const int alo = pdl::ld_act(xq32 + 0);
                                const int ahi = pdl::ld_act(xq32 + 1);
                                const int sa = GLIMMER_DP4A(0x01010101, ahi, GLIMMER_DP4A(0x01010101, alo, 0));
                                const int isum = GLIMMER_DP4A(w_hi, ahi, GLIMMER_DP4A(w_lo, alo, 0));
                                const float v = fmaf(del4[l], q81_i32_to_f32(sa), q81_i32_to_f32(isum));
                                if (l < 2) acc_t0[j] += v;
                                else       acc_t1[j] += v;
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) {
                            const float da = __low2float(pdl::ld_act(&xq[(size_t)j * nb32 + blk].ds));
                            acc[r][j] = fmaf(da, fmaf(dl0[r], acc_t0[j], dl1[r] * acc_t1[j]), acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off_u32 = ((l >> 1) << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 18u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
                w_lo[r] = static_cast<int>(kq_unpack_iq4nl_4(pdl::ld_cs_u32_a2(qp + 0), hi_nib));
                w_hi[r] = static_cast<int>(kq_unpack_iq4nl_4(pdl::ld_cs_u32_a2(qp + 4), hi_nib));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_mxfp4(const uint8_t* const (&wr)[R], int nb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const bool hi_nib = (l >= 2);
    const int sub8 = l & 1;
    const int q_off_u32 = ((l >> 1) << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 17u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = e8m0_half_dev(pdl::ld_cs_u8(wr[r] + base));
                const uint8_t* qp = wr[r] + base + 1u + (size_t)(sub8 * 8);
                const uint32_t r0 = (uint32_t)pdl::ld_cs_u8(qp + 0) | ((uint32_t)pdl::ld_cs_u8(qp + 1) << 8) |
                                    ((uint32_t)pdl::ld_cs_u8(qp + 2) << 16) | ((uint32_t)pdl::ld_cs_u8(qp + 3) << 24);
                const uint32_t r1 = (uint32_t)pdl::ld_cs_u8(qp + 4) | ((uint32_t)pdl::ld_cs_u8(qp + 5) << 8) |
                                    ((uint32_t)pdl::ld_cs_u8(qp + 6) << 16) | ((uint32_t)pdl::ld_cs_u8(qp + 7) << 24);
                w_lo[r] = static_cast<int>(kq_unpack_e2m1x2_4(r0, hi_nib));
                w_hi[r] = static_cast<int>(kq_unpack_e2m1x2_4(r1, hi_nib));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 18u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
                const uint32_t raw0 = pdl::ld_cs_u32_a2(qp + 0), raw1 = pdl::ld_cs_u32_a2(qp + 4);
                const uint32_t u0 = (hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu;
                const uint32_t u1 = (hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu;
                w_lo[r] = static_cast<int>((u0 & 0x07070707u) | (((~u0) & 0x08080808u) * 0x1Fu));
                w_hi[r] = static_cast<int>((u1 & 0x07070707u) | (((~u1) & 0x08080808u) * 0x1Fu));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 20u;
            int w_lo[R], w_hi[R];
            float d[R], mn[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t dm = pdl::ld_cs_u32(wr[r] + base);
                d[r]  = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
                mn[r] = (l == 0) ? __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16))) : 0.0f;
                const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
                const uint32_t raw0 = pdl::ld_cs_u32(qp + 0), raw1 = pdl::ld_cs_u32(qp + 4);
                w_lo[r] = static_cast<int>((hi_nib ? (raw0 >> 4) : raw0) & 0x0F0F0F0Fu);
                w_hi[r] = static_cast<int>((hi_nib ? (raw1 >> 4) : raw1) & 0x0F0F0F0Fu);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const half2 dsh = pdl::ld_act(&xb->ds);
                    const float da = __low2float(dsh), sa = __high2float(dsh);
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, fmaf(mn[r], sa, acc[r][j]));
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 22u;
            int w_lo[R], w_hi[R];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = pdl::ld_cs_f16_f32(wr[r] + base);
                const uint32_t qh = pdl::ld_cs_u32_a2(wr[r] + base + 2u);
                const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
                int wl = 0, wh = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                    const uint8_t b0v = pdl::ld_cs_u8(qp + k), b1v = pdl::ld_cs_u8(qp + 4 + k);
                    const int q0 = hi_nib ? ((b0v >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0v & 15u) | (((qh >> j0) << 4) & 0x10u));
                    const int q1 = hi_nib ? ((b1v >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1v & 15u) | (((qh >> j1) << 4) & 0x10u));
                    wl |= ((q0 - 16) & 0xFF) << (8 * k);
                    wh |= ((q1 - 16) & 0xFF) << (8 * k);
                }
                w_lo[r] = wl; w_hi[r] = wh;
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                             const Q81Block* xq, int nb32, int nc, int lane,
                                             int k_start, int k_step, float (&acc)[R][NC]) {
    const int l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
    const int q_off_u32 = (hi_nib << 2) + (sub8 << 1);
    const int bl = lane >> 2;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += k_step * 8) {
        const int b = b0 + k_start * 8 + bl;
        if (b < nb) {
            const size_t base = (size_t)b * 24u;
            int w_lo[R], w_hi[R];
            float d[R], mn[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t dm = pdl::ld_cs_u32(wr[r] + base);
                d[r]  = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
                mn[r] = (l == 0) ? __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16))) : 0.0f;
                const uint32_t qh = pdl::ld_cs_u32(wr[r] + base + 4u);
                const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
                int wl = 0, wh = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                    const uint8_t b0v = pdl::ld_cs_u8(qp + k), b1v = pdl::ld_cs_u8(qp + 4 + k);
                    const int q0 = hi_nib ? ((b0v >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0v & 15u) | (((qh >> j0) << 4) & 0x10u));
                    const int q1 = hi_nib ? ((b1v >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1v & 15u) | (((qh >> j1) << 4) & 0x10u));
                    wl |= q0 << (8 * k);
                    wh |= q1 << (8 * k);
                }
                w_lo[r] = wl; w_hi[r] = wh;
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + b;
                    const half2 dsh = pdl::ld_act(&xb->ds);
                    const float da = __low2float(dsh), sa = __high2float(dsh);
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs) + q_off_u32;
                    const int a_lo = pdl::ld_act(xq32 + 0), a_hi = pdl::ld_act(xq32 + 1);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(w_lo[r], a_lo, 0);
                        isum = GLIMMER_DP4A(w_hi[r], a_hi, isum);
                        acc[r][j] = fmaf(q81_i32_to_f32(isum), d[r] * da, fmaf(mn[r], sa, acc[r][j]));
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_rp_q2(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib  = lane & 7;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            const int blk = (sb << 3) + ib;
            uint32_t qw0[R], qw1[R], dm[R];
            float dl0[R], dl1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)80u * sb;
                const float d = pdl::ld_cs_f16_f32(p + 76u) * 0.125f;
                const uint8_t scb = pdl::ld_cs_u8(p + 68u + ib);
                dl0[r] = d * static_cast<float>(2 * static_cast<int>(scb & 0x0Fu) + 1);
                dl1[r] = d * static_cast<float>(2 * static_cast<int>(scb >> 4) + 1);
                dm[r]  = pdl::ld_cs_u32(p + 64u) >> (ib * 4);
                qw0[r] = pdl::ld_cs_u32(p + (size_t)(ib * 8));
                qw1[r] = pdl::ld_cs_u32(p + (size_t)(ib * 8 + 4));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    int a[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t d4 = dm[r];
                        const bool n0 = (d4 & 1u) != 0u, n1 = (d4 & 2u) != 0u;
                        const bool n2 = (d4 & 4u) != 0u, n3 = (d4 & 8u) != 0u;
                        const uint32_t q0 = qw0[r], q1 = qw1[r];
                        int isum0 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(q0 & 0xFFu), n0), a[0], 0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((q0 >> 8) & 0xFFu), n0), a[1], isum0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((q0 >> 16) & 0xFFu), n1), a[2], isum0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(q0 >> 24), n1), a[3], isum0);
                        int isum1 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(q1 & 0xFFu), n2), a[4], 0);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((q1 >> 8) & 0xFFu), n2), a[5], isum1);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((q1 >> 16) & 0xFFu), n3), a[6], isum1);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(q1 >> 24), n3), a[7], isum1);
                        acc[r][j] = fmaf(da, fmaf(dl0[r], q81_i32_to_f32(isum0), dl1[r] * q81_i32_to_f32(isum1)), acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_rp_q3(const uint8_t* const (&wr)[R], int nsb,
                                              const Q81Block* xq, int nb32, int nc, int lane,
                                              int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib  = lane & 7;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            const int blk = (sb << 3) + ib;
            uint32_t u0[R], u1[R], u2[R];
            float dl0[R], dl1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)108u * sb;
                const float d = pdl::ld_cs_f16_f32(p + 104u);
                const uint8_t scb = pdl::ld_cs_u8(p + 96u + ib);
                dl0[r] = d * (0.125f + 0.25f * static_cast<float>(scb & 0x0Fu));
                dl1[r] = d * (0.125f + 0.25f * static_cast<float>(scb >> 4));
                u0[r] = pdl::ld_cs_u32(p + (size_t)(ib * 12 + 0));
                u1[r] = pdl::ld_cs_u32(p + (size_t)(ib * 12 + 4));
                u2[r] = pdl::ld_cs_u32(p + (size_t)(ib * 12 + 8));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    int a[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t v0 = u0[r], v1 = u1[r], v2 = u2[r];
                        int isum0 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4(v0 & 0x07070707u), a[0], 0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4((v0 >> 3) & 0x07070707u), a[1], isum0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4(v1 & 0x07070707u), a[2], isum0);
                        isum0 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4((v1 >> 3) & 0x07070707u), a[3], isum0);
                        int isum1 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4(v2 & 0x07070707u), a[4], 0);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4((v2 >> 3) & 0x07070707u), a[5], isum1);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4(((v0 >> 6) & 0x03030303u) | ((v1 >> 4) & 0x04040404u)), a[6], isum1);
                        isum1 = GLIMMER_DP4A(hip_dev::rp_q3_unpack4(((v2 >> 6) & 0x03030303u) | ((v1 >> 5) & 0x04040404u)), a[7], isum1);
                        acc[r][j] = fmaf(da, fmaf(dl0[r], q81_i32_to_f32(isum0), dl1[r] * q81_i32_to_f32(isum1)), acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_rp_q4_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                                   const Q81Block* xq, int nb32, int nc, int lane,
                                                   int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib  = lane & 7;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            const int blk = (sb << 3) + ib;
            uint4 qv[R];
            float dl[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)136u * sb;
                const float d = pdl::ld_cs_f16_f32(p + 132u);
                const uint32_t sc8 = pdl::ld_cs_u32(p + 128u);
                dl[r] = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
                qv[r] = ld_cs_u128_a8(p + (size_t)(ib * 16));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    int a[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                    auto q4_lo_s8 = [](uint32_t u) -> int {
                        return static_cast<int>((((u << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                    };
                    auto q4_hi_s8 = [](uint32_t u) -> int {
                        return static_cast<int>((((u >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                    };
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = GLIMMER_DP4A(q4_lo_s8(qv[r].x), a[0], 0);
                        isum = GLIMMER_DP4A(q4_lo_s8(qv[r].y), a[1], isum);
                        isum = GLIMMER_DP4A(q4_lo_s8(qv[r].z), a[2], isum);
                        isum = GLIMMER_DP4A(q4_lo_s8(qv[r].w), a[3], isum);
                        isum = GLIMMER_DP4A(q4_hi_s8(qv[r].x), a[4], isum);
                        isum = GLIMMER_DP4A(q4_hi_s8(qv[r].y), a[5], isum);
                        isum = GLIMMER_DP4A(q4_hi_s8(qv[r].z), a[6], isum);
                        isum = GLIMMER_DP4A(q4_hi_s8(qv[r].w), a[7], isum);
                        acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum), acc[r][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int R>
__device__ __forceinline__ void q81_dot_rp_q4_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                                     const Q81Block* xq, int nb32, int nc, int lane,
                                                     int k_start, int k_step, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int ib  = lane & 7;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            const int blk = (sb << 3) + ib;
            uint4 qv[R];
            float dl[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)136u * sb;
                const float d = pdl::ld_cs_f16_f32(p + 132u);
                const uint32_t sc8 = pdl::ld_cs_u32(p + 128u);
                dl[r] = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
                qv[r] = ld_cs_u128_a8(p + (size_t)(ib * 16));
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const Q81Block* xb = xq + (size_t)j * nb32 + blk;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* xq32 = reinterpret_cast<const int*>(xb->qs);
                    int a[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = pdl::ld_act(xq32 + k);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int2 v0 = hip_dev::iq3xxs_lut16(qv[r].x);
                        const int2 v1 = hip_dev::iq3xxs_lut16(qv[r].y);
                        const int2 v2 = hip_dev::iq3xxs_lut16(qv[r].z);
                        const int2 v3 = hip_dev::iq3xxs_lut16(qv[r].w);
                        int isum = GLIMMER_DP4A(v0.x, a[0], 0);
                        isum = GLIMMER_DP4A(v1.x, a[1], isum);
                        isum = GLIMMER_DP4A(v2.x, a[2], isum);
                        isum = GLIMMER_DP4A(v3.x, a[3], isum);
                        isum = GLIMMER_DP4A(v0.y, a[4], isum);
                        isum = GLIMMER_DP4A(v1.y, a[5], isum);
                        isum = GLIMMER_DP4A(v2.y, a[6], isum);
                        isum = GLIMMER_DP4A(v3.y, a[7], isum);
                        acc[r][j] = fmaf(dl[r] * da, q81_i32_to_f32(isum), acc[r][j]);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT>
__host__ __device__ constexpr bool iq_has_large_smem_ct() {
    return (QT == NcQuantType::IQ1_M || QT == NcQuantType::IQ1_S ||
            QT == NcQuantType::IQ2_S || QT == NcQuantType::IQ2_XS);
}

template <NcQuantType QT, int NC, int R, bool USE_SMEM = !iq_has_large_smem_ct<QT>()>
__device__ __forceinline__ void q81_dot_dispatch(const uint8_t* const (&wb)[R], const int (&wrow)[R], int K,
                                                 const Q81Block* xq, int nc, int lane,
                                                 int k_start, int k_step,
                                                 const IqSmemLayout<QT>& s_iq,
                                                 float (&acc)[R][NC]) {
    const int nb32 = K >> 5;
    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = wb[r] + static_cast<size_t>(wrow[r]) * rb;
    if constexpr (QT == NcQuantType::Q4_K)           { (void)s_iq; q81_dot_q4k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q6_K)      { (void)s_iq; q81_dot_q6k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_K)      { (void)s_iq; q81_dot_q5k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q3_K)      { (void)s_iq; q81_dot_q3k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q2_K)      { (void)s_iq; q81_dot_q2k<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ2_XXS)   { q81_dot_iq2xxs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ2_XS)    { q81_dot_iq2xs<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ2_S)     { q81_dot_iq2s<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ3_XXS)   { q81_dot_iq3xxs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ3_S)     { q81_dot_iq3s<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ4_NL)    { (void)s_iq; q81_dot_iq4nl<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::MXFP4_BLK) { (void)s_iq; q81_dot_mxfp4<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ4_XS)    { (void)s_iq; q81_dot_iq4xs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::IQ1_S)     { q81_dot_iq1s<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::IQ1_M)     { q81_dot_iq1m<NC, R, false>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, &s_iq, acc); }
    else if constexpr (QT == NcQuantType::Q4_0)      { (void)s_iq; q81_dot_q4_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q4_1)      { (void)s_iq; q81_dot_q4_1<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_0)      { (void)s_iq; q81_dot_q5_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q5_1)      { (void)s_iq; q81_dot_q5_1<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::Q2_0)         { (void)s_iq; q81_dot_q2_0<NC, R>(wr, K >> 6, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::NVFP4)        { (void)s_iq; q81_dot_nvfp4<NC, R>(wr, K >> 6, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::RP_Q2)        { (void)s_iq; q81_dot_rp_q2<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::RP_Q3)        { (void)s_iq; q81_dot_rp_q3<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::RP_Q4_IQ3S)   { (void)s_iq; q81_dot_rp_q4_iq3s<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else if constexpr (QT == NcQuantType::RP_Q4_IQ3XXS) { (void)s_iq; q81_dot_rp_q4_iq3xxs<NC, R>(wr, K >> 8, xq, nb32, nc, lane, k_start, k_step, acc); }
    else                                                { (void)s_iq; q81_dot_q8_0<NC, R>(wr, K >> 5, xq, nb32, nc, lane, k_start, k_step, acc); }
}

// Zero-SMEM L1-cached K-split GEMV for small-N (N<=1024) large-codebook IQ types (IQ1_M/IQ1_S/IQ2_S/IQ2_XS):
// eliminates redundant codebook staging on wkv (N=512, 0.74 MB weights!) and enables maximum occupancy.
template <NcQuantType QT, int NC, int NW_K = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_glimmer_gemv_q8_1_ksplit_ldg(const uint8_t* __restrict__ W,
                               const Q81Block* X,
                               float* Y,
                               int T, int N, int K) {
    pdl::wait();
    pdl::trigger();

    const int row     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    if (row >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[1] = { W + (size_t)row * rb };

    float acc[1][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;

    const int nb32 = K >> 5;
    if constexpr (QT == NcQuantType::IQ2_XS)      { q81_dot_iq2xs<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ2_S)  { q81_dot_iq2s<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ1_S)  { q81_dot_iq1s<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }
    else if constexpr (QT == NcQuantType::IQ1_M)  { q81_dot_iq1m<NC, 1, false>(wr, K >> 8, X, nb32, T, lane, warp_id, NW_K, nullptr, acc); }

    __shared__ float s_part[NW_K][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[0][j]);
            if (lane == 0) s_part[warp_id][j] = s;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW_K; ++w) tot += s_part[w][lane];
        const int64_t idx = (int64_t)lane * N + row;
        if constexpr (SWIGLU_UP) {
            const float g = pdl::ld_act(Y + idx);
            Y[idx] = (g / (1.0f + expf(-g))) * tot;
        } else {
            Y[idx] = tot;
        }
    }
}

// Fused same-qtype, same-N dual-output GEMV (e.g. attn_q + attn_gate):
// reads X_q8_1 ONCE and dots W0[row] & W1[row] together (R=2 dual-row MLP) in 1 full-grid launch!
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_pair_homo_q8_1(const uint8_t* __restrict__ W0,
                              const uint8_t* __restrict__ W1,
                              const Q81Block* X,
                              float* Y0, float* Y1,
                              int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= N) return;

    const uint8_t* wb[2] = { W0, W1 };
    const int wrow[2] = { row, row };
    float acc[2][NC];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 2>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float v0 = kq_warp_sum(acc[0][j]);
            const float v1 = kq_warp_sum(acc[1][j]);
            if (lane == 0) {
                const int64_t idx = (int64_t)j * N + row;
                Y0[idx] = v0;
                Y1[idx] = v1;
            }
        }
    }
}

// Fused same-qtype, different-N dual-output GEMV via blockIdx.x partitioning.
template <NcQuantType QT, int NC, int R, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_pair_split_q8_1(const uint8_t* __restrict__ W0,
                               const uint8_t* __restrict__ W1,
                               const Q81Block* X,
                               float* Y0, float* Y1,
                               int T, int N0, int N1, int g0, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int bid = static_cast<int>(blockIdx.x);
    const bool is_second = (bid >= g0);
    const int local_bid = is_second ? (bid - g0) : bid;
    const uint8_t* W = is_second ? W1 : W0;
    float* Y = is_second ? Y1 : Y0;
    const int N = is_second ? N1 : N0;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row0    = (local_bid * WPB + warp_id) * R;
    if (row0 >= N) return;

    const uint8_t* wb[R];
    int wrow[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        wb[r] = W;
        wrow[r] = (row0 + r < N) ? (row0 + r) : (N - 1);
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, R>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) Y[(int64_t)j * N + row] = acc[r][j];
                }
            }
        }
    }
}

// Fused single-launch full-grid Q + KV + Gate GEMV when all 3 share the same qtype (N_q == N_g, N_kv <= 1024):
//   - tiles [0 .. gQG)        : dual-row (W_q[row], W_g[row]) sharing X_q8_1 once
//   - tiles [gQG .. gQG+N_kv) : W_kv[row] using contiguous WPB-warp K-split!
// Cuts 104 kernel launches/token across 52 layers (156 -> 52)!
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_triple_homo_q8_1(const uint8_t* __restrict__ W_q,
                                const uint8_t* __restrict__ W_kv,
                                const uint8_t* __restrict__ W_g,
                                const Q81Block* X,
                                float* Y_q, float* Y_kv, float* Y_g,
                                int T, int N_qg, int N_kv, int g_qg, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_part[WPB][NC];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int tile    = static_cast<int>(blockIdx.x);

    if (tile < g_qg) {
        const int row = tile * WPB + warp_id;
        if (row >= N_qg) return;
        const uint8_t* wb[2] = { W_q, W_g };
        const int wrow[2] = { row, row };
        float acc[2][NC];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 2>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float vq = kq_warp_sum(acc[0][j]);
                const float vg = kq_warp_sum(acc[1][j]);
                if (lane == 0) {
                    const int64_t idx = (int64_t)j * N_qg + row;
                    Y_q[idx] = vq;
                    Y_g[idx] = vg;
                }
            }
        }
    } else {
        const int row = tile - g_qg;
        if (row >= N_kv) return;
        const uint8_t* wb[1] = { W_kv };
        const int wrow[1] = { row };
        float acc[1][NC];
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 1>(wb, wrow, K, X, T, lane, warp_id, WPB, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float s = kq_warp_sum(acc[0][j]);
                if (lane == 0) s_part[warp_id][j] = s;
            }
        }
        __syncthreads();
        if (warp_id == 0 && lane < T) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_part[w][lane];
            Y_kv[(int64_t)lane * N_kv + row] = tot;
        }
    }
}

// Standard large/medium-N direct Q8_1 GEMV (SWIGLU_UP=false) and specialized mixed-QT SwiGLU up pass
// (SWIGLU_UP=true: reads gate g from Y, writes SiLU(g) * up back to Y). Zero megakernel, 0 spills!
template <NcQuantType QT, int NC, int R, int WPB = 4, bool SWIGLU_UP = false, bool FullTile = false>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_gemv_q8_1(const uint8_t* __restrict__ W,
                    const Q81Block* X,
                    float* Y,
                    int tokens, int N, int K) {
    const int T = FullTile ? NC : tokens;
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= N) return;

    const uint8_t* wb[R];
    int wrow[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        wb[r] = W;
        wrow[r] = (row0 + r < N) ? (row0 + r) : (N - 1);
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, R>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < T) {
                        const int64_t idx = (int64_t)j * N + row;
                        if constexpr (SWIGLU_UP) {
                            const float g = pdl::ld_act(Y + idx);
                            Y[idx] = (g / (1.0f + expf(-g))) * acc[r][j];
                        } else {
                            Y[idx] = acc[r][j];
                        }
                    }
                }
            }
        }
    }
}

// Small-N multi-warp K-split direct Q8_1 GEMV: NW_K warps per CTA cooperate on 1 output row!
// NW_K=8 for N<=512 (4096 warps on N=512 wkv -> 100% RTX 5090 170-SM saturation!), NW_K=4 for N<=1024.
template <NcQuantType QT, int NC, int NW_K = 4, bool SWIGLU_UP = false>
__global__ void __launch_bounds__(NW_K * 32, 2)
k_glimmer_gemv_q8_1_ksplit(const uint8_t* __restrict__ W,
                           const Q81Block* X,
                           float* Y,
                           int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), NW_K * 32);
    pdl::wait();
    pdl::trigger();

    const int row     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    if (row >= N) return;

    const uint8_t* wb[1] = { W };
    const int wrow[1] = { row };

    float acc[1][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 1>(wb, wrow, K, X, T, lane, warp_id, NW_K, s_iq, acc);

    __shared__ float s_part[NW_K][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[0][j]);
            if (lane == 0) s_part[warp_id][j] = s;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW_K; ++w) tot += s_part[w][lane];
        const int64_t idx = (int64_t)lane * N + row;
        if constexpr (SWIGLU_UP) {
            const float g = pdl::ld_act(Y + idx);
            Y[idx] = (g / (1.0f + expf(-g))) * tot;
        } else {
            Y[idx] = tot;
        }
    }
}

// Fused homogeneous FFN SwiGLU (qtype_gate == qtype_up): 1 warp reads X_q8_1 ONCE and dots
// both W_gate[row] and W_up[row] in parallel (R=2), then writes SiLU(g) * u directly to Y_act.
template <NcQuantType QT, int NC, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 2)
k_glimmer_ffn_swiglu_homo(const uint8_t* __restrict__ W_gate,
                          const uint8_t* __restrict__ W_up,
                          const Q81Block* X,
                          float* Y_act,
                          int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), WPB * 32);
    pdl::wait();
    pdl::trigger();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= N) return;

    const uint8_t* wb[2] = { W_gate, W_up };
    const int wrow[2] = { row, row };

    float acc[2][NC];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    q81_dot_dispatch<QT, NC, 2>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);

    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float g = kq_warp_sum(acc[0][j]);
            const float u = kq_warp_sum(acc[1][j]);
            if (lane == 0) {
                Y_act[(int64_t)j * N + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

// Fused homogeneous FFN SwiGLU -> direct Q8_1 epilogue quantization (0 DRAM roundtrip of ffn_act!).
// 1 CTA (8 warps = 256 threads) owns 32 contiguous rows (= 1 Q81Block per token).
template <NcQuantType QT, int NC>
__global__ void __launch_bounds__(256, 2)
k_glimmer_ffn_swiglu_homo_q81(const uint8_t* __restrict__ W_gate,
                              const uint8_t* __restrict__ W_up,
                              const Q81Block* X,
                              Q81Block* Y_q8_1,
                              int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_act[NC][32];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), 256);
    pdl::wait();
    pdl::trigger();

    const int warp_id  = static_cast<int>(threadIdx.x >> 5);
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int cta_row0 = static_cast<int>(blockIdx.x) * 32;

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int local_r = warp_id * 4 + sub;
        const int row = cta_row0 + local_r;
        const uint8_t* wb[2] = { W_gate, W_up };
        const int wrow[2] = { row, row };
        float acc[2][NC];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        q81_dot_dispatch<QT, NC, 2>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < T) {
                const float g = kq_warp_sum(acc[0][j]);
                const float u = kq_warp_sum(acc[1][j]);
                if (lane == 0) {
                    s_act[j][local_r] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        Q81Block* y_blk = Y_q8_1 + static_cast<int64_t>(warp_id) * (N >> 5) + static_cast<int64_t>(blockIdx.x);
        kq_q81_epilogue_warp(s_act[warp_id][lane], lane, y_blk);
    }
}

// Specialized mixed-QT SwiGLU up pass -> direct Q8_1 epilogue quantization (0 DRAM roundtrip of ffn_act!).
// Reads gate output from Y_gate_f32 (L2 resident), dots W_up, applies SiLU(g)*u, quantizes 32 rows -> 1 Q81Block.
template <NcQuantType QT, int NC>
__global__ void __launch_bounds__(256, 2)
k_glimmer_ffn_swiglu_up_q81(const uint8_t* __restrict__ W_up,
                            const Q81Block* X,
                            const float* Y_gate_f32,
                            Q81Block* Y_q8_1,
                            int T, int N, int K) {
    __shared__ IqSmemLayout<QT> s_iq;
    __shared__ float s_act[NC][32];
    iq_stage_smem<QT>(s_iq, static_cast<int>(threadIdx.x), 256);
    pdl::wait();
    pdl::trigger();

    const int warp_id  = static_cast<int>(threadIdx.x >> 5);
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int cta_row0 = static_cast<int>(blockIdx.x) * 32;

    if constexpr (NC == 1) {
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int lr0 = warp_id * 4 + sub * 2;
            const int row0 = cta_row0 + lr0;
            const uint8_t* wb[2] = { W_up, W_up };
            const int wrow[2] = { row0, row0 + 1 };
            float acc[2][1];
            acc[0][0] = 0.0f;
            acc[1][0] = 0.0f;
            q81_dot_dispatch<QT, 1, 2>(wb, wrow, K, X, 1, lane, 0, 1, s_iq, acc);
            const float u0 = kq_warp_sum(acc[0][0]);
            const float u1 = kq_warp_sum(acc[1][0]);
            if (lane == 0) {
                const float g0 = pdl::ld_act(Y_gate_f32 + row0);
                const float g1 = pdl::ld_act(Y_gate_f32 + row0 + 1);
                s_act[0][lr0]     = (g0 / (1.0f + expf(-g0))) * u0;
                s_act[0][lr0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
            }
        }
    } else {
        #pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int lr0 = warp_id * 4 + sub;
            const int row = cta_row0 + lr0;
            const uint8_t* wb[1] = { W_up };
            const int wrow[1] = { row };
            float acc[1][NC];
            #pragma unroll
            for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;
            q81_dot_dispatch<QT, NC, 1>(wb, wrow, K, X, T, lane, 0, 1, s_iq, acc);
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const float u = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const float g = pdl::ld_act(Y_gate_f32 + (int64_t)j * N + row);
                        s_act[j][lr0] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (warp_id < T) {
        Q81Block* y_blk = Y_q8_1 + static_cast<int64_t>(warp_id) * (N >> 5) + static_cast<int64_t>(blockIdx.x);
        kq_q81_epilogue_warp(s_act[warp_id][lane], lane, y_blk);
    }
}

// One weight read serves a complete verification block. Narrow projections
// use the same split-K policy as the single-token kernels.
template <NcQuantType QT, int WIDTH, int WARPS>
void launch_wide_split(const uint8_t* w, const Q81Block* x, float* y,
                       int t, int n, int k, cudaStream_t stream) {
    if constexpr (iq_has_large_smem_ct<QT>()) {
        pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, WIDTH, WARPS, false>,
                    dim3(n), dim3(32 * WARPS), 0, stream, w, x, y, t, n, k);
    } else {
        pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, WIDTH, WARPS, false>,
                    dim3(n), dim3(32 * WARPS), 0, stream, w, x, y, t, n, k);
    }
}

template <NcQuantType QT, int WIDTH>
void launch_wide_dp4a(const uint8_t* w, const Q81Block* x, float* y,
                      int t, int n, int k, cudaStream_t stream) {
    if (n <= 512 && k >= 1024) {
        launch_wide_split<QT, WIDTH, 8>(w, x, y, t, n, k, stream);
    } else if (n <= 1024 && k >= 1024) {
        launch_wide_split<QT, WIDTH, 4>(w, x, y, t, n, k, stream);
    } else {
        // A complete 16-token DFlash block can share Q8 activations
        // across two Q4_K rows and fold the token bounds at compile time.
        if constexpr (WIDTH == 16 && QT == NcQuantType::Q4_K) {
            if (t == 16) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 16, 2, 4, false, true>,
                            dim3((n + 7) / 8), dim3(128), 0, stream, w, x, y, 16, n, k);
                return;
            }
        }
        // Tune activation reuse for each weight decoder's register cost.
        constexpr int rows = WIDTH != 5 ? 1 :
            (QT == NcQuantType::RP_Q3 || QT == NcQuantType::IQ3_XXS) ? 4 :
            (QT == NcQuantType::RP_Q4_IQ3S || QT == NcQuantType::IQ3_S) ? 3 : 2;
        constexpr int block_rows = 4 * rows;
        // The five-column bucket covers exactly four or five tokens. Make
        // the live count constant inside the dot loop, including a tail
        // after a 16-token tile. Never read a fifth activation for T=4.
        if constexpr (WIDTH == 5) {
            const dim3 grid((n + block_rows - 1) / block_rows);
            if (t == 4)
                pdl::launch(k_glimmer_gemv_q8_1<QT, 4, rows, 4, false, true>,
                            grid, dim3(128), 0, stream, w, x, y, 4, n, k);
            else
                pdl::launch(k_glimmer_gemv_q8_1<QT, 5, rows, 4, false, true>,
                            grid, dim3(128), 0, stream, w, x, y, 5, n, k);
            return;
        }
        pdl::launch(k_glimmer_gemv_q8_1<QT, WIDTH, rows, 4, false>,
                    dim3((n + block_rows - 1) / block_rows), dim3(128), 0, stream, w, x, y, t, n, k);
    }
}

template <NcQuantType QT, bool SWIGLU_UP = false>
void launch_glimmer_gemv_q8_1_t(const uint8_t* W, const Q81Block* X, float* Y,
                                int T, int N, int K, cudaStream_t stream, bool wide = false) {
    const int nb32 = K >> 5;
    if constexpr (!SWIGLU_UP) {
        while (wide && T >= 4) {
            const int tc = T < 16 ? T : 16;
            if (tc <= 5)      launch_wide_dp4a<QT, 5>(W, X, Y, tc, N, K, stream);
            else if (tc <= 9) launch_wide_dp4a<QT, 9>(W, X, Y, tc, N, K, stream);
            else              launch_wide_dp4a<QT, 16>(W, X, Y, tc, N, K, stream);
            X += static_cast<size_t>(tc) * nb32;
            Y += static_cast<size_t>(tc) * N;
            T -= tc;
        }
    }
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        if (N <= 512 && K >= 1024) {
            if constexpr (iq_has_large_smem_ct<QT>()) {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 3, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
                }
            } else {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 3, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
                }
            }
        } else if (N <= 1024 && K >= 1024) {
            if constexpr (iq_has_large_smem_ct<QT>()) {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit_ldg<QT, 3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
                }
            } else {
                if (tc == 1) {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
                } else {
                    pdl::launch(k_glimmer_gemv_q8_1_ksplit<QT, 3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
                }
            }
        } else if (tc == 1) {
            constexpr bool kA1bEligible =
                (QT == NcQuantType::RP_Q4_IQ3S || QT == NcQuantType::RP_Q4_IQ3XXS ||
                 QT == NcQuantType::IQ4_XS || QT == NcQuantType::RP_Q3 ||
                 QT == NcQuantType::Q3_K || QT == NcQuantType::Q4_K);
            static const bool use_a1b_t1 = []() {
                const char* e = std::getenv("GLIMMER_GEMV_A1B");
                return e && std::atoi(e) != 0;
            }();
            if constexpr (kA1bEligible) {
                if (use_a1b_t1 && N >= 4096) {
                    pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 4, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 15) / 16)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
                    continue;
                }
            }
            if (N >= 8192) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 2, 8, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 15) / 16)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
            } else if (N > 1024) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 2, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 1, 1, 2, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 1) / 2)), dim3(64), 0, stream, W, xt, yt, 1, N, K);
            }
        } else {
            if (N >= 8192) {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 3, 1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_q8_1<QT, 3, 1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
            }
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_homo_t(const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, float* Y,
                               int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        if (tc == 1) {
            if (N >= 8192) {
                pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 1, 8>, dim3(static_cast<unsigned>((N + 7) / 8)), dim3(256), 0, stream, Wg, Wu, xt, yt, 1, N, K);
            } else {
                pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 1, 4>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, Wg, Wu, xt, yt, 1, N, K);
            }
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_homo<QT, 3, 4>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, Wg, Wu, xt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_homo_q81_t(const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, Q81Block* Y_q8_1,
                                   int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const unsigned blocks = static_cast<unsigned>(nb32_out);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        Q81Block* yt = Y_q8_1 + static_cast<size_t>(t0) * nb32_out;
        if (tc == 1) {
            pdl::launch(k_glimmer_ffn_swiglu_homo_q81<QT, 1>, dim3(blocks), dim3(256), 0, stream, Wg, Wu, xt, yt, 1, N, K);
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_homo_q81<QT, 3>, dim3(blocks), dim3(256), 0, stream, Wg, Wu, xt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_ffn_up_q81_t(const uint8_t* Wu, const Q81Block* X, const float* Y_gate_f32, Q81Block* Y_q8_1,
                                 int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const unsigned blocks = static_cast<unsigned>(nb32_out);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        const float* gt = Y_gate_f32 + static_cast<size_t>(t0) * N;
        Q81Block* yt = Y_q8_1 + static_cast<size_t>(t0) * nb32_out;
        if (tc == 1) {
            pdl::launch(k_glimmer_ffn_swiglu_up_q81<QT, 1>, dim3(blocks), dim3(256), 0, stream, Wu, xt, gt, yt, 1, N, K);
        } else {
            pdl::launch(k_glimmer_ffn_swiglu_up_q81<QT, 3>, dim3(blocks), dim3(256), 0, stream, Wu, xt, gt, yt, tc, N, K);
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_gemv_pair_q8_1_t(const uint8_t* W0, const uint8_t* W1, const Q81Block* X,
                                     float* Y0, float* Y1, int T, int N0, int N1, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* y0t = Y0 + static_cast<size_t>(t0) * N0;
        float* y1t = Y1 + static_cast<size_t>(t0) * N1;
        if (N0 == N1) {
            const int N = N0;
            const unsigned g = static_cast<unsigned>((N + 3) / 4);
            if (tc == 1) {
                pdl::launch(k_glimmer_gemv_pair_homo_q8_1<QT, 1, 4>, dim3(g), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, 1, N, K);
            } else {
                pdl::launch(k_glimmer_gemv_pair_homo_q8_1<QT, 3, 4>, dim3(g), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, tc, N, K);
            }
        } else {
            if (tc == 1) {
                const int g0 = (N0 + 7) / 8;
                const int g1 = (N1 + 7) / 8;
                pdl::launch(k_glimmer_gemv_pair_split_q8_1<QT, 1, 2, 4>, dim3(static_cast<unsigned>(g0 + g1)), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, 1, N0, N1, g0, K);
            } else {
                const int g0 = (N0 + 3) / 4;
                const int g1 = (N1 + 3) / 4;
                pdl::launch(k_glimmer_gemv_pair_split_q8_1<QT, 3, 1, 4>, dim3(static_cast<unsigned>(g0 + g1)), dim3(128), 0, stream, W0, W1, xt, y0t, y1t, tc, N0, N1, g0, K);
            }
        }
    }
}

template <NcQuantType QT>
void launch_glimmer_gemv_triple_q8_1_t(const uint8_t* Wq, const uint8_t* Wkv, const uint8_t* Wg,
                                       const Q81Block* X, float* Yq, float* Ykv, float* Yg,
                                       int T, int N_qg, int N_kv, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int g_qg = (N_qg + 3) / 4;
    const unsigned g = static_cast<unsigned>(g_qg + N_kv);
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yqt = Yq + static_cast<size_t>(t0) * N_qg;
        float* ykt = Ykv + static_cast<size_t>(t0) * N_kv;
        float* ygt = Yg + static_cast<size_t>(t0) * N_qg;
        if (tc == 1) {
            pdl::launch(k_glimmer_gemv_triple_homo_q8_1<QT, 1, 4>, dim3(g), dim3(128), 0, stream, Wq, Wkv, Wg, xt, yqt, ykt, ygt, 1, N_qg, N_kv, g_qg, K);
        } else {
            pdl::launch(k_glimmer_gemv_triple_homo_q8_1<QT, 3, 4>, dim3(g), dim3(128), 0, stream, Wq, Wkv, Wg, xt, yqt, ykt, ygt, tc, N_qg, N_kv, g_qg, K);
        }
    }
}

// ============================================================================
// 3. Legacy Dense K-Quant GEMV Kernels (M=1..6, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f16_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const __half* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), w0.x, s); s = fmaf(kq_bf16_to_f32(ab[1]), w0.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), w1.x, s); s = fmaf(kq_bf16_to_f32(ab[3]), w1.y, s);
                s = fmaf(kq_bf16_to_f32(ab[4]), w2.x, s); s = fmaf(kq_bf16_to_f32(ab[5]), w2.y, s);
                s = fmaf(kq_bf16_to_f32(ab[6]), w3.x, s); s = fmaf(kq_bf16_to_f32(ab[7]), w3.y, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// 4. Fast Prefill & Tiled Dequant Kernels (ALL 24 Float & Quant Types!)
//    Supports BF16, FP16, F32, __nv_fp8_e4m3, and raw uint8_t (FP8 E4M3).
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v, float fp8_scale = 32.0f) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) {
        return kq_f32_to_bf16(v);
    } else if constexpr (std::is_same<DstT, float>::value) {
        return v;
    } else if constexpr (std::is_same<DstT, uint8_t>::value) {
        return hip_f32_to_fp8_e4m3fn(v * fp8_scale);
    } else {
        return __float2half(v);
    }
}

__device__ __forceinline__ void kq_maybe_write_inv_scale(float* dst_scale_out, float fp8_scale) {
    if (dst_scale_out != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0) {
        *dst_scale_out = (fp8_scale > 0.0f) ? (1.0f / fp8_scale) : 1.0f;
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0), fp8_scale);
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0), fp8_scale);
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1), fp8_scale);
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2), fp8_scale);
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3), fp8_scale);
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q), fp8_scale);
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q, fp8_scale);
}

template <typename DstT>
__device__ __forceinline__ void kq_store4_signed(DstT* y, uint32_t g, uint8_t signs4, float scale, float fp8_scale) {
    if constexpr (std::is_same<DstT, uint8_t>::value) {
        uint32_t p = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            const uint8_t f8 = hip_f32_to_fp8_e4m3fn(scale * (float)v * fp8_scale);
            p |= (static_cast<uint32_t>(f8) << (8 * k));
        }
        *reinterpret_cast<uint32_t*>(y) = p;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            y[k] = cvt_f32_dst<DstT>(scale * (float)v, fp8_scale);
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2xs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 74;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint16_t q16 = ld_u16(p + 2u + (size_t)(ib32 * 4 + l) * 2u);
    const uint8_t scb = __ldg(p + 66u + ib32);
    const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
    const float scale = d * (0.5f + (float)sc4) * 0.25f;
    const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
    const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 82;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t q0 = __ldg(p + 2u + (size_t)(ib32 * 4 + l));
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
    const uint64_t grid = iq::c_iq2s_grid[gidx];
    const uint8_t sbyte = __ldg(p + 34u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 74u + (size_t)ib32);
    const float scale = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, sbyte & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                 float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 98;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
    const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
    const uint32_t aux1 = ld_u32_a2(p + 66u + (size_t)ib32 * 4u);
    const float scale = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
    const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, g1, (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t i0 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
    const uint32_t i1 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
    const uint32_t g0 = iq::c_iq3s_grid[i0];
    const uint32_t g1 = iq::c_iq3s_grid[i1];
    const uint8_t sbyte = __ldg(p + 74u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 106u + (size_t)(ib32 >> 1));
    const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
    const float scale = d * (1.0f + 2.0f * (float)sc4);
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, sbyte & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, g1, (sbyte >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q2_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t packed = __ldg(p + 2u + (size_t)(lane >> 1));
    const int sh = (lane & 1) * 4;
    const int q0 = (int)((packed >> sh) & 3u) - 1;
    const int q1 = (int)((packed >> (sh + 2)) & 3u) - 1;
    DstT* y = dst + b * 64 + lane * 2;
    y[0] = cvt_f32_dst<DstT>(d * (float)q0, fp8_scale);
    y[1] = cvt_f32_dst<DstT>(d * (float)q1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_nvfp4(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 36;
    const int s = lane >> 3;  // sub-block 0..3
    const int j = lane & 7;   // byte 0..7 within sub-block
    const float d = nvfp4_ue4m3_half_dev(__ldg(p + s));
    const uint8_t qb = __ldg(p + 4u + (size_t)(s * 8 + j));
    const int8_t v0 = iq::c_kvalues_mxfp4x2[qb & 0x0Fu];
    const int8_t v1 = iq::c_kvalues_mxfp4x2[qb >> 4];
    DstT* y = dst + b * 64 + s * 16;
    y[j]     = cvt_f32_dst<DstT>(d * (float)v0, fp8_scale);
    y[j + 8] = cvt_f32_dst<DstT>(d * (float)v1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q2k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
              float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 84;
    const int ib32 = lane >> 2, l = lane & 3;
    const int n = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p + 80u);
    const float dmin = ld_f16_f32(p + 82u);
    const uint8_t scb = __ldg(p + (size_t)(2 * ib32 + hf));
    const float dl = d * (float)(scb & 0xFu);
    const float ml = dmin * (float)(scb >> 4);
    const uint8_t* qp = p + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t q = (__ldg(qp + k) >> shift) & 3u;
        y[k] = cvt_f32_dst<DstT>(fmaf(dl, (float)q, -ml), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                 float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 66;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint32_t aux0 = ld_u32_a2(p + 2u + (size_t)ib32 * 8u);
    const uint32_t aux1 = ld_u32_a2(p + 6u + (size_t)ib32 * 8u);
    const float scale = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
    const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, signs & 0xFu, scale, fp8_scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (signs >> 4) & 0xFu, scale, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq4xs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 136;
    const int ib = lane >> 2, l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    const float d = ld_f16_f32(p);
    const uint16_t sh = ld_u16(p + 2u);
    const uint8_t sl_b = __ldg(p + 4u + (size_t)(ib >> 1));
    const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float scale = d * (float)(ls - 32);
    const uint8_t* qp = p + 8u + (size_t)(ib * 16 + sub8 * 8);
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t b = __ldg(qp + k);
        const int8_t v = iq::c_kvalues_iq4nl[hi_nib ? (b >> 4) : (b & 15u)];
        y[k] = cvt_f32_dst<DstT>(scale * (float)v, fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq1s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 50;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint16_t qhv = ld_u16(p + 34u + (size_t)(ib32 * 2));
    const float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
    const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t gidx = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
    const uint64_t gp = iq::c_iq1s_grid[gidx];
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t qv = (int8_t)((gp >> (8 * k)) & 0xFFu);
        y[k] = cvt_f32_dst<DstT>(dl * ((float)qv + delta), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq1m(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 56;
    const int ib = lane >> 2, l = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    const uint16_t sc0 = ld_u16(p + 48u);
    const uint16_t sc1 = ld_u16(p + 50u);
    const uint16_t sc2 = ld_u16(p + 52u);
    const uint16_t sc3 = ld_u16(p + 54u);
    const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                          ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = __half2float(__ushort_as_half(scale_u16));
    const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
    const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
    const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
    const float dl = d * (float)(2 * sc3b + 1);
    const uint8_t qhb = __ldg(p + 32u + (size_t)(2 * ib + hf));
    const uint8_t qsb = __ldg(p + (size_t)(4 * ib + l));
    const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    const uint64_t gp = iq::c_iq1s_grid[gidx];
    DstT* y = dst + sb * 256 + q_off;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t qv = (int8_t)((gp >> (8 * k)) & 0xFFu);
        y[k] = cvt_f32_dst<DstT>(dl * ((float)qv + delta), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_q2(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 80;
    const int ib = lane >> 2, l = lane & 3;
    const float d = ld_f16_f32(p + 76u) * 0.125f;
    const uint8_t scb = __ldg(p + 68u + ib);
    const float dl = d * (float)(2 * ((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)) + 1);
    const uint32_t dmask = ld_u32_a2(p + 64u);
    const bool neg = ((dmask >> (ib * 4 + l)) & 1u) != 0u;
    const uint8_t b0 = __ldg(p + ib * 8 + l * 2 + 0);
    const uint8_t b1 = __ldg(p + ib * 8 + l * 2 + 1);
    const int w0 = hip_dev::rp_q2_unpack4(b0, neg);
    const int w1 = hip_dev::rp_q2_unpack4(b1, neg);
    DstT* y = dst + sb * 256 + (ib << 5) + (l << 3);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        y[k]     = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w0 >> (8 * k)) & 0xFF), fp8_scale);
        y[k + 4] = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w1 >> (8 * k)) & 0xFF), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_q3(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 108;
    const int ib = lane >> 2, l = lane & 3;
    const float d = ld_f16_f32(p + 104u);
    const uint8_t scb = __ldg(p + 96u + ib);
    const float dl = d * (0.125f + 0.25f * (float)((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)));
    const uint32_t u0 = ld_u32_a2(p + ib * 12 + 0);
    const uint32_t u1 = ld_u32_a2(p + ib * 12 + 4);
    const uint32_t u2 = ld_u32_a2(p + ib * 12 + 8);
    int w0, w1;
    if (l == 0) {
        w0 = hip_dev::rp_q3_unpack4(u0 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u);
    } else if (l == 1) {
        w0 = hip_dev::rp_q3_unpack4(u1 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u);
    } else if (l == 2) {
        w0 = hip_dev::rp_q3_unpack4(u2 & 0x07070707u);
        w1 = hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u);
    } else {
        w0 = hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u));
        w1 = hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u));
    }
    DstT* y = dst + sb * 256 + (ib << 5) + (l << 3);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        y[k]     = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w0 >> (8 * k)) & 0xFF), fp8_scale);
        y[k + 4] = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w1 >> (8 * k)) & 0xFF), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_q4_iq3s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                     float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 136;
    const int ib = lane >> 2, l = lane & 3;
    const int hi_nib = l >> 1, sub8 = l & 1;
    const float d = ld_f16_f32(p + 132u);
    const uint32_t sc8 = ld_u32_a2(p + 128u);
    const float dl = d * (float)(1 + 2 * (int)((sc8 >> (4 * ib)) & 0x0Fu));
    const uint8_t* qp = p + ib * 16 + sub8 * 8;
    DstT* y = dst + sb * 256 + (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t b = __ldg(qp + k);
        const int q = hi_nib ? (b >> 4) : (b & 0x0Fu);
        y[k] = cvt_f32_dst<DstT>(dl * (float)(2 * q - 15), fp8_scale);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_q4_iq3xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb,
                       float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 136;
    const int ib = lane >> 2, l = lane & 3;
    const int hi_nib = l >> 1, sub8 = l & 1;
    const float d = ld_f16_f32(p + 132u);
    const uint32_t sc8 = ld_u32_a2(p + 128u);
    const float dl = d * (0.5f + (float)((sc8 >> (4 * ib)) & 0x0Fu));
    const uint8_t* qp = p + ib * 16 + sub8 * 8;
    const int2 v0 = hip_dev::iq3xxs_lut16(ld_u32_a2(qp + 0));
    const int2 v1 = hip_dev::iq3xxs_lut16(ld_u32_a2(qp + 4));
    const int w0 = hi_nib ? v0.y : v0.x;
    const int w1 = hi_nib ? v1.y : v1.x;
    DstT* y = dst + sb * 256 + (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        y[k]     = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w0 >> (8 * k)) & 0xFF), fp8_scale);
        y[k + 4] = cvt_f32_dst<DstT>(dl * (float)(int8_t)((w1 >> (8 * k)) & 0xFF), fp8_scale);
    }
}

// ---- GPU Load-Time 100% Lossless IQ* -> Zero-LUT Repacker Kernels (1 thread / 256-elem superblock) ----
__device__ __forceinline__ uint8_t rp_iq2_encode(uint8_t mag, bool neg) {
    const uint8_t m = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return static_cast<uint8_t>(m | (neg ? 4u : 0u));
}

__global__ void __launch_bounds__(256)
k_repack_iq1s_to_rp_q2(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nsb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 50;
    uint8_t* out = dst + sb * 80;
    const uint16_t d_u16 = ld_u16(p);
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 34;
    uint32_t dmask = 0u;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t hw = ld_u16(qh + ib * 2);
        const uint8_t s3 = static_cast<uint8_t>((hw >> 12) & 7u);
        out[68 + ib] = static_cast<uint8_t>(s3 | (s3 << 4));
        if ((hw & 0x8000u) != 0u) dmask |= (0xFu << (ib * 4));
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | ((static_cast<uint32_t>(hw >> (3 * l)) & 7u) << 8);
            const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[idx]);
            uint8_t b0 = 0u, b1 = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                b0 |= static_cast<uint8_t>(((g >> (8 * k)) & 3u) << (2 * k));
                b1 |= static_cast<uint8_t>(((g >> (8 * k + 4)) & 3u) << (2 * k));
            }
            out[ib * 8 + l * 2 + 0] = b0;
            out[ib * 8 + l * 2 + 1] = b1;
        }
    }
    *reinterpret_cast<uint32_t*>(out + 64) = dmask;
    *reinterpret_cast<uint16_t*>(out + 76) = d_u16;
    *reinterpret_cast<uint16_t*>(out + 78) = 0u;
}

__global__ void __launch_bounds__(256)
k_repack_iq1m_to_rp_q2(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nsb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 56;
    uint8_t* out = dst + sb * 80;
    const uint16_t s0 = ld_u16(p + 48), s1 = ld_u16(p + 50);
    const uint16_t s2 = ld_u16(p + 52), s3 = ld_u16(p + 54);
    const uint16_t d_u16 = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                 ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const uint8_t* qs = p;
    const uint8_t* qh = p + 32;
    uint32_t dmask = 0u;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
        const int sh = 6 * (ib & 1);
        out[68 + ib] = static_cast<uint8_t>(((sw >> sh) & 7u) | (((sw >> (sh + 3)) & 7u) << 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t qhb = qh[ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
            if ((qhb & ((l & 1) ? 0x80u : 0x08u)) != 0u) dmask |= (1u << (ib * 4 + l));
            const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[idx]);
            uint8_t b0 = 0u, b1 = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                b0 |= static_cast<uint8_t>(((g >> (8 * k)) & 3u) << (2 * k));
                b1 |= static_cast<uint8_t>(((g >> (8 * k + 4)) & 3u) << (2 * k));
            }
            out[ib * 8 + l * 2 + 0] = b0;
            out[ib * 8 + l * 2 + 1] = b1;
        }
    }
    *reinterpret_cast<uint32_t*>(out + 64) = dmask;
    *reinterpret_cast<uint16_t*>(out + 76) = d_u16;
    *reinterpret_cast<uint16_t*>(out + 78) = 0u;
}

template <int SRC_QT>
__global__ void __launch_bounds__(256)
k_repack_iq2_to_rp_q3(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nsb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (sb >= nsb) return;
    constexpr int SRC_B = (SRC_QT == 16) ? 66 : ((SRC_QT == 17) ? 74 : 82);
    const uint8_t* p = src + sb * SRC_B;
    uint8_t* out = dst + sb * 108;
    const uint16_t d_u16 = ld_u16(p);
    for (int ib = 0; ib < 8; ++ib) {
        uint8_t c[32];
        uint8_t scb = 0u;
        if constexpr (SRC_QT == 16) {
            const uint8_t* gidx = p + 2 + ib * 8;
            const uint32_t aux = static_cast<uint32_t>(ld_u16(gidx + 4)) | (static_cast<uint32_t>(ld_u16(gidx + 6)) << 16);
            const uint8_t sc4 = static_cast<uint8_t>(aux >> 28);
            scb = static_cast<uint8_t>(sc4 | (sc4 << 4));
            for (int l = 0; l < 4; ++l) {
                const uint64_t gv = __ldg(&iq::c_iq2xxs_grid[gidx[l]]);
                const uint32_t sk = (aux >> (7 * l)) & 127u;
                const uint8_t sgn = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
                for (int j = 0; j < 8; ++j) {
                    c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            }
        } else if constexpr (SRC_QT == 17) {
            scb = p[66 + ib];
            for (int l = 0; l < 4; ++l) {
                const uint16_t qw = ld_u16(p + 2 + (ib * 4 + l) * 2);
                const uint64_t gv = __ldg(&iq::c_iq2xs_grid[qw & 511u]);
                const uint32_t sk = qw >> 9;
                const uint8_t sgn = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
                for (int j = 0; j < 8; ++j) {
                    c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            }
        } else {
            scb = p[74 + ib];
            const uint8_t hb = p[66 + ib];
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(p[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hb) >> (2 * l)) & 3u) << 8);
                const uint64_t gv = __ldg(&iq::c_iq2s_grid[idx]);
                const uint8_t sgn = p[34 + ib * 4 + l];
                for (int j = 0; j < 8; ++j) {
                    c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            }
        }
        uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = static_cast<uint32_t>(c[0 + j]) | (static_cast<uint32_t>(c[4 + j]) << 3) | ((static_cast<uint32_t>(c[24 + j]) & 3u) << 6);
            const uint32_t b1 = static_cast<uint32_t>(c[8 + j]) | (static_cast<uint32_t>(c[12 + j]) << 3) |
                                (((static_cast<uint32_t>(c[24 + j]) >> 2) & 1u) << 6) |
                                (((static_cast<uint32_t>(c[28 + j]) >> 2) & 1u) << 7);
            const uint32_t b2 = static_cast<uint32_t>(c[16 + j]) | (static_cast<uint32_t>(c[20 + j]) << 3) | ((static_cast<uint32_t>(c[28 + j]) & 3u) << 6);
            u0 |= (b0 << (8 * j));
            u1 |= (b1 << (8 * j));
            u2 |= (b2 << (8 * j));
        }
        *reinterpret_cast<uint32_t*>(out + ib * 12 + 0) = u0;
        *reinterpret_cast<uint32_t*>(out + ib * 12 + 4) = u1;
        *reinterpret_cast<uint32_t*>(out + ib * 12 + 8) = u2;
        out[96 + ib] = scb;
    }
    *reinterpret_cast<uint16_t*>(out + 104) = d_u16;
    *reinterpret_cast<uint16_t*>(out + 106) = 0u;
}

__global__ void __launch_bounds__(256)
k_repack_iq3s_to_rp_q4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nsb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    uint8_t* out = dst + sb * 136;
    const uint16_t d_u16 = ld_u16(p);
    const uint8_t* qs  = p + 2;
    const uint8_t* qh  = p + 66;
    const uint8_t* sgn = p + 74;
    const uint32_t scw = static_cast<uint32_t>(ld_u16(p + 106)) | (static_cast<uint32_t>(ld_u16(p + 108)) << 16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t hb = qh[ib];
        uint8_t q[32];
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l + 0)) & 1u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = __ldg(&iq::c_iq3s_grid[i0]);
            const uint32_t g1 = __ldg(&iq::c_iq3s_grid[i1]);
            const uint8_t s = sgn[ib * 4 + l];
            for (int j = 0; j < 4; ++j) {
                const int m0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                const int m1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                const int v0 = (s & (1u << j)) ? -m0 : m0;
                const int v1 = (s & (1u << (j + 4))) ? -m1 : m1;
                q[l * 8 + j]     = static_cast<uint8_t>((v0 + 15) >> 1);
                q[l * 8 + j + 4] = static_cast<uint8_t>((v1 + 15) >> 1);
            }
        }
        for (int j = 0; j < 16; ++j) {
            out[ib * 16 + j] = static_cast<uint8_t>(q[j] | (q[16 + j] << 4));
        }
    }
    *reinterpret_cast<uint32_t*>(out + 128) = scw;
    *reinterpret_cast<uint16_t*>(out + 132) = d_u16;
    *reinterpret_cast<uint16_t*>(out + 134) = 0u;
}

__global__ void __launch_bounds__(256)
k_repack_iq3xxs_to_rp_q4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nsb) {
    const int64_t sb = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 98;
    uint8_t* out = dst + sb * 136;
    const uint16_t d_u16 = ld_u16(p);
    const uint8_t* qs = p + 2;
    const uint8_t* ss = p + 66;
    uint32_t sc8 = 0u;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = static_cast<uint32_t>(ld_u16(ss + ib * 4)) | (static_cast<uint32_t>(ld_u16(ss + ib * 4 + 2)) << 16);
        sc8 |= ((aux >> 28) << (4 * ib));
        uint8_t q[32];
        for (int l = 0; l < 4; ++l) {
            const uint32_t sk = (aux >> (7 * l)) & 127u;
            const uint8_t s = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
            const uint32_t g0 = __ldg(&iq::c_iq3xxs_grid[qs[ib * 8 + 2 * l + 0]]);
            const uint32_t g1 = __ldg(&iq::c_iq3xxs_grid[qs[ib * 8 + 2 * l + 1]]);
            for (int j = 0; j < 4; ++j) {
                const uint32_t m0 = (g0 >> (8 * j)) & 0xFFu;
                const uint32_t m1 = (g1 >> (8 * j)) & 0xFFu;
                const uint8_t idx0 = (m0 == 62u) ? 7u : static_cast<uint8_t>((m0 - 4u) >> 3);
                const uint8_t idx1 = (m1 == 62u) ? 7u : static_cast<uint8_t>((m1 - 4u) >> 3);
                q[l * 8 + j]     = static_cast<uint8_t>(idx0 | ((s & (1u << j)) ? 8u : 0u));
                q[l * 8 + j + 4] = static_cast<uint8_t>(idx1 | ((s & (1u << (j + 4))) ? 8u : 0u));
            }
        }
        for (int j = 0; j < 16; ++j) {
            out[ib * 16 + j] = static_cast<uint8_t>(q[j] | (q[16 + j] << 4));
        }
    }
    *reinterpret_cast<uint32_t*>(out + 128) = sc8;
    *reinterpret_cast<uint16_t*>(out + 132) = d_u16;
    *reinterpret_cast<uint16_t*>(out + 134) = 0u;
}

// Phase 2 lossless 16-row separated-header tile repacker kernels (all 8 RP_T16_* formats 54..61).
// One thread per (tile_idx, sb, row_in_tile=0..15): 1-pass direct GPU repack from raw GGUF OR RP_Q*,
// 100% bit-exact, 0 intermediate buffers, 0 spills.
template <int SRC_QT>
__global__ void __launch_bounds__(256)
k_repack_t16(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nsb, int n_tiles) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    const int64_t total_jobs = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(nsb) * 16LL;
    if (idx >= total_jobs) return;
    const int r = static_cast<int>(idx & 15LL);
    const int64_t tb_idx = idx >> 4;
    const int t16 = static_cast<int>(tb_idx / nsb);
    const int sb  = static_cast<int>(tb_idx - static_cast<int64_t>(t16) * nsb);
    const int row = (t16 << 4) + r;

    constexpr size_t kSrcB =
        (SRC_QT == 19) ? 50u : (SRC_QT == 29) ? 56u : (SRC_QT == 50) ? 80u :
        (SRC_QT == 16) ? 66u : (SRC_QT == 17) ? 74u : (SRC_QT == 22) ? 82u : (SRC_QT == 51) ? 108u :
        (SRC_QT == 21) ? 110u : (SRC_QT == 52) ? 136u :
        (SRC_QT == 18) ? 98u  : (SRC_QT == 53) ? 136u :
        (SRC_QT == 11) ? 110u : (SRC_QT == 10) ? 84u : (SRC_QT == 12) ? 144u : 136u;
    constexpr size_t kTileB =
        (SRC_QT == 19 || SRC_QT == 29 || SRC_QT == 50) ? 1248u :
        (SRC_QT == 16 || SRC_QT == 17 || SRC_QT == 22 || SRC_QT == 51) ? 1696u :
        (SRC_QT == 21 || SRC_QT == 52 || SRC_QT == 18 || SRC_QT == 53) ? 2144u :
        (SRC_QT == 11) ? 1760u : (SRC_QT == 10) ? 1344u : (SRC_QT == 12) ? 2304u : 2176u;

    const uint8_t* p = src + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * kSrcB;
    uint8_t* tb = dst + (static_cast<size_t>(t16) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * kTileB;

    if constexpr (SRC_QT == 19 || SRC_QT == 29 || SRC_QT == 50) {
        // -> RP_T16_Q2 (1248 B/tile = 78 B/row)
        uint32_t dmask = 0u;
        uint32_t sc0 = 0u, sc1 = 0u;
        uint16_t d_u16 = 0u;
        uint32_t lo_w[2][4], hi_w[2][4];
        if constexpr (SRC_QT == 50) {
            dmask = ld_u32_a2(p + 64u);
            sc0   = ld_u32_a2(p + 68u);
            sc1   = ld_u32_a2(p + 72u);
            d_u16 = ld_u16(p + 76u);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int ib = half * 4 + k;
                    const uint32_t qw0 = ld_u32_a2(p + ib * 8 + 0);
                    const uint32_t qw1 = ld_u32_a2(p + ib * 8 + 4);
                    lo_w[half][k] = (qw0 & 0xFFFFu) | ((qw1 & 0xFFFFu) << 16);
                    hi_w[half][k] = (qw0 >> 16) | (qw1 & 0xFFFF0000u);
                }
            }
        } else if constexpr (SRC_QT == 19) {
            d_u16 = ld_u16(p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 34;
            for (int half = 0; half < 2; ++half) {
                uint32_t sch = 0u;
                for (int k = 0; k < 4; ++k) {
                    const int ib = half * 4 + k;
                    const uint16_t hw = ld_u16(qh + ib * 2);
                    const uint8_t s3 = static_cast<uint8_t>((hw >> 12) & 7u);
                    sch |= static_cast<uint32_t>(s3 | (s3 << 4)) << (8 * k);
                    if ((hw & 0x8000u) != 0u) dmask |= (0xFu << (ib * 4));
                    uint32_t qw0 = 0u, qw1 = 0u;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = static_cast<uint32_t>(qs[ib * 4 + l]) | ((static_cast<uint32_t>(hw >> (3 * l)) & 7u) << 8);
                        const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[gidx]);
                        uint8_t b0 = 0u, b1 = 0u;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            b0 |= static_cast<uint8_t>(((g >> (8 * m)) & 3u) << (2 * m));
                            b1 |= static_cast<uint8_t>(((g >> (8 * m + 4)) & 3u) << (2 * m));
                        }
                        const uint32_t pair16 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
                        if (l < 2) qw0 |= (pair16 << (16 * l));
                        else       qw1 |= (pair16 << (16 * (l - 2)));
                    }
                    lo_w[half][k] = (qw0 & 0xFFFFu) | ((qw1 & 0xFFFFu) << 16);
                    hi_w[half][k] = (qw0 >> 16) | (qw1 & 0xFFFF0000u);
                }
                if (half == 0) sc0 = sch; else sc1 = sch;
            }
        } else {
            const uint16_t s0 = ld_u16(p + 48), s1 = ld_u16(p + 50);
            const uint16_t s2 = ld_u16(p + 52), s3 = ld_u16(p + 54);
            d_u16 = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                          ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const uint8_t* qs = p;
            const uint8_t* qh = p + 32;
            for (int half = 0; half < 2; ++half) {
                uint32_t sch = 0u;
                for (int k = 0; k < 4; ++k) {
                    const int ib = half * 4 + k;
                    const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
                    const int sh = 6 * (ib & 1);
                    const uint8_t scb = static_cast<uint8_t>(((sw >> sh) & 7u) | (((sw >> (sh + 3)) & 7u) << 4));
                    sch |= static_cast<uint32_t>(scb) << (8 * k);
                    uint32_t qw0 = 0u, qw1 = 0u;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t qhb = qh[ib * 2 + (l >> 1)];
                        const uint32_t gidx = static_cast<uint32_t>(qs[ib * 4 + l]) | ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
                        if ((qhb & ((l & 1) ? 0x80u : 0x08u)) != 0u) dmask |= (1u << (ib * 4 + l));
                        const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[gidx]);
                        uint8_t b0 = 0u, b1 = 0u;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            b0 |= static_cast<uint8_t>(((g >> (8 * m)) & 3u) << (2 * m));
                            b1 |= static_cast<uint8_t>(((g >> (8 * m + 4)) & 3u) << (2 * m));
                        }
                        const uint32_t pair16 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
                        if (l < 2) qw0 |= (pair16 << (16 * l));
                        else       qw1 |= (pair16 << (16 * (l - 2)));
                    }
                    lo_w[half][k] = (qw0 & 0xFFFFu) | ((qw1 & 0xFFFFu) << 16);
                    hi_w[half][k] = (qw0 >> 16) | (qw1 & 0xFFFF0000u);
                }
                if (half == 0) sc0 = sch; else sc1 = sch;
            }
        }
        *reinterpret_cast<uint4*>(tb + 0   + r * 16)        = make_uint4(lo_w[0][0], lo_w[0][1], lo_w[0][2], lo_w[0][3]);
        *reinterpret_cast<uint4*>(tb + 0   + (16 + r) * 16) = make_uint4(hi_w[0][0], hi_w[0][1], hi_w[0][2], hi_w[0][3]);
        *reinterpret_cast<uint4*>(tb + 512 + r * 16)        = make_uint4(lo_w[1][0], lo_w[1][1], lo_w[1][2], lo_w[1][3]);
        *reinterpret_cast<uint4*>(tb + 512 + (16 + r) * 16) = make_uint4(hi_w[1][0], hi_w[1][1], hi_w[1][2], hi_w[1][3]);
        *reinterpret_cast<uint32_t*>(tb + 1024 + r * 4) = dmask;
        *reinterpret_cast<uint32_t*>(tb + 1088 + r * 4) = sc0;
        *reinterpret_cast<uint32_t*>(tb + 1152 + r * 4) = sc1;
        *reinterpret_cast<uint16_t*>(tb + 1216 + r * 2) = d_u16;
    } else if constexpr (SRC_QT == 16 || SRC_QT == 17 || SRC_QT == 22 || SRC_QT == 51) {
        // -> RP_T16_Q3 (1696 B/tile = 106 B/row)
        if constexpr (SRC_QT == 51) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const uint8_t* s0 = p + s * 16;
                const uint8_t* s1 = p + 48 + s * 16;
                *reinterpret_cast<uint4*>(tb + s * 512 + r * 16)        = make_uint4(ld_u32_a2(s0 + 0), ld_u32_a2(s0 + 4), ld_u32_a2(s0 + 8), ld_u32_a2(s0 + 12));
                *reinterpret_cast<uint4*>(tb + s * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(s1 + 0), ld_u32_a2(s1 + 4), ld_u32_a2(s1 + 8), ld_u32_a2(s1 + 12));
            }
            *reinterpret_cast<uint32_t*>(tb + 1536 + r * 4) = ld_u32_a2(p + 96);
            *reinterpret_cast<uint32_t*>(tb + 1600 + r * 4) = ld_u32_a2(p + 100);
            *reinterpret_cast<uint16_t*>(tb + 1664 + r * 2) = ld_u16(p + 104);
        } else {
            const uint16_t d_u16 = ld_u16(p);
            uint32_t sc0 = 0u, sc1 = 0u;
            for (int half = 0; half < 2; ++half) {
                uint32_t sch = 0u;
                for (int k = 0; k < 4; ++k) {
                    const int ib = half * 4 + k;
                    uint8_t c[32];
                    uint8_t scb = 0u;
                    if constexpr (SRC_QT == 16) {
                        const uint8_t* gidx = p + 2 + ib * 8;
                        const uint32_t aux = static_cast<uint32_t>(ld_u16(gidx + 4)) | (static_cast<uint32_t>(ld_u16(gidx + 6)) << 16);
                        const uint8_t sc4 = static_cast<uint8_t>(aux >> 28);
                        scb = static_cast<uint8_t>(sc4 | (sc4 << 4));
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t gv = __ldg(&iq::c_iq2xxs_grid[gidx[l]]);
                            const uint32_t sk = (aux >> (7 * l)) & 127u;
                            const uint8_t sgn = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                        }
                    } else if constexpr (SRC_QT == 17) {
                        scb = p[66 + ib];
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint16_t qw = ld_u16(p + 2 + (ib * 4 + l) * 2);
                            const uint64_t gv = __ldg(&iq::c_iq2xs_grid[qw & 511u]);
                            const uint32_t sk = qw >> 9;
                            const uint8_t sgn = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                        }
                    } else {
                        scb = p[74 + ib];
                        const uint8_t hb = p[66 + ib];
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t gidx = static_cast<uint32_t>(p[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hb) >> (2 * l)) & 3u) << 8);
                            const uint64_t gv = __ldg(&iq::c_iq2s_grid[gidx]);
                            const uint8_t sgn = p[34 + ib * 4 + l];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) c[l * 8 + j] = rp_iq2_encode(static_cast<uint8_t>((gv >> (8 * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                        }
                    }
                    uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t b0 = static_cast<uint32_t>(c[0 + j]) | (static_cast<uint32_t>(c[4 + j]) << 3) | ((static_cast<uint32_t>(c[24 + j]) & 3u) << 6);
                        const uint32_t b1 = static_cast<uint32_t>(c[8 + j]) | (static_cast<uint32_t>(c[12 + j]) << 3) |
                                            (((static_cast<uint32_t>(c[24 + j]) >> 2) & 1u) << 6) |
                                            (((static_cast<uint32_t>(c[28 + j]) >> 2) & 1u) << 7);
                        const uint32_t b2 = static_cast<uint32_t>(c[16 + j]) | (static_cast<uint32_t>(c[20 + j]) << 3) | ((static_cast<uint32_t>(c[28 + j]) & 3u) << 6);
                        u0 |= (b0 << (8 * j)); u1 |= (b1 << (8 * j)); u2 |= (b2 << (8 * j));
                    }
                    const int wi0 = k * 3 + 0, wi1 = k * 3 + 1, wi2 = k * 3 + 2;
                    const int hrow = (half * 16 + r) * 16;
                    *reinterpret_cast<uint32_t*>(tb + (wi0 >> 2) * 512 + hrow + (wi0 & 3) * 4) = u0;
                    *reinterpret_cast<uint32_t*>(tb + (wi1 >> 2) * 512 + hrow + (wi1 & 3) * 4) = u1;
                    *reinterpret_cast<uint32_t*>(tb + (wi2 >> 2) * 512 + hrow + (wi2 & 3) * 4) = u2;
                    sch |= static_cast<uint32_t>(scb) << (8 * k);
                }
                if (half == 0) sc0 = sch; else sc1 = sch;
            }
            *reinterpret_cast<uint32_t*>(tb + 1536 + r * 4) = sc0;
            *reinterpret_cast<uint32_t*>(tb + 1600 + r * 4) = sc1;
            *reinterpret_cast<uint16_t*>(tb + 1664 + r * 2) = d_u16;
        }
    } else if constexpr (SRC_QT == 21 || SRC_QT == 52 || SRC_QT == 18 || SRC_QT == 53) {
        // -> RP_T16_IQ3S / RP_T16_IQ3XXS (2144 B/tile = 134 B/row)
        if constexpr (SRC_QT == 52 || SRC_QT == 53) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint8_t* ib0 = p + (s * 2) * 16;
                const uint8_t* ib1 = p + (s * 2 + 1) * 16;
                *reinterpret_cast<uint4*>(tb + s * 512 + r * 16)        = make_uint4(ld_u32_a2(ib0 + 0), ld_u32_a2(ib0 + 4), ld_u32_a2(ib1 + 0), ld_u32_a2(ib1 + 4));
                *reinterpret_cast<uint4*>(tb + s * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(ib0 + 8), ld_u32_a2(ib0 + 12), ld_u32_a2(ib1 + 8), ld_u32_a2(ib1 + 12));
            }
            *reinterpret_cast<uint32_t*>(tb + 2048 + r * 4) = ld_u32_a2(p + 128);
            *reinterpret_cast<uint16_t*>(tb + 2112 + r * 2) = ld_u16(p + 132);
        } else if constexpr (SRC_QT == 21) {
            const uint16_t d_u16 = ld_u16(p);
            const uint8_t* qs = p + 2, *qh = p + 66, *sgn = p + 74;
            const uint32_t scw = static_cast<uint32_t>(ld_u16(p + 106)) | (static_cast<uint32_t>(ld_u16(p + 108)) << 16);
            for (int s = 0; s < 4; ++s) {
                uint32_t w_lo[4], w_hi[4];
                for (int ph = 0; ph < 2; ++ph) {
                    const int ib = s * 2 + ph;
                    const uint8_t hb = qh[ib];
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i0 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l + 0)) & 1u) << 8);
                        const uint32_t i1 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t g0 = __ldg(&iq::c_iq3s_grid[i0]), g1 = __ldg(&iq::c_iq3s_grid[i1]);
                        const uint8_t sg = sgn[ib * 4 + l];
                        for (int j = 0; j < 4; ++j) {
                            const int m0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu), m1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                            const int v0 = (sg & (1u << j)) ? -m0 : m0, v1 = (sg & (1u << (j + 4))) ? -m1 : m1;
                            q[l * 8 + j]     = static_cast<uint8_t>((v0 + 15) >> 1);
                            q[l * 8 + j + 4] = static_cast<uint8_t>((v1 + 15) >> 1);
                        }
                    }
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p0 |= static_cast<uint32_t>(q[j +  0] | (q[j + 16] << 4)) << (8 * j);
                        p1 |= static_cast<uint32_t>(q[j +  4] | (q[j + 20] << 4)) << (8 * j);
                        p2 |= static_cast<uint32_t>(q[j +  8] | (q[j + 24] << 4)) << (8 * j);
                        p3 |= static_cast<uint32_t>(q[j + 12] | (q[j + 28] << 4)) << (8 * j);
                    }
                    w_lo[ph * 2 + 0] = p0; w_lo[ph * 2 + 1] = p1;
                    w_hi[ph * 2 + 0] = p2; w_hi[ph * 2 + 1] = p3;
                }
                *reinterpret_cast<uint4*>(tb + s * 512 + r * 16)        = make_uint4(w_lo[0], w_lo[1], w_lo[2], w_lo[3]);
                *reinterpret_cast<uint4*>(tb + s * 512 + (16 + r) * 16) = make_uint4(w_hi[0], w_hi[1], w_hi[2], w_hi[3]);
            }
            *reinterpret_cast<uint32_t*>(tb + 2048 + r * 4) = scw;
            *reinterpret_cast<uint16_t*>(tb + 2112 + r * 2) = d_u16;
        } else {
            const uint16_t d_u16 = ld_u16(p);
            const uint8_t* qs = p + 2, *ss = p + 66;
            uint32_t sc8 = 0u;
            for (int s = 0; s < 4; ++s) {
                uint32_t w_lo[4], w_hi[4];
                for (int ph = 0; ph < 2; ++ph) {
                    const int ib = s * 2 + ph;
                    const uint32_t aux = static_cast<uint32_t>(ld_u16(ss + ib * 4)) | (static_cast<uint32_t>(ld_u16(ss + ib * 4 + 2)) << 16);
                    sc8 |= ((aux >> 28) << (4 * ib));
                    uint8_t q[32];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t sk = (aux >> (7 * l)) & 127u;
                        const uint8_t sg = static_cast<uint8_t>(sk | ((static_cast<uint32_t>(__popc(sk)) & 1u) << 7));
                        const uint32_t g0 = __ldg(&iq::c_iq3xxs_grid[qs[ib * 8 + 2 * l + 0]]);
                        const uint32_t g1 = __ldg(&iq::c_iq3xxs_grid[qs[ib * 8 + 2 * l + 1]]);
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t m0 = (g0 >> (8 * j)) & 0xFFu, m1 = (g1 >> (8 * j)) & 0xFFu;
                            const uint8_t idx0 = (m0 == 62u) ? 7u : static_cast<uint8_t>((m0 - 4u) >> 3);
                            const uint8_t idx1 = (m1 == 62u) ? 7u : static_cast<uint8_t>((m1 - 4u) >> 3);
                            q[l * 8 + j]     = static_cast<uint8_t>(idx0 | ((sg & (1u << j)) ? 8u : 0u));
                            q[l * 8 + j + 4] = static_cast<uint8_t>(idx1 | ((sg & (1u << (j + 4))) ? 8u : 0u));
                        }
                    }
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p0 |= static_cast<uint32_t>(q[j +  0] | (q[j + 16] << 4)) << (8 * j);
                        p1 |= static_cast<uint32_t>(q[j +  4] | (q[j + 20] << 4)) << (8 * j);
                        p2 |= static_cast<uint32_t>(q[j +  8] | (q[j + 24] << 4)) << (8 * j);
                        p3 |= static_cast<uint32_t>(q[j + 12] | (q[j + 28] << 4)) << (8 * j);
                    }
                    w_lo[ph * 2 + 0] = p0; w_lo[ph * 2 + 1] = p1;
                    w_hi[ph * 2 + 0] = p2; w_hi[ph * 2 + 1] = p3;
                }
                *reinterpret_cast<uint4*>(tb + s * 512 + r * 16)        = make_uint4(w_lo[0], w_lo[1], w_lo[2], w_lo[3]);
                *reinterpret_cast<uint4*>(tb + s * 512 + (16 + r) * 16) = make_uint4(w_hi[0], w_hi[1], w_hi[2], w_hi[3]);
            }
            *reinterpret_cast<uint32_t*>(tb + 2048 + r * 4) = sc8;
            *reinterpret_cast<uint16_t*>(tb + 2112 + r * 2) = d_u16;
        }
    } else if constexpr (SRC_QT == 11) {
        // -> RP_T16_Q3K (1760 B/tile = 110 B/row)
        *reinterpret_cast<uint4*>(tb + r * 16)        = make_uint4(ld_u32_a2(p + 0), ld_u32_a2(p + 4), ld_u32_a2(p + 16), ld_u32_a2(p + 20));
        *reinterpret_cast<uint4*>(tb + (16 + r) * 16) = make_uint4(ld_u32_a2(p + 8), ld_u32_a2(p + 12), ld_u32_a2(p + 24), ld_u32_a2(p + 28));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qh = p + 32 + half * 32;
            *reinterpret_cast<uint4*>(tb + 512 + half * 512 + r * 16)        = make_uint4(ld_u32_a2(qh + 0), ld_u32_a2(qh + 4), ld_u32_a2(qh + 16), ld_u32_a2(qh + 20));
            *reinterpret_cast<uint4*>(tb + 512 + half * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(qh + 8), ld_u32_a2(qh + 12), ld_u32_a2(qh + 24), ld_u32_a2(qh + 28));
        }
        *reinterpret_cast<uint32_t*>(tb + 1536 + r * 4) = ld_u32_a2(p + 96);
        *reinterpret_cast<uint32_t*>(tb + 1600 + r * 4) = ld_u32_a2(p + 100);
        *reinterpret_cast<uint32_t*>(tb + 1664 + r * 4) = ld_u32_a2(p + 104);
        *reinterpret_cast<uint16_t*>(tb + 1728 + r * 2) = ld_u16(p + 108);
    } else if constexpr (SRC_QT == 10) {
        // -> RP_T16_Q2K (1344 B/tile = 84 B/row)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qh = p + 16 + half * 32;
            *reinterpret_cast<uint4*>(tb + half * 512 + r * 16)        = make_uint4(ld_u32_a2(qh + 0), ld_u32_a2(qh + 4), ld_u32_a2(qh + 16), ld_u32_a2(qh + 20));
            *reinterpret_cast<uint4*>(tb + half * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(qh + 8), ld_u32_a2(qh + 12), ld_u32_a2(qh + 24), ld_u32_a2(qh + 28));
        }
        *reinterpret_cast<uint2*>(tb + 1024 + r * 8)        = make_uint2(ld_u32_a2(p + 0), ld_u32_a2(p + 4));
        *reinterpret_cast<uint2*>(tb + 1024 + (16 + r) * 8) = make_uint2(ld_u32_a2(p + 8), ld_u32_a2(p + 12));
        *reinterpret_cast<uint32_t*>(tb + 1280 + r * 4)     = ld_u32_a2(p + 80);
    } else if constexpr (SRC_QT == 12) {
        // -> RP_T16_Q4K (2304 B/tile = 144 B/row)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t* qg = p + 16 + g * 32;
            *reinterpret_cast<uint4*>(tb + g * 512 + r * 16)        = make_uint4(ld_u32_a2(qg + 0), ld_u32_a2(qg + 4), ld_u32_a2(qg + 16), ld_u32_a2(qg + 20));
            *reinterpret_cast<uint4*>(tb + g * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(qg + 8), ld_u32_a2(qg + 12), ld_u32_a2(qg + 24), ld_u32_a2(qg + 28));
        }
        *reinterpret_cast<uint2*>(tb + 2048 + r * 8)        = make_uint2(ld_u32_a2(p + 0), ld_u32_a2(p + 4));
        *reinterpret_cast<uint2*>(tb + 2048 + (16 + r) * 8) = make_uint2(ld_u32_a2(p + 8), ld_u32_a2(p + 12));
    } else {
        // SRC_QT == 23 -> RP_T16_IQ4XS (2176 B/tile = 136 B/row)
        const uint8_t* qs = p + 8;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint8_t* ib0 = qs + (s * 2) * 16;
            const uint8_t* ib1 = qs + (s * 2 + 1) * 16;
            *reinterpret_cast<uint4*>(tb + s * 512 + r * 16)        = make_uint4(ld_u32_a2(ib0 + 0), ld_u32_a2(ib0 + 4), ld_u32_a2(ib1 + 0), ld_u32_a2(ib1 + 4));
            *reinterpret_cast<uint4*>(tb + s * 512 + (16 + r) * 16) = make_uint4(ld_u32_a2(ib0 + 8), ld_u32_a2(ib0 + 12), ld_u32_a2(ib1 + 8), ld_u32_a2(ib1 + 12));
        }
        *reinterpret_cast<uint32_t*>(tb + 2048 + r * 4) = ld_u32_a2(p + 4);
        *reinterpret_cast<uint32_t*>(tb + 2112 + r * 4) = ld_u32_a2(p + 0);
    }
}

template <typename DstT>
__device__ __forceinline__ void store_8_dst(DstT* y, const float (&v)[8], float fp8_scale) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) {
        uint16_t b[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) b[m] = __bfloat16_as_ushort(kq_f32_to_bf16(v[m]));
        if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(y) = make_uint4(
                static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16),
                static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16),
                static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16),
                static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16));
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) y[m] = __ushort_as_bfloat16(b[m]);
        }
    } else if constexpr (std::is_same<DstT, __half>::value) {
        uint16_t b[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) b[m] = __half_as_ushort(__float2half(v[m]));
        if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(y) = make_uint4(
                static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16),
                static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16),
                static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16),
                static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16));
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) y[m] = __ushort_as_half(b[m]);
        }
    } else if constexpr (std::is_same<DstT, float>::value) {
        if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
            *reinterpret_cast<float4*>(y + 0) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(y + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) y[m] = v[m];
        }
    } else {
        uint8_t b[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) b[m] = hip_f32_to_fp8_e4m3fn(v[m] * fp8_scale);
        if ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u) {
            *reinterpret_cast<uint2*>(y) = make_uint2(
                static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24),
                static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24));
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) y[m] = b[m];
        }
    }
}

// Raw-buffer streaming weight load helpers (gfx11 aux=6 SLC|DLC, gfx12 aux=1 TH_LOAD_NT -> zero L2/MALL pollution!).
__device__ __forceinline__ strata::kernels::rawbuf::rb_rsrc_t t16_dp4a_make_rsrc(
    const uint8_t* tile_base, int total_bytes) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    const uint64_t base = reinterpret_cast<uint64_t>(tile_base);
    return strata::kernels::rawbuf::rb_rsrc_t{
        __builtin_amdgcn_readfirstlane(static_cast<int>(base & 0xFFFFFFFFu)),
        __builtin_amdgcn_readfirstlane(static_cast<int>((base >> 32) & 0xFFFFu)),
        __builtin_amdgcn_readfirstlane(total_bytes),
        static_cast<int>(strata::kernels::rawbuf::kGfx11Word3)
    };
#else
    (void)tile_base; (void)total_bytes;
    return strata::kernels::rawbuf::rb_rsrc_t{0, 0, 0, 0};
#endif
}

__device__ __forceinline__ uint4 t16_dp4a_ld_v4(
    const uint8_t* tp, int voff, const strata::kernels::rawbuf::rb_rsrc_t& rsrc, int soff) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    (void)tp;
    constexpr int kAux = GLIMMER_HIP_IS_GFX12 ? 1 : 6;
    const auto v = strata::kernels::rawbuf::strata_rb_load_v4i32(rsrc, voff, soff, kAux);
    return make_uint4(static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]),
                      static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3]));
#else
    (void)rsrc; (void)soff;
    return *reinterpret_cast<const uint4*>(tp + voff);
#endif
}

__device__ __forceinline__ uint2 t16_dp4a_ld_v2(
    const uint8_t* tp, int voff, const strata::kernels::rawbuf::rb_rsrc_t& rsrc, int soff) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    (void)tp;
    constexpr int kAux = GLIMMER_HIP_IS_GFX12 ? 1 : 6;
    const auto v = strata::kernels::rawbuf::strata_rb_load_v2i32(rsrc, voff, soff, kAux);
    return make_uint2(static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]));
#else
    (void)rsrc; (void)soff;
    return *reinterpret_cast<const uint2*>(tp + voff);
#endif
}

__device__ __forceinline__ uint32_t t16_dp4a_ld_u32(
    const uint8_t* tp, int voff, const strata::kernels::rawbuf::rb_rsrc_t& rsrc, int soff) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    (void)tp;
    constexpr int kAux = GLIMMER_HIP_IS_GFX12 ? 1 : 6;
    return static_cast<uint32_t>(strata::kernels::rawbuf::strata_rb_load_i32(rsrc, voff, soff, kAux));
#else
    (void)rsrc; (void)soff;
    return pdl::ld_cs_u32(tp + voff);
#endif
}

// 2D 16-row-CTA tiled dequantizer for all 8 RP_T16_* formats (54..61), supporting arbitrary (row0, n_rows) slices.
// On aligned 16-row tiles (USE_LDS=true, 100% of prefill), cooperatively stages the <=2.25 KiB tile into LDS
// via streaming non-temporal buffer_load_b128 (zero L2/MALL pollution -> keeps X/act_bf16/panel hot for pf_gemm!).
template <int QT, typename DstT, bool USE_LDS = false>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_t16(const uint8_t* __restrict__ src, DstT* __restrict__ dst,
                 int row0, int n_rows, int nsb,
                 float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int sb = USE_LDS
        ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
        : static_cast<int>(blockIdx.x);
    if (sb >= nsb || sb < 0) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_tile0 = (USE_LDS
        ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y))
        : static_cast<int>(blockIdx.y)) * 16;
    const int r_base  = r_tile0 + warp * 4;
    constexpr size_t kTB =
        (QT == 54) ? 1248u : (QT == 55) ? 1696u : (QT == 56 || QT == 57) ? 2144u :
        (QT == 58) ? 1760u : (QT == 59) ? 1344u : (QT == 60) ? 2304u : 2176u;
    constexpr int kLdsBytes = USE_LDS ? static_cast<int>(kTB) : 16;
    __shared__ alignas(16) uint8_t s_tile[kLdsBytes];

    if constexpr (USE_LDS) {
        if (r_tile0 >= n_rows) return;
        const int t16_blk = (row0 + r_tile0) >> 4;
        const uint8_t* tile_ptr = src + (static_cast<size_t>(t16_blk) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * kTB;
        const auto rsrc = t16_dp4a_make_rsrc(tile_ptr, static_cast<int>(kTB));
        #pragma unroll
        for (int off = tid * 16; off < static_cast<int>(kTB); off += 128 * 16) {
            *reinterpret_cast<uint4*>(s_tile + off) = t16_dp4a_ld_v4(tile_ptr, off, rsrc, 0);
        }
        __syncthreads();
    }

    for (int ri = 0; ri < 4; ++ri) {
        const int r_out = r_base + ri;
        if (r_out >= n_rows) break;
        const int64_t sb_idx = static_cast<int64_t>(r_out) * static_cast<int64_t>(nsb) + static_cast<int64_t>(sb);
        const int g_row = row0 + r_out;
        const int t16   = g_row >> 4;
        const int lr    = USE_LDS ? (warp * 4 + ri) : (g_row & 15);
        const uint8_t* g_tp = USE_LDS ? nullptr
            : (src + (static_cast<size_t>(t16) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * kTB);
        auto ld8 = [&](int off) -> uint8_t {
            if constexpr (USE_LDS) return s_tile[off];
            else                   return __ldg(g_tp + off);
        };
        auto ld16 = [&](int off) -> uint16_t {
            if constexpr (USE_LDS) return *reinterpret_cast<const uint16_t*>(s_tile + off);
            else                   return __ldg(reinterpret_cast<const uint16_t*>(g_tp + off));
        };
        auto ld32 = [&](int off) -> uint32_t {
            if constexpr (USE_LDS) return *reinterpret_cast<const uint32_t*>(s_tile + off);
            else                   return __ldg(reinterpret_cast<const uint32_t*>(g_tp + off));
        };
        auto ldu2 = [&](int off) -> uint2 {
            if constexpr (USE_LDS) return *reinterpret_cast<const uint2*>(s_tile + off);
            else                   return __ldg(reinterpret_cast<const uint2*>(g_tp + off));
        };
        auto ldf16 = [&](int off) -> float {
            return __half2float(__ushort_as_half(ld16(off)));
        };

        DstT* y_sb = dst + sb_idx * 256;
        float out8[8];

        if constexpr (QT == 54) {
            const int ib = lane >> 2, l = lane & 3, half = ib >> 2, k = ib & 3;
            const float d = ldf16(1216 + lr * 2) * 0.125f;
            const uint8_t scb = ld8(1088 + half * 64 + lr * 4 + k);
            const float dl = d * static_cast<float>(2 * ((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)) + 1);
            const uint32_t dmask = ld32(1024 + lr * 4);
            const bool neg = ((dmask >> (ib * 4 + l)) & 1u) != 0u;
            const uint32_t pk = ld32(half * 512 + ((l & 1) * 16 + lr) * 16 + k * 4);
            const uint16_t b16 = static_cast<uint16_t>((l >= 2) ? (pk >> 16) : (pk & 0xFFFFu));
            const int w0 = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(b16 & 0xFFu), neg);
            const int w1 = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(b16 >> 8), neg);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                out8[m]     = dl * static_cast<float>(static_cast<int8_t>((w0 >> (8 * m)) & 0xFF));
                out8[m + 4] = dl * static_cast<float>(static_cast<int8_t>((w1 >> (8 * m)) & 0xFF));
            }
            store_8_dst<DstT>(y_sb + (ib << 5) + (l << 3), out8, fp8_scale);
        } else if constexpr (QT == 55) {
            const int ib = lane >> 2, l = lane & 3, half = ib >> 2, k = ib & 3;
            const float d = ldf16(1664 + lr * 2);
            const uint8_t scb = ld8(1536 + half * 64 + lr * 4 + k);
            const float dl = d * (0.125f + 0.25f * static_cast<float>((l >= 2) ? (scb >> 4) : (scb & 0x0Fu)));
            const int hrow = (half * 16 + lr) * 16;
            const int wi0 = k * 3 + 0, wi1 = k * 3 + 1, wi2 = k * 3 + 2;
            auto ld_w = [&](int wi) -> uint32_t {
                return ld32((wi >> 2) * 512 + hrow + (wi & 3) * 4);
            };
            int w0, w1;
            if (l < 3) {
                const uint32_t u = ld_w(k * 3 + l);
                w0 = hip_dev::rp_q3_unpack4(u & 0x07070707u);
                w1 = hip_dev::rp_q3_unpack4((u >> 3) & 0x07070707u);
            } else {
                const uint32_t u0 = ld_w(wi0), u1 = ld_w(wi1), u2 = ld_w(wi2);
                w0 = hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u));
                w1 = hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u));
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                out8[m]     = dl * static_cast<float>(static_cast<int8_t>((w0 >> (8 * m)) & 0xFF));
                out8[m + 4] = dl * static_cast<float>(static_cast<int8_t>((w1 >> (8 * m)) & 0xFF));
            }
            store_8_dst<DstT>(y_sb + (ib << 5) + (l << 3), out8, fp8_scale);
        } else if constexpr (QT == 56 || QT == 57 || QT == 61) {
            const int ib = lane >> 2, l = lane & 3, hi_nib = l >> 1, sub8 = l & 1;
            const int s = ib >> 1, ph = ib & 1;
            const uint2 qv = ldu2(s * 512 + (sub8 * 16 + lr) * 16 + ph * 8);
            if constexpr (QT == 56) {
                const float d = ldf16(2112 + lr * 2);
                const uint32_t sc8 = ld32(2048 + lr * 4);
                const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
                const uint32_t n0 = (qv.x >> (hi_nib * 4)) & 0x0F0F0F0Fu;
                const uint32_t n1 = (qv.y >> (hi_nib * 4)) & 0x0F0F0F0Fu;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    out8[m]     = dl * static_cast<float>(2 * static_cast<int>((n0 >> (8 * m)) & 0xFu) - 15);
                    out8[m + 4] = dl * static_cast<float>(2 * static_cast<int>((n1 >> (8 * m)) & 0xFu) - 15);
                }
            } else if constexpr (QT == 57) {
                const float d = ldf16(2112 + lr * 2);
                const uint32_t sc8 = ld32(2048 + lr * 4);
                const float dl = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
                const int2 v0 = hip_dev::iq3xxs_lut16(qv.x);
                const int2 v1 = hip_dev::iq3xxs_lut16(qv.y);
                const int w0 = hi_nib ? v0.y : v0.x, w1 = hi_nib ? v1.y : v1.x;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    out8[m]     = dl * static_cast<float>(static_cast<int8_t>((w0 >> (8 * m)) & 0xFF));
                    out8[m + 4] = dl * static_cast<float>(static_cast<int8_t>((w1 >> (8 * m)) & 0xFF));
                }
            } else {
                const uint32_t sl = ld32(2048 + lr * 4);
                const uint32_t h0 = ld32(2112 + lr * 4);
                const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
                const uint32_t sh = h0 >> 16;
                const int ls = static_cast<int>(((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
                const float scale = d * static_cast<float>(ls - 32);
                const int2 v0 = hip_dev::iq4_lut16(qv.x);
                const int2 v1 = hip_dev::iq4_lut16(qv.y);
                const int w0 = hi_nib ? v0.y : v0.x, w1 = hi_nib ? v1.y : v1.x;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    out8[m]     = scale * static_cast<float>(static_cast<int8_t>((w0 >> (8 * m)) & 0xFF));
                    out8[m + 4] = scale * static_cast<float>(static_cast<int8_t>((w1 >> (8 * m)) & 0xFF));
                }
            }
            store_8_dst<DstT>(y_sb + (ib << 5) + (hi_nib << 4) + (sub8 << 3), out8, fp8_scale);
        } else if constexpr (QT == 58) {
            const int n    = lane >> 4;
            const int s    = (lane >> 2) & 3;
            const int hf   = (lane >> 1) & 1;
            const int sub8 = lane & 1;
            const float d = ldf16(1728 + lr * 2);
            const uint32_t scw0 = ld32(1536 + lr * 4);
            const uint32_t scw1 = ld32(1600 + lr * 4);
            const uint32_t scwh = ld32(1664 + lr * 4);
            const int t = 8 * n + 2 * s + hf;
            const uint32_t sw_lo = ((t & 7) < 4) ? scw0 : scw1;
            const uint8_t sb_lo = static_cast<uint8_t>((sw_lo >> (8 * (t & 3))) & 0xFFu);
            const uint8_t sb_hi = static_cast<uint8_t>((scwh >> (8 * (t & 3))) & 0xFFu);
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            const uint2 hm2 = ldu2((sub8 * 16 + lr) * 16 + hf * 8);
            const uint2 q2  = ldu2(512 + n * 512 + (sub8 * 16 + lr) * 16 + hf * 8);
            const int hbit = 4 * n + s;
            const int qsh  = 2 * s;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int lo0 = static_cast<int>(((q2.x >> (8 * m)) >> qsh) & 3u);
                const int hb0 = static_cast<int>(((hm2.x >> (8 * m)) >> hbit) & 1u);
                const int lo1 = static_cast<int>(((q2.y >> (8 * m)) >> qsh) & 3u);
                const int hb1 = static_cast<int>(((hm2.y >> (8 * m)) >> hbit) & 1u);
                out8[m]     = d * static_cast<float>(sc * (hb0 ? lo0 : (lo0 - 4)));
                out8[m + 4] = d * static_cast<float>(sc * (hb1 ? lo1 : (lo1 - 4)));
            }
            store_8_dst<DstT>(y_sb + lane * 8, out8, fp8_scale);
        } else if constexpr (QT == 59) {
            const int ib32 = lane >> 2, l = lane & 3, n = ib32 >> 2, shift = (ib32 & 3) * 2;
            const int hf = l >> 1, sub8 = l & 1;
            const uint32_t dm_u = ld32(1280 + lr * 4);
            const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
            const int sc_idx = 2 * ib32 + hf;
            const uint8_t scb = ld8(1024 + ((sc_idx >> 3) * 16 + lr) * 8 + (sc_idx & 7));
            const float dl = d * static_cast<float>(scb & 0xFu);
            const float ml = dmin * static_cast<float>(scb >> 4);
            const uint2 qv = ldu2(n * 512 + (sub8 * 16 + lr) * 16 + hf * 8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint8_t q0 = static_cast<uint8_t>(((qv.x >> (8 * m)) >> shift) & 3u);
                const uint8_t q1 = static_cast<uint8_t>(((qv.y >> (8 * m)) >> shift) & 3u);
                out8[m]     = fmaf(dl, static_cast<float>(q0), -ml);
                out8[m + 4] = fmaf(dl, static_cast<float>(q1), -ml);
            }
            store_8_dst<DstT>(y_sb + (ib32 << 5) + (l << 3), out8, fp8_scale);
        } else {
            const int g      = lane >> 3;
            const int hi_nib = (lane >> 2) & 1;
            const int hf     = (lane >> 1) & 1;
            const int sub8   = lane & 1;
            const uint2 hlo = ldu2(2048 + lr * 8);
            const uint2 hhi = ldu2(2048 + (16 + lr) * 8);
            const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hlo.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hlo.x >> 16)));
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const bool g_hi = (g >= 2);
            const uint32_t a0 = hlo.y >> sh, a1 = hhi.x >> sh, a2 = hhi.y >> sh;
            const uint32_t scp = g_hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
            const uint32_t mnp = g_hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
            const float dl = d    * static_cast<float>(hi_nib ? ((scp >> 8) & 0xFFu) : (scp & 0xFFu));
            const float ml = dmin * static_cast<float>(hi_nib ? ((mnp >> 8) & 0xFFu) : (mnp & 0xFFu));
            const uint2 qv = ldu2(g * 512 + (sub8 * 16 + lr) * 16 + hf * 8);
            const int nsh = hi_nib * 4;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t q0 = ((qv.x >> (8 * m)) >> nsh) & 15u;
                const uint32_t q1 = ((qv.y >> (8 * m)) >> nsh) & 15u;
                out8[m]     = fmaf(dl, static_cast<float>(q0), -ml);
                out8[m + 4] = fmaf(dl, static_cast<float>(q1), -ml);
            }
            store_8_dst<DstT>(y_sb + lane * 8, out8, fp8_scale);
        }
    }
}

template <typename DstT>
bool launch_dequant_rp_t16(int qtype, const uint8_t* W, DstT* dst,
                           int row0, int n_rows, int K, cudaStream_t stream,
                           float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    if ((K & 255) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
    const int nsb = K >> 8;
    const dim3 blocks(static_cast<unsigned>(nsb), static_cast<unsigned>((n_rows + 15) / 16));
    const bool aligned_tiles = ((row0 & 15) == 0) && ((n_rows & 15) == 0);
    if (aligned_tiles) {
        switch (qtype) {
            case 54: k_dequant_rp_t16<54, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 55: k_dequant_rp_t16<55, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 56: k_dequant_rp_t16<56, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 57: k_dequant_rp_t16<57, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 58: k_dequant_rp_t16<58, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 59: k_dequant_rp_t16<59, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 60: k_dequant_rp_t16<60, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 61: k_dequant_rp_t16<61, DstT, true><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            default: return false;
        }
    } else {
        switch (qtype) {
            case 54: k_dequant_rp_t16<54, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 55: k_dequant_rp_t16<55, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 56: k_dequant_rp_t16<56, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 57: k_dequant_rp_t16<57, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 58: k_dequant_rp_t16<58, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 59: k_dequant_rp_t16<59, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 60: k_dequant_rp_t16<60, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            case 61: k_dequant_rp_t16<61, DstT, false><<<blocks, 128, 0, stream>>>(W, dst, row0, n_rows, nsb, fp8_scale, dst_scale_out); break;
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

// Phase 1 lossless 0-B-delta Q8_0 (8) -> RP_Q8_T16 (62) 16-row tile repacker (544 B / (16 rows x 32 elems)).
// Tile layout per [t16 = row >> 4, b = 0..nb32-1]:
//   [0..511]   32 lanes x 16 B:
//              hi=0 (lane=l16):    qs[0..7] (u32[0..1]) & qs[16..23] (u32[2..3]) for row (t16*16 + l16)
//              hi=1 (lane=16+l16): qs[8..15] (u32[0..1]) & qs[24..31] (u32[2..3]) for row (t16*16 + l16)
//   [512..543] 16 x fp16 d (row 0..15)
__global__ void __launch_bounds__(256)
k_repack_q8_0_to_t16(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nb32, int n_tiles) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    const int64_t total_jobs = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(nb32) * 16LL;
    if (idx >= total_jobs) return;
    const int r = static_cast<int>(idx & 15LL);
    const int64_t tb_idx = idx >> 4;
    const int t16 = static_cast<int>(tb_idx / nb32);
    const int b   = static_cast<int>(tb_idx - static_cast<int64_t>(t16) * nb32);
    const int row = (t16 << 4) + r;
    const uint8_t* sp = src + (static_cast<size_t>(row) * static_cast<size_t>(nb32) + static_cast<size_t>(b)) * 34u;
    uint8_t* tp = dst + (static_cast<size_t>(t16) * static_cast<size_t>(nb32) + static_cast<size_t>(b)) * 544u;
    const uint16_t d_u16 = ld_u16(sp);
    const uint32_t q0 = ld_u32_a2(sp + 2u);
    const uint32_t q1 = ld_u32_a2(sp + 6u);
    const uint32_t q2 = ld_u32_a2(sp + 10u);
    const uint32_t q3 = ld_u32_a2(sp + 14u);
    const uint32_t q4 = ld_u32_a2(sp + 18u);
    const uint32_t q5 = ld_u32_a2(sp + 22u);
    const uint32_t q6 = ld_u32_a2(sp + 26u);
    const uint32_t q7 = ld_u32_a2(sp + 30u);
    *reinterpret_cast<uint4*>(tp + r * 16)         = make_uint4(q0, q1, q4, q5);
    *reinterpret_cast<uint4*>(tp + (16 + r) * 16)  = make_uint4(q2, q3, q6, q7);
    *reinterpret_cast<uint16_t*>(tp + 512 + r * 2) = d_u16;
}

// 2D tiled dequantizer for RP_Q8_T16 (62), supporting arbitrary (row0, n_rows) slices.
template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_rp_q8_t16(const uint8_t* __restrict__ src, DstT* __restrict__ dst,
                    int row0, int n_rows, int nb32,
                    float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    const int64_t total_blks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nb32);
    if (blk_idx >= total_blks) return;
    const int r_out = static_cast<int>(blk_idx / nb32);
    const int b     = static_cast<int>(blk_idx - static_cast<int64_t>(r_out) * nb32);
    const int g_row = row0 + r_out;
    const int t16   = g_row >> 4;
    const int l16   = g_row & 15;
    const uint8_t* tp = src + (static_cast<size_t>(t16) * static_cast<size_t>(nb32) + static_cast<size_t>(b)) * 544u;
    const float d = ld_f16_f32(tp + 512 + l16 * 2);
    const int hi = (j >= 8) ? 1 : 0;
    const int jj = j & 7;
    const uint8_t* q_lane = tp + (hi * 16 + l16) * 16;
    const int8_t v0 = static_cast<int8_t>(__ldg(q_lane + jj));
    const int8_t v1 = static_cast<int8_t>(__ldg(q_lane + 8 + jj));
    DstT* y = dst + blk_idx * 32;
    y[j]      = cvt_f32_dst<DstT>(d * static_cast<float>(v0), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * static_cast<float>(v1), fp8_scale);
}

// Direct Q8_1 DP4A GEMV for RP_Q8_T16 (62): 16-byte aligned uint4 loads (zero 2-byte split loads!).
template <int NC, int NW_K, bool SWIGLU_UP>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_gemv_rp_q8_t16_ksplit(const uint8_t* __restrict__ W, const Q81Block* __restrict__ X,
                        float* __restrict__ Y, int T, int N, int K) {
    pdl::wait();
    pdl::trigger();
    const int row     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    if (row >= N) return;
    const int nb32 = K >> 5;
    const int t16  = row >> 4;
    const int l16  = row & 15;
    const int bl   = lane >> 1;
    const int hf   = lane & 1;
    const int src_lane = bl << 1;
    const uint8_t* tile_base = W + static_cast<size_t>(t16) * static_cast<size_t>(nb32) * 544u;

    float acc[NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    #pragma unroll 2
    for (int b0 = 0; b0 < nb32; b0 += NW_K * 16) {
        const int b = b0 + warp_id * 16 + bl;
        const bool ok = (b < nb32);
        const uint8_t* tp = tile_base + static_cast<size_t>(ok ? b : 0) * 544u;
        const float d_src = (ok && hf == 0) ? pdl::ld_cs_f16_f32(tp + 512 + l16 * 2) : 0.0f;
        const float dw = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
        if (ok) {
            const uint4 qv = *reinterpret_cast<const uint4*>(tp + (hf * 16 + l16) * 16);
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const Q81Block* xb = X + static_cast<size_t>(j) * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs);
                    const int o = hf * 2;
                    int p_lo = GLIMMER_DP4A(static_cast<int>(qv.x), pdl::ld_act(qa + o + 0), 0);
                    p_lo     = GLIMMER_DP4A(static_cast<int>(qv.y), pdl::ld_act(qa + o + 1), p_lo);
                    int p_hi = GLIMMER_DP4A(static_cast<int>(qv.z), pdl::ld_act(qa + o + 4), 0);
                    p_hi     = GLIMMER_DP4A(static_cast<int>(qv.w), pdl::ld_act(qa + o + 5), p_hi);
                    const int peer = __shfl_xor_sync(0xFFFFFFFFu, (hf == 0) ? p_hi : p_lo, 1);
                    const int isum = ((hf == 0) ? p_lo : p_hi) + peer;
                    acc[j] = fmaf(q81_i32_to_f32(isum), dw * da, acc[j]);
                }
            }
        }
    }

    __shared__ float s_part[NW_K][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[j]);
            if (lane == 0) s_part[warp_id][j] = s;
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW_K; ++w) tot += s_part[w][lane];
        const int64_t idx = static_cast<int64_t>(lane) * N + row;
        if constexpr (SWIGLU_UP) {
            const float g = pdl::ld_act(Y + idx);
            Y[idx] = (g / (1.0f + expf(-g))) * tot;
        } else {
            Y[idx] = tot;
        }
    }
}

template <int NC, int WPB, bool SWIGLU_UP>
__global__ void __launch_bounds__(WPB * 32, 4)
k_gemv_rp_q8_t16(const uint8_t* __restrict__ W, const Q81Block* __restrict__ X,
                 float* __restrict__ Y, int T, int N, int K) {
    pdl::wait();
    pdl::trigger();
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= N) return;
    const int nb32 = K >> 5;
    const int t16  = row >> 4;
    const int l16  = row & 15;
    const int bl   = lane >> 1;
    const int hf   = lane & 1;
    const int src_lane = bl << 1;
    const uint8_t* tile_base = W + static_cast<size_t>(t16) * static_cast<size_t>(nb32) * 544u;

    float acc[NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    #pragma unroll 2
    for (int b0 = 0; b0 < nb32; b0 += 16) {
        const int b = b0 + bl;
        const bool ok = (b < nb32);
        const uint8_t* tp = tile_base + static_cast<size_t>(ok ? b : 0) * 544u;
        const float d_src = (ok && hf == 0) ? pdl::ld_cs_f16_f32(tp + 512 + l16 * 2) : 0.0f;
        const float dw = __shfl_sync(0xFFFFFFFFu, d_src, src_lane);
        if (ok) {
            const uint4 qv = *reinterpret_cast<const uint4*>(tp + (hf * 16 + l16) * 16);
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < T) {
                    const Q81Block* xb = X + static_cast<size_t>(j) * nb32 + b;
                    const float da = __low2float(pdl::ld_act(&xb->ds));
                    const int* qa = reinterpret_cast<const int*>(xb->qs);
                    const int o = hf * 2;
                    int p_lo = GLIMMER_DP4A(static_cast<int>(qv.x), pdl::ld_act(qa + o + 0), 0);
                    p_lo     = GLIMMER_DP4A(static_cast<int>(qv.y), pdl::ld_act(qa + o + 1), p_lo);
                    int p_hi = GLIMMER_DP4A(static_cast<int>(qv.z), pdl::ld_act(qa + o + 4), 0);
                    p_hi     = GLIMMER_DP4A(static_cast<int>(qv.w), pdl::ld_act(qa + o + 5), p_hi);
                    const int peer = __shfl_xor_sync(0xFFFFFFFFu, (hf == 0) ? p_hi : p_lo, 1);
                    const int isum = ((hf == 0) ? p_lo : p_hi) + peer;
                    acc[j] = fmaf(q81_i32_to_f32(isum), dw * da, acc[j]);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < T) {
            const float s = kq_warp_sum(acc[j]);
            if (lane == 0) {
                const int64_t idx = static_cast<int64_t>(j) * N + row;
                if constexpr (SWIGLU_UP) {
                    const float g = pdl::ld_act(Y + idx);
                    Y[idx] = (g / (1.0f + expf(-g))) * s;
                } else {
                    Y[idx] = s;
                }
            }
        }
    }
}

template <bool SWIGLU_UP>
void launch_glimmer_gemv_rp_q8_t16(const uint8_t* W, const Q81Block* X, float* Y,
                                   int T, int N, int K, cudaStream_t stream,
                                   int force_ksplit = -1) {
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const Q81Block* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        const int mode = (force_ksplit >= 0) ? force_ksplit
                       : ((N <= 512 && K >= 1024) ? 8 : ((N <= 1024 && K >= 1024) ? 4 : 0));
        if (mode == 8) {
            if (tc == 1) pdl::launch(k_gemv_rp_q8_t16_ksplit<1, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, 1, N, K);
            else         pdl::launch(k_gemv_rp_q8_t16_ksplit<3, 8, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(256), 0, stream, W, xt, yt, tc, N, K);
        } else if (mode == 4) {
            if (tc == 1) pdl::launch(k_gemv_rp_q8_t16_ksplit<1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
            else         pdl::launch(k_gemv_rp_q8_t16_ksplit<3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
        } else {
            if (tc == 1) pdl::launch(k_gemv_rp_q8_t16<1, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, W, xt, yt, 1, N, K);
            else         pdl::launch(k_gemv_rp_q8_t16<3, 4, SWIGLU_UP>, dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, W, xt, yt, tc, N, K);
        }
    }
}

// ============================================================================
// Phase 2B: 100%-Coalesced Tile-Per-Warp T=1..3 DP4A GEMV Suite for RP_T16_* (54..61)
// Each warp processes ALL 16 rows of 1 tile (l16=lane&15, hi=lane>>4), reading 512 B/slab
// contiguously via 16B buffer_load_b128 (gfx11/12 streaming hint) or uint4 (gfx1031), 0 spills!
// ============================================================================
__device__ __forceinline__ uint32_t t16_dp4a_x16(uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        0, static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, 16);
#endif
}

template <int QT>
__host__ __device__ constexpr int t16_dp4a_tile_bytes() {
    return (QT == 54) ? 1248 : (QT == 55) ? 1696 : (QT == 56 || QT == 57) ? 2144 :
           (QT == 58) ? 1760 : (QT == 59) ? 1344 : (QT == 60) ? 2304 : 2176;
}

template <int QT>
__host__ __device__ constexpr int t16_dp4a_stripes() {
    return 4;
}

template <int QT>
__host__ __device__ constexpr int t16_dp4a_sb_stride() {
    return (QT == 58) ? 2 : 4;
}

template <int QT>
__host__ __device__ constexpr int t16_dp4a_acc_n() {
    return 4;
}

// 0-ULP bit-exact coalesced burst-load DP4A superblock evaluator for all 8 RP_T16_* formats (54..61).
// All 8 formats use 4 warps/tile and 4 accumulators/lane (for Q3_K 58, warp=h*2+q3_half splits the two
// 128-elem halves across warps 2h and 2h+1, doubling waves and halving VGPRs with 0-ULP HEAD parity).
template <int QT>
__device__ __forceinline__ void t16_dp4a_eval_sb_exact(
    const uint8_t* tile_base, const strata::kernels::rawbuf::rb_rsrc_t& rsrc,
    int ch, const Q81Block* xq, int lane, int l16, int hi, int q3_half,
    float (&acc)[4]) {
    (void)q3_half;
    constexpr int kTB = t16_dp4a_tile_bytes<QT>();
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    const int soff = __builtin_amdgcn_readfirstlane(ch * kTB);
#else
    const int soff = ch * kTB;
#endif
    const uint8_t* tp = tile_base + static_cast<size_t>(soff);
    const int voff16 = lane * 16;
    const int voff4  = l16 * 4;
    const int x_half_off = hi ? 8 : 0;

    if constexpr (QT == 56 || QT == 57 || QT == 61) {
        const uint4 q0 = t16_dp4a_ld_v4(tp, 0    + voff16, rsrc, soff);
        const uint4 q1 = t16_dp4a_ld_v4(tp, 512  + voff16, rsrc, soff);
        const uint4 q2 = t16_dp4a_ld_v4(tp, 1024 + voff16, rsrc, soff);
        const uint4 q3 = t16_dp4a_ld_v4(tp, 1536 + voff16, rsrc, soff);
        const uint32_t sc_l = t16_dp4a_ld_u32(tp, 2048 + voff4, rsrc, soff);
        float d = 0.0f;
        uint32_t sc_h = 0u;
        if constexpr (QT == 61) {
            const uint32_t dsh = t16_dp4a_ld_u32(tp, 2112 + voff4, rsrc, soff);
            d = __half2float(__ushort_as_half(static_cast<uint16_t>(dsh & 0xFFFFu)));
            sc_h = dsh >> 16;
        } else {
            const uint32_t dw = t16_dp4a_ld_u32(tp, 2112 + (l16 & ~1) * 2, rsrc, soff);
            d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        }
        auto eval_s = [&](uint4 qv, int s) {
            const int ib0 = s * 2, ib1 = s * 2 + 1;
            const int ib_my = ib0 + hi;
            float dl_my;
            if constexpr (QT == 56) {
                dl_my = d * static_cast<float>(1 + 2 * static_cast<int>((sc_l >> (4 * ib_my)) & 0x0Fu));
            } else if constexpr (QT == 57) {
                dl_my = d * (0.5f + static_cast<float>((sc_l >> (4 * ib_my)) & 0x0Fu));
            } else {
                dl_my = d * static_cast<float>(static_cast<int>(((sc_l >> (4 * ib_my)) & 0x0Fu) | (((sc_h >> (2 * ib_my)) & 3u) << 4)) - 32);
            }
            auto unpack_pair = [&](uint32_t u0, uint32_t u1, int& lo0, int& lo1, int& hi0, int& hi1) {
                if constexpr (QT == 56) {
                    lo0 = static_cast<int>((((u0 << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                    lo1 = static_cast<int>((((u1 << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                    hi0 = static_cast<int>((((u0 >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                    hi1 = static_cast<int>((((u1 >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
                } else if constexpr (QT == 57) {
                    const int2 v0 = hip_dev::iq3xxs_lut16(u0), v1 = hip_dev::iq3xxs_lut16(u1);
                    lo0 = v0.x; hi0 = v0.y; lo1 = v1.x; hi1 = v1.y;
                } else {
                    const int2 v0 = hip_dev::iq4_lut16(u0), v1 = hip_dev::iq4_lut16(u1);
                    lo0 = v0.x; hi0 = v0.y; lo1 = v1.x; hi1 = v1.y;
                }
            };
            int a_l0, a_l1, a_h0, a_h1, b_l0, b_l1, b_h0, b_h1;
            unpack_pair(qv.x, qv.y, a_l0, a_l1, a_h0, a_h1);
            unpack_pair(qv.z, qv.w, b_l0, b_l1, b_h0, b_h1);
            const Q81Block& xb0 = xq[ch * 8 + ib0];
            const int* x32_0 = reinterpret_cast<const int*>(xb0.qs + x_half_off);
            int p0 = GLIMMER_DP4A(a_l0, pdl::ld_act(x32_0 + 0), 0);
            p0     = GLIMMER_DP4A(a_l1, pdl::ld_act(x32_0 + 1), p0);
            p0     = GLIMMER_DP4A(a_h0, pdl::ld_act(x32_0 + 4), p0);
            p0     = GLIMMER_DP4A(a_h1, pdl::ld_act(x32_0 + 5), p0);

            const Q81Block& xb1 = xq[ch * 8 + ib1];
            const int* x32_1 = reinterpret_cast<const int*>(xb1.qs + x_half_off);
            int p1 = GLIMMER_DP4A(b_l0, pdl::ld_act(x32_1 + 0), 0);
            p1     = GLIMMER_DP4A(b_l1, pdl::ld_act(x32_1 + 1), p1);
            p1     = GLIMMER_DP4A(b_h0, pdl::ld_act(x32_1 + 4), p1);
            p1     = GLIMMER_DP4A(b_h1, pdl::ld_act(x32_1 + 5), p1);

            const int p_peer = static_cast<int>(t16_dp4a_x16(static_cast<uint32_t>(hi ? p0 : p1)));
            const int isum = (hi ? p1 : p0) + p_peer;
            const float dx_my = __low2float(pdl::ld_act(&(hi ? xb1 : xb0).ds));
            acc[s] = fmaf(dl_my * dx_my, q81_i32_to_f32(isum), acc[s]);
        };
        eval_s(q0, 0); eval_s(q1, 1); eval_s(q2, 2); eval_s(q3, 3);
    } else if constexpr (QT == 58) {
        const uint4 hm   = t16_dp4a_ld_v4(tp, 0 + voff16, rsrc, soff);
        const uint4 qh   = t16_dp4a_ld_v4(tp, (q3_half ? 1024 : 512) + voff16, rsrc, soff);
        const uint32_t scw0 = t16_dp4a_ld_u32(tp, 1536 + voff4, rsrc, soff);
        const uint32_t scw1 = t16_dp4a_ld_u32(tp, 1600 + voff4, rsrc, soff);
        const uint32_t scwh = t16_dp4a_ld_u32(tp, 1664 + voff4, rsrc, soff);
        const uint32_t dw   = t16_dp4a_ld_u32(tp, 1728 + (l16 & ~1) * 2, rsrc, soff);
        const float d_all = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        const uint32_t sw_a = q3_half
            ? (((scw0 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 4) & 0x03030303u) << 4))
            : ((scw0 & 0x0F0F0F0Fu) | (((scwh >> 0) & 0x03030303u) << 4));
        const uint32_t sw_b = q3_half
            ? (((scw1 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 6) & 0x03030303u) << 4))
            : ((scw1 & 0x0F0F0F0Fu) | (((scwh >> 2) & 0x03030303u) << 4));
        auto q3_sub = [](uint32_t qw, int sh, uint32_t hmw, int bit) -> int {
            return static_cast<int>(((qw >> sh) & 0x03030303u) | ((((~hmw) >> bit) & 0x01010101u) * 0xFCu));
        };
        auto step_k = [&](int k, uint32_t sw) {
            const int ib = q3_half * 4 + k, sh = k * 2, bit = ib;
            const int s0 = static_cast<int>((sw >> (16 * (k & 1))) & 0xFFu) - 32;
            const int s1 = static_cast<int>((sw >> (16 * (k & 1) + 8)) & 0xFFu) - 32;
            const int w00 = q3_sub(qh.x, sh, hm.x, bit), w01 = q3_sub(qh.y, sh, hm.y, bit);
            const int w10 = q3_sub(qh.z, sh, hm.z, bit), w11 = q3_sub(qh.w, sh, hm.w, bit);
            const Q81Block& xb = xq[ch * 8 + ib];
            const float dxd = d_all * __low2float(pdl::ld_act(&xb.ds));
            const int* x32 = reinterpret_cast<const int*>(xb.qs + x_half_off);
            acc[0] = fmaf(q81_i32_to_f32(s0 * GLIMMER_DP4A(w00, pdl::ld_act(x32 + 0), 0)), dxd, acc[0]);
            acc[1] = fmaf(q81_i32_to_f32(s0 * GLIMMER_DP4A(w01, pdl::ld_act(x32 + 1), 0)), dxd, acc[1]);
            acc[2] = fmaf(q81_i32_to_f32(s1 * GLIMMER_DP4A(w10, pdl::ld_act(x32 + 4), 0)), dxd, acc[2]);
            acc[3] = fmaf(q81_i32_to_f32(s1 * GLIMMER_DP4A(w11, pdl::ld_act(x32 + 5), 0)), dxd, acc[3]);
        };
        step_k(0, sw_a); step_k(1, sw_a); step_k(2, sw_b); step_k(3, sw_b);
    } else if constexpr (QT == 59) {
        const uint4 qh0  = t16_dp4a_ld_v4(tp, 0    + voff16, rsrc, soff);
        const uint4 qh1  = t16_dp4a_ld_v4(tp, 512  + voff16, rsrc, soff);
        const uint2 sc_my = t16_dp4a_ld_v2(tp, 1024 + lane * 8, rsrc, soff);
        const uint32_t dm = t16_dp4a_ld_u32(tp, 1280 + voff4, rsrc, soff);
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t ot0 = t16_dp4a_x16(sc_my.x), ot1 = t16_dp4a_x16(sc_my.y);
        const uint32_t sc0 = hi ? ot0 : sc_my.x, sc1 = hi ? ot1 : sc_my.y;
        const uint32_t sc2 = hi ? sc_my.x : ot0, sc3 = hi ? sc_my.y : ot1;
        auto eval_q2k = [&](uint4 qh, int half, uint32_t sw_a, uint32_t sw_b) {
            const int ab = half * 2;
            auto step_k = [&](int k, uint32_t sw) {
                const int ib = half * 4 + k, sh = k * 2;
                const uint32_t sp = (sw >> ((k & 1) * 16)) & 0xFFFFu;
                const int s0 = static_cast<int>(sp & 0xFu), m0 = static_cast<int>((sp >> 4) & 0xFu);
                const int s1 = static_cast<int>((sp >> 8) & 0xFu), m1 = static_cast<int>((sp >> 12) & 0xFu);
                const int w00 = static_cast<int>((qh.x >> sh) & 0x03030303u);
                const int w01 = static_cast<int>((qh.y >> sh) & 0x03030303u);
                const int w10 = static_cast<int>((qh.z >> sh) & 0x03030303u);
                const int w11 = static_cast<int>((qh.w >> sh) & 0x03030303u);
                const Q81Block& xb = xq[ch * 8 + ib];
                const float dx = __low2float(pdl::ld_act(&xb.ds));
                const int* x32 = reinterpret_cast<const int*>(xb.qs + x_half_off);
                const int xl0 = pdl::ld_act(x32 + 0), xl1 = pdl::ld_act(x32 + 1);
                const int xh0 = pdl::ld_act(x32 + 4), xh1 = pdl::ld_act(x32 + 5);
                const int i_lo0 = GLIMMER_DP4A(w00, xl0, 0), i_hi0 = GLIMMER_DP4A(w10, xh0, 0);
                const int sa_lo0 = GLIMMER_DP4A(0x01010101, xl0, 0), sa_hi0 = GLIMMER_DP4A(0x01010101, xh0, 0);
                const float t0 = d * q81_i32_to_f32(s0 * i_lo0 + s1 * i_hi0) -
                                 dmin * q81_i32_to_f32(m0 * sa_lo0 + m1 * sa_hi0);
                acc[ab + 0] = fmaf(dx, t0, acc[ab + 0]);

                const int i_lo1 = GLIMMER_DP4A(w01, xl1, 0), i_hi1 = GLIMMER_DP4A(w11, xh1, 0);
                const int sa_lo1 = GLIMMER_DP4A(0x01010101, xl1, 0), sa_hi1 = GLIMMER_DP4A(0x01010101, xh1, 0);
                const float t1 = d * q81_i32_to_f32(s0 * i_lo1 + s1 * i_hi1) -
                                 dmin * q81_i32_to_f32(m0 * sa_lo1 + m1 * sa_hi1);
                acc[ab + 1] = fmaf(dx, t1, acc[ab + 1]);
            };
            step_k(0, sw_a); step_k(1, sw_a); step_k(2, sw_b); step_k(3, sw_b);
        };
        eval_q2k(qh0, 0, sc0, sc1);
        eval_q2k(qh1, 1, sc2, sc3);
    } else if constexpr (QT == 60) {
        const uint4 q0 = t16_dp4a_ld_v4(tp, 0    + voff16, rsrc, soff);
        const uint4 q1 = t16_dp4a_ld_v4(tp, 512  + voff16, rsrc, soff);
        const uint4 q2 = t16_dp4a_ld_v4(tp, 1024 + voff16, rsrc, soff);
        const uint4 q3 = t16_dp4a_ld_v4(tp, 1536 + voff16, rsrc, soff);
        const uint2 h_my = t16_dp4a_ld_v2(tp, 2048 + lane * 8, rsrc, soff);
        const uint32_t ot0 = t16_dp4a_x16(h_my.x), ot1 = t16_dp4a_x16(h_my.y);
        const uint32_t h0 = hi ? ot0 : h_my.x, h1 = hi ? ot1 : h_my.y;
        const uint32_t h2 = hi ? h_my.x : ot0, h3 = hi ? h_my.y : ot1;
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        auto eval_g = [&](uint4 qv, int g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh, a1 = h2 >> sh;
            uint32_t sc0, sc1, m0, m1;
            if (g < 2) {
                sc0 = a0 & 0x3Fu; sc1 = (a0 >> 8) & 0x3Fu;
                m0  = a1 & 0x3Fu; m1  = (a1 >> 8) & 0x3Fu;
            } else {
                const uint32_t a2 = h3 >> sh;
                sc0 = (a2 & 0x0Fu) | (((a0 >> 6) & 3u) << 4);
                sc1 = ((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4);
                m0  = ((a2 >> 4) & 0x0Fu) | (((a1 >> 6) & 3u) << 4);
                m1  = ((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4);
            }
            const float dsc0 = d * static_cast<float>(sc0);
            const float dsc1 = d * static_cast<float>(sc1);
            const float mm0  = (hi == 0) ? (dmin * static_cast<float>(m0)) : 0.0f;
            const float mm1  = (hi == 0) ? (dmin * static_cast<float>(m1)) : 0.0f;

            const Q81Block& xb0 = xq[ch * 8 + 2 * g + 0];
            const half2 ds0 = pdl::ld_act(&xb0.ds);
            const int* x32_0 = reinterpret_cast<const int*>(xb0.qs + x_half_off);
            int p0_lo = GLIMMER_DP4A(static_cast<int>(qv.x & 0x0F0F0F0Fu), pdl::ld_act(x32_0 + 0), 0);
            p0_lo     = GLIMMER_DP4A(static_cast<int>(qv.y & 0x0F0F0F0Fu), pdl::ld_act(x32_0 + 1), p0_lo);
            int p0_hi = GLIMMER_DP4A(static_cast<int>(qv.z & 0x0F0F0F0Fu), pdl::ld_act(x32_0 + 4), 0);
            p0_hi     = GLIMMER_DP4A(static_cast<int>(qv.w & 0x0F0F0F0Fu), pdl::ld_act(x32_0 + 5), p0_hi);
            const int i0 = (hi ? p0_hi : p0_lo) + static_cast<int>(t16_dp4a_x16(static_cast<uint32_t>(hi ? p0_lo : p0_hi)));

            const Q81Block& xb1 = xq[ch * 8 + 2 * g + 1];
            const half2 ds1 = pdl::ld_act(&xb1.ds);
            const int* x32_1 = reinterpret_cast<const int*>(xb1.qs + x_half_off);
            int p1_lo = GLIMMER_DP4A(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), pdl::ld_act(x32_1 + 0), 0);
            p1_lo     = GLIMMER_DP4A(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), pdl::ld_act(x32_1 + 1), p1_lo);
            int p1_hi = GLIMMER_DP4A(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), pdl::ld_act(x32_1 + 4), 0);
            p1_hi     = GLIMMER_DP4A(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), pdl::ld_act(x32_1 + 5), p1_hi);
            const int i1 = (hi ? p1_hi : p1_lo) + static_cast<int>(t16_dp4a_x16(static_cast<uint32_t>(hi ? p1_lo : p1_hi)));

            float a = acc[g];
            a = fmaf(q81_i32_to_f32(i0), dsc0 * __low2float(ds0), a);
            a = fmaf(-mm0, __high2float(ds0), a);
            a = fmaf(q81_i32_to_f32(i1), dsc1 * __low2float(ds1), a);
            a = fmaf(-mm1, __high2float(ds1), a);
            acc[g] = a;
        };
        eval_g(q0, 0); eval_g(q1, 1); eval_g(q2, 2); eval_g(q3, 3);
    } else if constexpr (QT == 55) {
        const uint4 p0 = t16_dp4a_ld_v4(tp, 0    + voff16, rsrc, soff);
        const uint4 p1 = t16_dp4a_ld_v4(tp, 512  + voff16, rsrc, soff);
        const uint4 p2 = t16_dp4a_ld_v4(tp, 1024 + voff16, rsrc, soff);
        const uint32_t sc_h = t16_dp4a_ld_u32(tp, (hi ? 1600 : 1536) + voff4, rsrc, soff);
        const uint32_t dw   = t16_dp4a_ld_u32(tp, 1664 + (l16 & ~1) * 2, rsrc, soff);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        auto eval_k55 = [&](uint32_t u0, uint32_t u1, uint32_t u2, int k) {
            const uint8_t sb = static_cast<uint8_t>((sc_h >> (8 * k)) & 0xFFu);
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(sb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(sb >> 4));
            const int w0 = hip_dev::rp_q3_unpack4(u0 & 0x07070707u);
            const int w1 = hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u);
            const int w2 = hip_dev::rp_q3_unpack4(u1 & 0x07070707u);
            const int w3 = hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u);
            const int w4 = hip_dev::rp_q3_unpack4(u2 & 0x07070707u);
            const int w5 = hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u);
            const int w6 = hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u));
            const int w7 = hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u));
            const Q81Block& xb = xq[ch * 8 + hi * 4 + k];
            const float dx = __low2float(pdl::ld_act(&xb.ds));
            const int* x32 = reinterpret_cast<const int*>(xb.qs);
            int i0 = GLIMMER_DP4A(w0, pdl::ld_act(x32 + 0), 0);
            i0     = GLIMMER_DP4A(w1, pdl::ld_act(x32 + 1), i0);
            i0     = GLIMMER_DP4A(w2, pdl::ld_act(x32 + 2), i0);
            i0     = GLIMMER_DP4A(w3, pdl::ld_act(x32 + 3), i0);
            int i1 = GLIMMER_DP4A(w4, pdl::ld_act(x32 + 4), 0);
            i1     = GLIMMER_DP4A(w5, pdl::ld_act(x32 + 5), i1);
            i1     = GLIMMER_DP4A(w6, pdl::ld_act(x32 + 6), i1);
            i1     = GLIMMER_DP4A(w7, pdl::ld_act(x32 + 7), i1);
            acc[k] = fmaf(dx, fmaf(dl0, q81_i32_to_f32(i0), dl1 * q81_i32_to_f32(i1)), acc[k]);
        };
        eval_k55(p0.x, p0.y, p0.z, 0);
        eval_k55(p0.w, p1.x, p1.y, 1);
        eval_k55(p1.z, p1.w, p2.x, 2);
        eval_k55(p2.y, p2.z, p2.w, 3);
    } else {
        // QT == 54: RP_T16_Q2
        const uint4 qs0 = t16_dp4a_ld_v4(tp, 0   + voff16, rsrc, soff);
        const uint4 qs1 = t16_dp4a_ld_v4(tp, 512 + voff16, rsrc, soff);
        const uint32_t dmask = t16_dp4a_ld_u32(tp, 1024 + voff4, rsrc, soff);
        const uint32_t sc_my = t16_dp4a_ld_u32(tp, (hi ? 1152 : 1088) + voff4, rsrc, soff);
        const uint32_t dw    = t16_dp4a_ld_u32(tp, 1216 + (l16 & ~1) * 2, rsrc, soff);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu)))) * 0.125f;
        auto eval_k54 = [&](uint32_t pka, uint32_t pkb, int k) {
            const int ib_a = k, ib_b = 4 + k;
            const bool n0a = ((dmask >> (ib_a * 4 + hi)) & 1u) != 0u;
            const bool n1a = ((dmask >> (ib_a * 4 + 2 + hi)) & 1u) != 0u;
            const Q81Block& xba = xq[ch * 8 + ib_a];
            const int* x32a = reinterpret_cast<const int*>(xba.qs + x_half_off);
            int p0a = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pka & 0xFFu), n0a), pdl::ld_act(x32a + 0), 0);
            p0a     = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pka >> 8) & 0xFFu), n0a), pdl::ld_act(x32a + 1), p0a);
            int p1a = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pka >> 16) & 0xFFu), n1a), pdl::ld_act(x32a + 4), 0);
            p1a     = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pka >> 24), n1a), pdl::ld_act(x32a + 5), p1a);

            const bool n0b = ((dmask >> (ib_b * 4 + hi)) & 1u) != 0u;
            const bool n1b = ((dmask >> (ib_b * 4 + 2 + hi)) & 1u) != 0u;
            const Q81Block& xbb = xq[ch * 8 + ib_b];
            const int* x32b = reinterpret_cast<const int*>(xbb.qs + x_half_off);
            int p0b = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pkb & 0xFFu), n0b), pdl::ld_act(x32b + 0), 0);
            p0b     = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pkb >> 8) & 0xFFu), n0b), pdl::ld_act(x32b + 1), p0b);
            int p1b = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pkb >> 16) & 0xFFu), n1b), pdl::ld_act(x32b + 4), 0);
            p1b     = GLIMMER_DP4A(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pkb >> 24), n1b), pdl::ld_act(x32b + 5), p1b);

            const int i0 = (hi ? p0b : p0a) + static_cast<int>(t16_dp4a_x16(static_cast<uint32_t>(hi ? p0a : p0b)));
            const int i1 = (hi ? p1b : p1a) + static_cast<int>(t16_dp4a_x16(static_cast<uint32_t>(hi ? p1a : p1b)));
            const uint8_t sb = static_cast<uint8_t>((sc_my >> (8 * k)) & 0xFFu);
            const float dl0 = d * static_cast<float>(2 * static_cast<int>(sb & 0x0Fu) + 1);
            const float dl1 = d * static_cast<float>(2 * static_cast<int>(sb >> 4) + 1);
            const float dx_my = __low2float(pdl::ld_act(&(hi ? xbb : xba).ds));
            acc[k] = fmaf(dx_my, fmaf(dl0, q81_i32_to_f32(i0), dl1 * q81_i32_to_f32(i1)), acc[k]);
        };
        eval_k54(qs0.x, qs1.x, 0);
        eval_k54(qs0.y, qs1.y, 1);
        eval_k54(qs0.z, qs1.z, 2);
        eval_k54(qs0.w, qs1.w, 3);
    }
}

template <int QT>
__device__ __forceinline__ void t16_dp4a_store_exact(
    float (&s_part)[16][33], int warp, int l16, int hi,
    const float (&acc)[4]) {
    if constexpr (QT == 56 || QT == 57 || QT == 61) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) s_part[l16][warp * 8 + s * 2 + hi] = acc[s];
    } else if constexpr (QT == 54 || QT == 55 || QT == 60) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) s_part[l16][warp * 8 + hi * 4 + k] = acc[k];
    } else {
        // QT == 58 (Q3_K: warp=h*2+n -> base=h*16+n*8) & QT == 59 (Q2_K: warp=sbl -> base=sbl*8)
        const int base = warp * 8;
        s_part[l16][base + 0 + hi * 2 + 0] = acc[0];
        s_part[l16][base + 0 + hi * 2 + 1] = acc[1];
        s_part[l16][base + 4 + hi * 2 + 0] = acc[2];
        s_part[l16][base + 4 + hi * 2 + 1] = acc[3];
    }
}

template <int QT, bool SWIGLU_UP, bool KSPLIT = false>
__global__ void __launch_bounds__(128, 4)
k_gemv_rp_t16_exact(const uint8_t* __restrict__ W, const Q81Block* __restrict__ X,
                    float* __restrict__ Y, int N, int K, int wh_steps) {
    pdl::wait();
    pdl::trigger();
    constexpr int kSbStride = t16_dp4a_sb_stride<QT>();
    constexpr int kTB = t16_dp4a_tile_bytes<QT>();
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    if (tile_idx * 16 >= N) return;

    const int nsb = K >> 8;
    const uint8_t* tile_base = W + static_cast<size_t>(tile_idx) * static_cast<size_t>(nsb) * static_cast<size_t>(kTB);
    const auto rsrc = t16_dp4a_make_rsrc(tile_base, nsb * kTB);
    const int ch_off  = (QT == 58) ? (warp >> 1) : warp;
    const int q3_half = (QT == 58) ? (warp & 1) : 0;

    __shared__ float s_part[16][33];
    if constexpr (!KSPLIT) {
        (void)wh_steps;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = ch_off; ch < nsb; ch += kSbStride) {
            t16_dp4a_eval_sb_exact<QT>(tile_base, rsrc, ch, X, lane, l16, hi, q3_half, acc);
        }
        t16_dp4a_store_exact<QT>(s_part, warp, l16, hi, acc);
        __syncthreads();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = warp + ri * 4;
            const float s = kq_warp_sum(s_part[r][lane]);
            const int row = tile_idx * 16 + r;
            if (lane == 0 && row < N) {
                if constexpr (SWIGLU_UP) {
                    const float g = pdl::ld_act(Y + row);
                    Y[row] = (g / (1.0f + expf(-g))) * s;
                } else {
                    Y[row] = s;
                }
            }
        }
    } else {
        float tot_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int wh = 0; wh < wh_steps; ++wh) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb0 = 0; sb0 < nsb; sb0 += wh_steps * kSbStride) {
                const int ch = sb0 + wh * kSbStride + ch_off;
                if (ch < nsb) t16_dp4a_eval_sb_exact<QT>(tile_base, rsrc, ch, X, lane, l16, hi, q3_half, acc);
            }
            t16_dp4a_store_exact<QT>(s_part, warp, l16, hi, acc);
            __syncthreads();
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = warp + ri * 4;
                const float s = kq_warp_sum(s_part[r][lane]);
                if (lane == 0) tot_r[ri] += s;
            }
            if (wh + 1 < wh_steps) __syncthreads();
        }
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int row = tile_idx * 16 + warp + ri * 4;
            if (lane == 0 && row < N) {
                if constexpr (SWIGLU_UP) {
                    const float g = pdl::ld_act(Y + row);
                    Y[row] = (g / (1.0f + expf(-g))) * tot_r[ri];
                } else {
                    Y[row] = tot_r[ri];
                }
            }
        }
    }
}

template <int QT>
__global__ void __launch_bounds__(128, 4)
k_gemv_rp_t16_pair_exact(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                         const Q81Block* __restrict__ X,
                         float* __restrict__ Y0, float* __restrict__ Y1,
                         int N0, int N1, int K, int nt0) {
    pdl::wait();
    pdl::trigger();
    constexpr int kSbStride = t16_dp4a_sb_stride<QT>();
    constexpr int kTB = t16_dp4a_tile_bytes<QT>();
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_b = (bx >= nt0);
    const int tile_idx = is_b ? (bx - nt0) : bx;
    const uint8_t* W = is_b ? W1 : W0;
    float* Y         = is_b ? Y1 : Y0;
    const int N      = is_b ? N1 : N0;
    if (tile_idx * 16 >= N) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int nsb  = K >> 8;
    const uint8_t* tile_base = W + static_cast<size_t>(tile_idx) * static_cast<size_t>(nsb) * static_cast<size_t>(kTB);
    const auto rsrc = t16_dp4a_make_rsrc(tile_base, nsb * kTB);
    const int ch_off  = (QT == 58) ? (warp >> 1) : warp;
    const int q3_half = (QT == 58) ? (warp & 1) : 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = ch_off; ch < nsb; ch += kSbStride) {
        t16_dp4a_eval_sb_exact<QT>(tile_base, rsrc, ch, X, lane, l16, hi, q3_half, acc);
    }

    __shared__ float s_part[16][33];
    t16_dp4a_store_exact<QT>(s_part, warp, l16, hi, acc);
    __syncthreads();
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = warp + ri * 4;
        const float s = kq_warp_sum(s_part[r][lane]);
        const int row = tile_idx * 16 + r;
        if (lane == 0 && row < N) Y[row] = s;
    }
}

template <int QT>
__global__ void __launch_bounds__(256, 2)
k_gemv_rp_t16_up_q81_exact(const uint8_t* __restrict__ Wu, const Q81Block* __restrict__ X,
                           const float* __restrict__ Y_gate_f32, Q81Block* __restrict__ Y_q8_1,
                           int N, int K) {
    // 1 Q8_1 block (32 rows = 2 tiles in parallel!) -> 8 warps/CTA (4,608 waves on N=18432!), 0-ULP exact!
    pdl::wait();
    pdl::trigger();
    constexpr int kSbStride = t16_dp4a_sb_stride<QT>();
    constexpr int kTB = t16_dp4a_tile_bytes<QT>();
    const int wave     = static_cast<int>(threadIdx.x >> 5);
    const int sub_tile = (wave >= 4) ? 1 : 0;
    const int kw       = wave & 3;
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int l16      = lane & 15;
    const int hi       = lane >> 4;
    const int tile_idx = static_cast<int>(blockIdx.x) * 2 + sub_tile;
    const int nsb      = K >> 8;
    const int ch_off   = (QT == 58) ? (kw >> 1) : kw;
    const int q3_half  = (QT == 58) ? (kw & 1) : 0;

    __shared__ float s_part[2][16][33];
    __shared__ float s_act[32];
    if (tile_idx * 16 < N) {
        const uint8_t* tile_base = Wu + static_cast<size_t>(tile_idx) * static_cast<size_t>(nsb) * static_cast<size_t>(kTB);
        const auto rsrc = t16_dp4a_make_rsrc(tile_base, nsb * kTB);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = ch_off; ch < nsb; ch += kSbStride) {
            t16_dp4a_eval_sb_exact<QT>(tile_base, rsrc, ch, X, lane, l16, hi, q3_half, acc);
        }
        t16_dp4a_store_exact<QT>(s_part[sub_tile], kw, l16, hi, acc);
    }
    __syncthreads();
    if (tile_idx * 16 < N) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = kw + ri * 4;
            const float u = kq_warp_sum(s_part[sub_tile][r][lane]);
            const int row = tile_idx * 16 + r;
            if (lane == 0 && row < N) {
                const float g = pdl::ld_act(Y_gate_f32 + row);
                s_act[sub_tile * 16 + r] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    __syncthreads();
    const int blk = static_cast<int>(blockIdx.x);
    if (wave == 0 && blk < (N >> 5)) {
        kq_q81_epilogue_warp(s_act[lane], lane, Y_q8_1 + blk);
    }
}

template <int QT>
__global__ void __launch_bounds__(256, 2)
k_gemv_rp_t16_ffn_homo_q81_exact(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                 const Q81Block* __restrict__ X, Q81Block* __restrict__ Y_q8_1,
                                 int N, int K) {
    // 1 Q8_1 block (32 rows = 2 tiles in parallel!), sequential gate->up over L1-resident X (4 live accs, 0 spills, 0-ULP exact!).
    pdl::wait();
    pdl::trigger();
    constexpr int kSbStride = t16_dp4a_sb_stride<QT>();
    constexpr int kTB = t16_dp4a_tile_bytes<QT>();
    const int wave     = static_cast<int>(threadIdx.x >> 5);
    const int sub_tile = (wave >= 4) ? 1 : 0;
    const int kw       = wave & 3;
    const int lane     = static_cast<int>(threadIdx.x & 31);
    const int l16      = lane & 15;
    const int hi       = lane >> 4;
    const int tile_idx = static_cast<int>(blockIdx.x) * 2 + sub_tile;
    const int nsb      = K >> 8;
    const int ch_off   = (QT == 58) ? (kw >> 1) : kw;
    const int q3_half  = (QT == 58) ? (kw & 1) : 0;

    __shared__ float s_part[2][16][33];
    __shared__ float s_gate[32];
    __shared__ float s_act[32];
    const size_t t_off = static_cast<size_t>(tile_idx) * static_cast<size_t>(nsb) * static_cast<size_t>(kTB);
    if (tile_idx * 16 < N) {
        const uint8_t* tg = Wg + t_off;
        const auto rg = t16_dp4a_make_rsrc(tg, nsb * kTB);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = ch_off; ch < nsb; ch += kSbStride) {
            t16_dp4a_eval_sb_exact<QT>(tg, rg, ch, X, lane, l16, hi, q3_half, acc);
        }
        t16_dp4a_store_exact<QT>(s_part[sub_tile], kw, l16, hi, acc);
    }
    __syncthreads();
    if (tile_idx * 16 < N) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = kw + ri * 4;
            const float g = kq_warp_sum(s_part[sub_tile][r][lane]);
            if (lane == 0) s_gate[sub_tile * 16 + r] = g;
        }
    }
    __syncthreads();
    if (tile_idx * 16 < N) {
        const uint8_t* tu = Wu + t_off;
        const auto ru = t16_dp4a_make_rsrc(tu, nsb * kTB);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = ch_off; ch < nsb; ch += kSbStride) {
            t16_dp4a_eval_sb_exact<QT>(tu, ru, ch, X, lane, l16, hi, q3_half, acc);
        }
        t16_dp4a_store_exact<QT>(s_part[sub_tile], kw, l16, hi, acc);
    }
    __syncthreads();
    if (tile_idx * 16 < N) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = kw + ri * 4;
            const float u = kq_warp_sum(s_part[sub_tile][r][lane]);
            if (lane == 0) {
                const float g = s_gate[sub_tile * 16 + r];
                s_act[sub_tile * 16 + r] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    __syncthreads();
    const int blk = static_cast<int>(blockIdx.x);
    if (wave == 0 && blk < (N >> 5)) {
        kq_q81_epilogue_warp(s_act[lane], lane, Y_q8_1 + blk);
    }
}

static inline int rp_t16_head_wh_steps(int N, int K) {
    // Exact match to HEAD launch_glimmer_gemv_q8_1_t K-split schedule (NW_K=8 for N<=512, 4 for N<=1024, 1 else).
    if (N <= 512 && K >= 1024) return 8;
    if (N <= 1024 && K >= 1024) return 4;
    return 1;
}

template <int QT, bool SWIGLU_UP>
void launch_gemv_rp_t16_qt(const uint8_t* W, const Q81Block* X, float* Y,
                           int T, int N, int K, cudaStream_t stream, int force_wh = -1) {
    const int nb32 = K >> 5;
    const int n_tiles = N >> 4;
    const int wh_steps = (force_wh > 0) ? force_wh : rp_t16_head_wh_steps(N, K);
    const dim3 threads(128u);
    for (int t = 0; t < T; ++t) {
        if (wh_steps == 1) {
            pdl::launch(k_gemv_rp_t16_exact<QT, SWIGLU_UP, false>, dim3(static_cast<unsigned>(n_tiles)), threads, 0, stream,
                        W, X + static_cast<size_t>(t) * nb32, Y + static_cast<size_t>(t) * N, N, K, 1);
        } else {
            pdl::launch(k_gemv_rp_t16_exact<QT, SWIGLU_UP, true>, dim3(static_cast<unsigned>(n_tiles)), threads, 0, stream,
                        W, X + static_cast<size_t>(t) * nb32, Y + static_cast<size_t>(t) * N, N, K, wh_steps);
        }
    }
}

template <bool SWIGLU_UP>
bool launch_glimmer_gemv_rp_t16(int qtype, const uint8_t* W, const Q81Block* X, float* Y,
                                int T, int N, int K, cudaStream_t stream, int force_wh = -1) {
    if ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
    switch (qtype) {
        case 54: launch_gemv_rp_t16_qt<54, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 55: launch_gemv_rp_t16_qt<55, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 56: launch_gemv_rp_t16_qt<56, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 57: launch_gemv_rp_t16_qt<57, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 58: launch_gemv_rp_t16_qt<58, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 59: launch_gemv_rp_t16_qt<59, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 60: launch_gemv_rp_t16_qt<60, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        case 61: launch_gemv_rp_t16_qt<61, SWIGLU_UP>(W, X, Y, T, N, K, stream, force_wh); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int QT>
void launch_gemv_rp_t16_pair_qt(const uint8_t* W0, const uint8_t* W1, const Q81Block* X,
                                float* Y0, float* Y1, int T, int N0, int N1, int K, cudaStream_t stream) {
    const int nb32 = K >> 5;
    const int nt0 = N0 >> 4;
    const int nt1 = N1 >> 4;
    const dim3 g(static_cast<unsigned>(nt0 + nt1));
    const dim3 threads(static_cast<unsigned>(t16_dp4a_stripes<QT>() * 32));
    for (int t = 0; t < T; ++t) {
        pdl::launch(k_gemv_rp_t16_pair_exact<QT>, g, threads, 0, stream,
                    W0, W1, X + static_cast<size_t>(t) * nb32,
                    Y0 + static_cast<size_t>(t) * N0, Y1 + static_cast<size_t>(t) * N1, N0, N1, K, nt0);
    }
}

bool launch_glimmer_gemv_rp_t16_pair(int qtype, const uint8_t* W0, const uint8_t* W1, const Q81Block* X,
                                     float* Y0, float* Y1, int T, int N0, int N1, int K, cudaStream_t stream) {
    if ((K & 255) != 0 || (N0 & 15) != 0 || (N1 & 15) != 0 ||
        ((reinterpret_cast<uintptr_t>(W0) | reinterpret_cast<uintptr_t>(W1)) & 15u) != 0u) return false;
    switch (qtype) {
        case 54: launch_gemv_rp_t16_pair_qt<54>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 55: launch_gemv_rp_t16_pair_qt<55>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 56: launch_gemv_rp_t16_pair_qt<56>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 57: launch_gemv_rp_t16_pair_qt<57>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 58: launch_gemv_rp_t16_pair_qt<58>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 59: launch_gemv_rp_t16_pair_qt<59>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 60: launch_gemv_rp_t16_pair_qt<60>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        case 61: launch_gemv_rp_t16_pair_qt<61>(W0, W1, X, Y0, Y1, T, N0, N1, K, stream); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int QT>
void launch_ffn_rp_t16_up_q81_qt(const uint8_t* Wu, const Q81Block* X, const float* Yg, Q81Block* Yq,
                                 int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5, nb_out = N >> 5;
    const dim3 g(static_cast<unsigned>(nb_out));
    const dim3 threads(static_cast<unsigned>(t16_dp4a_stripes<QT>() * 64));
    for (int t = 0; t < T; ++t) {
        pdl::launch(k_gemv_rp_t16_up_q81_exact<QT>, g, threads, 0, stream,
                    Wu, X + static_cast<size_t>(t) * nb32,
                    Yg + static_cast<size_t>(t) * N, Yq + static_cast<size_t>(t) * nb_out, N, K);
    }
}

bool launch_glimmer_ffn_rp_t16_up_q81(int qtype, const uint8_t* Wu, const Q81Block* X, const float* Yg,
                                      Q81Block* Yq, int T, int N, int K, cudaStream_t stream) {
    if ((K & 255) != 0 || (N & 31) != 0 || ((reinterpret_cast<uintptr_t>(Wu) & 15u) != 0u)) return false;
    switch (qtype) {
        case 54: launch_ffn_rp_t16_up_q81_qt<54>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 55: launch_ffn_rp_t16_up_q81_qt<55>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 56: launch_ffn_rp_t16_up_q81_qt<56>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 57: launch_ffn_rp_t16_up_q81_qt<57>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 58: launch_ffn_rp_t16_up_q81_qt<58>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 59: launch_ffn_rp_t16_up_q81_qt<59>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 60: launch_ffn_rp_t16_up_q81_qt<60>(Wu, X, Yg, Yq, T, N, K, stream); break;
        case 61: launch_ffn_rp_t16_up_q81_qt<61>(Wu, X, Yg, Yq, T, N, K, stream); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int QT>
void launch_ffn_rp_t16_homo_q81_qt(const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, Q81Block* Yq,
                                   int T, int N, int K, cudaStream_t stream) {
    const int nb32 = K >> 5, nb_out = N >> 5;
    const dim3 g(static_cast<unsigned>(nb_out));
    const dim3 threads(static_cast<unsigned>(t16_dp4a_stripes<QT>() * 64));
    for (int t = 0; t < T; ++t) {
        pdl::launch(k_gemv_rp_t16_ffn_homo_q81_exact<QT>, g, threads, 0, stream,
                    Wg, Wu, X + static_cast<size_t>(t) * nb32, Yq + static_cast<size_t>(t) * nb_out, N, K);
    }
}

bool launch_glimmer_ffn_rp_t16_homo_q81(int qtype, const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X,
                                        Q81Block* Yq, int T, int N, int K, cudaStream_t stream) {
    if ((K & 255) != 0 || (N & 31) != 0 ||
        ((reinterpret_cast<uintptr_t>(Wg) | reinterpret_cast<uintptr_t>(Wu)) & 15u) != 0u) return false;
    switch (qtype) {
        case 54: launch_ffn_rp_t16_homo_q81_qt<54>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 55: launch_ffn_rp_t16_homo_q81_qt<55>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 56: launch_ffn_rp_t16_homo_q81_qt<56>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 57: launch_ffn_rp_t16_homo_q81_qt<57>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 58: launch_ffn_rp_t16_homo_q81_qt<58>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 59: launch_ffn_rp_t16_homo_q81_qt<59>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 60: launch_ffn_rp_t16_homo_q81_qt<60>(Wg, Wu, X, Yq, T, N, K, stream); break;
        case 61: launch_ffn_rp_t16_homo_q81_qt<61>(Wg, Wu, X, Yq, T, N, K, stream); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// 32-element block dequantizers (2 blocks per warp = 16 lanes/block, 2 outputs/lane).
template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t q = __ldg(p + 2 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)((int)(q & 15u) - 8), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)((int)(q >> 4)  - 8), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4_1(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 20;
    const float d = ld_f16_f32(p);
    const float m = ld_f16_f32(p + 2);
    const uint8_t q = __ldg(p + 4 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(fmaf(d, (float)(q & 15u), m), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(fmaf(d, (float)(q >> 4),  m), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 22;
    const float d = ld_f16_f32(p);
    const uint32_t qh = ld_u32_a2(p + 2);
    const uint8_t q = __ldg(p + 6 + j);
    const int x0 = (int)((q & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
    const int x1 = (int)((q >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)x0, fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)x1, fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5_1(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
               float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 24;
    const float d = ld_f16_f32(p);
    const float m = ld_f16_f32(p + 2);
    const uint32_t qh = ld_u32_a2(p + 4);
    const uint8_t q = __ldg(p + 8 + j);
    const int x0 = (int)((q & 15u) | (((qh >> j) << 4) & 0x10u));
    const int x1 = (int)((q >> 4)  | ((qh >> (j + 12)) & 0x10u));
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(fmaf(d, (float)x0, m), fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(fmaf(d, (float)x1, m), fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq4nl(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 18;
    const float d = ld_f16_f32(p);
    const uint8_t q = __ldg(p + 2 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_iq4nl[q & 15u], fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_iq4nl[q >> 4],  fp8_scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_mxfp4(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb,
                float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    if (b >= nb) return;
    const uint8_t* p = src + b * 17;
    const float d = e8m0_half_dev(__ldg(p));
    const uint8_t q = __ldg(p + 1 + j);
    DstT* y = dst + b * 32;
    y[j]      = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_mxfp4x2[q & 15u], fp8_scale);
    y[j + 16] = cvt_f32_dst<DstT>(d * (float)iq::c_kvalues_mxfp4x2[q >> 4],  fp8_scale);
}

// Float source -> DstT tile converters (F32 / F16 / BF16 raw u16).
template <int SRC_KIND, typename DstT>
__global__ void __launch_bounds__(256, 4)
k_dequant_float_src(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t n,
                    float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    kq_maybe_write_inv_scale(dst_scale_out, fp8_scale);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    if constexpr (SRC_KIND == 0) {
        v = __ldg(reinterpret_cast<const float*>(src) + i);
    } else if constexpr (SRC_KIND == 1) {
        v = __half2float(__ldg(reinterpret_cast<const __half*>(src) + i));
    } else {
        v = kq_bf16_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(src) + i));
    }
    dst[i] = cvt_f32_dst<DstT>(v, fp8_scale);
}

// Pre-SM80 safe vectorized & scalar BF16 widening kernels (pure bit-shift FP32 conversions).
__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f16_vec(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t i = idx4 * 4;
    if (i + 3 < n) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(in + i));
        const float f0 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        const float f1 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        const float f2 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        const float f3 = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        __half2 h01 = __floats2half2_rn(f0, f1);
        __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 packed;
        memcpy(&packed.x, &h01, 4);
        memcpy(&packed.y, &h23, 4);
        *reinterpret_cast<uint2*>(out + i) = packed;
    } else {
        for (int64_t k = i; k < n; ++k) {
            out[k] = __float2half(kq_bf16_u16_to_f32(__ldg(in + k)));
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f16_scalar(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_u16_to_f32(__ldg(in + i)));
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f32_vec(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t i = idx4 * 4;
    if (i + 3 < n) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(in + i));
        float4 v;
        v.x = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        v.y = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        v.z = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        v.w = kq_bf16_u16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        *reinterpret_cast<float4*>(out + i) = v;
    } else {
        for (int64_t k = i; k < n; ++k) {
            out[k] = kq_bf16_u16_to_f32(__ldg(in + k));
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_widen_bf16_u16_to_f32_scalar(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = kq_bf16_u16_to_f32(__ldg(in + i));
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

__global__ void k_kq_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
// ============================================================================
__device__ __forceinline__ void kq_store_q8_block_32(
    float y, int blk, int lane, uint8_t* __restrict__ act_img, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_img)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_img + K)[blk] = d;
        reinterpret_cast<float*>(act_img + K + dsz)[blk] = d * (float)sq;
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                        const uint8_t* const* __restrict__ w1_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        __nv_bfloat16* __restrict__ inter_out,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, L, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_batched_q8(const uint8_t* __restrict__ latent_act_img,
                           const uint8_t* const* __restrict__ w1_ptrs,
                           const int32_t* __restrict__ tok_idx,
                           uint8_t* __restrict__ inter_act_img,
                           int n_tasks, int L, int I,
                           size_t l_cs, size_t l_dsz,
                           size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    if (task >= n_tasks || blockIdx.x * 32 >= I) return;

    __shared__ float s_rel[32];

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * l_cs;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
    warp_dot_dispatch<QT, 1, 4>(wr, L, l_dsz, xc, l_cs, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            s_rel[warp_id * 4 + r] = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale)));
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        kq_store_q8_block_32(s_rel[lane], blockIdx.x, lane, inter_act_img + (size_t)task * i_cs, I, i_dsz);
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                        const uint8_t* const* __restrict__ w2_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        const float* __restrict__ weights,
                        float* __restrict__ latent_accum,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;

    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(I);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, I, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < L) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
        }
    }
}

__global__ void __launch_bounds__(128, 8)
k_gather_act_img(const uint8_t* __restrict__ src_img,
                 const int32_t* __restrict__ tok_ids,
                 uint8_t* __restrict__ dst_img,
                 int n_tasks, size_t col_bytes) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int tok = tok_ids[task];
    const size_t n16 = col_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped(const uint8_t* __restrict__ latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        const int32_t* __restrict__ group_tok_ids,
                        int n_groups,
                        __nv_bfloat16* __restrict__ inter_out,
                        uint8_t* __restrict__ inter_act_img,
                        int L, int I, size_t col_bytes, size_t dsz,
                        size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int g        = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;
    if (g >= n_groups || row_base >= I) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);

    __shared__ uint4 s_xb_u4[512];
    __shared__ float s_rel[8][32];
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const size_t tot_bytes = (size_t)nc * col_bytes;
        const bool use_smem = (tot_bytes <= 8192u) && ((col_bytes & 15u) == 0u);
        const uint8_t* xb_g = nullptr;
        if (use_smem) {
            if (group_tok_ids != nullptr) {
                const int row_u4 = (int)(col_bytes >> 4);
                const int n_u4 = nc * row_u4;
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    const int j = idx / row_u4;
                    const int u = idx - j * row_u4;
                    const int tok = __ldg(group_tok_ids + grp.tok_offset + off + j);
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * col_bytes);
                    s_xb_u4[idx] = __ldg(src_u4 + u);
                }
            } else {
                xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
                const int n_u4 = (int)(tot_bytes >> 4);
                const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    s_xb_u4[idx] = __ldg(src_u4 + idx);
                }
            }
            __syncthreads();
        } else {
            xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
        }

        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row_base + ri * 8 + warp_id;
            if (row < I) {
                const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                if (use_smem) {
                    warp_dot_dispatch<QT, 8, 1, true>(wr, L, dsz, s_xb, col_bytes, nc, lane, acc);
                } else {
                    warp_dot_dispatch<QT, 8, 1, false>(wr, L, dsz, xb_g, col_bytes, nc, lane, acc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        float s = kq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            __nv_bfloat16 ob = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
                            if (fuse_q8) {
                                s_rel[j][ri * 8 + warp_id] = kq_bf16_to_f32(ob);
                            } else {
                                inter_out[(int64_t)(grp.tok_offset + off + j) * I + row] = ob;
                            }
                        }
                    }
                }
            }
        }
        if (fuse_q8) {
            __syncthreads();
            if (warp_id < nc) {
                const int task = grp.tok_offset + off + warp_id;
                kq_store_q8_block_32(s_rel[warp_id][lane], blockIdx.x, lane,
                                     inter_act_img + (size_t)task * i_cs, I, i_dsz);
            }
            __syncthreads();
        } else if (use_smem) {
            __syncthreads();
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I, size_t col_bytes, size_t dsz) {
    const int g       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (g >= n_groups) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

    __shared__ uint4 s_tile_u4[640];
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < I; k0 += 1024) {
            const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
            const int q_u4 = k_tile >> 4;
            const int d_f  = k_tile >> 5;
            const size_t tile_dsz = 128u;
            const size_t tile_cs  = 1280u;

            const int tot_q_u4 = nc * q_u4;
            for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
                const int j = idx / q_u4;
                const int u = idx - j * q_u4;
                const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * col_bytes + k0);
                reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
            }
            const int tot_df = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
                const int j = idx / d_f;
                const int f = idx - j * d_f;
                const uint8_t* xc = xb_g + (size_t)j * col_bytes;
                const int blk_off = (k0 >> 5) + f;
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile + tile_dsz)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I + dsz) + blk_off);
            }
            __syncthreads();

            if (row < L) {
                const uint8_t* wr[1] = { row_base_ptr + kq_row_bytes_ct<QT>(k0) };
                warp_dot_dispatch<QT, 8, 1, true>(wr, k_tile, tile_dsz, s_tile, tile_cs, nc, lane, acc);
            }
            __syncthreads();
        }

        if (row < L) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < nc) {
                    float s = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off + j;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            }
        }
    }
}

template <typename DstT>
bool launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems,
                      cudaStream_t stream, float fp8_scale = 32.0f, float* dst_scale_out = nullptr) {
    if (total_elems <= 0) return true;
    switch (qt) {
        case NcQuantType::F32:
            k_dequant_float_src<0, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::F16:
            k_dequant_float_src<1, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::BF16:
            k_dequant_float_src<2, DstT><<<(int)((total_elems + 255) / 256), 256, 0, stream>>>(src, dst, total_elems, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        case NcQuantType::Q8_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q8_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q4_0<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_1: {
            int64_t nb = total_elems / 32;
            k_dequant_q4_1<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q5_0: {
            int64_t nb = total_elems / 32;
            k_dequant_q5_0<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q5_1: {
            int64_t nb = total_elems / 32;
            k_dequant_q5_1<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::IQ4_NL: {
            int64_t nb = total_elems / 32;
            k_dequant_iq4nl<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::MXFP4_BLK: {
            int64_t nb = total_elems / 32;
            k_dequant_mxfp4<DstT><<<(int)((nb + 7) / 8), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q2_0: {
            int64_t nb = total_elems / 64;
            k_dequant_q2_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::NVFP4: {
            int64_t nb = total_elems / 64;
            k_dequant_nvfp4<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        case NcQuantType::Q4_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q2_K:
        case NcQuantType::IQ2_XXS:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S:
        case NcQuantType::IQ4_XS:
        case NcQuantType::IQ1_S:
        case NcQuantType::IQ1_M:
        case NcQuantType::RP_Q2:
        case NcQuantType::RP_Q3:
        case NcQuantType::RP_Q4_IQ3S:
        case NcQuantType::RP_Q4_IQ3XXS: {
            int64_t nsb = total_elems / 256;
            int blocks = (int)((nsb + 3) / 4);
            if (qt == NcQuantType::Q4_K)              k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q6_K)         k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q5_K)         k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q3_K)         k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::Q2_K)         k_dequant_q2k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_XXS)      k_dequant_iq2xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_XS)       k_dequant_iq2xs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ2_S)        k_dequant_iq2s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ3_XXS)      k_dequant_iq3xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ3_S)        k_dequant_iq3s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ4_XS)       k_dequant_iq4xs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ1_S)        k_dequant_iq1s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::IQ1_M)        k_dequant_iq1m<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::RP_Q2)        k_dequant_rp_q2<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::RP_Q3)        k_dequant_rp_q3<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else if (qt == NcQuantType::RP_Q4_IQ3S)   k_dequant_rp_q4_iq3s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            else                                      k_dequant_rp_q4_iq3xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb, fp8_scale, dst_scale_out);
            return cudaGetLastError() == cudaSuccess;
        }
        default:
            std::fprintf(stderr, "[nc] ERROR: launch_dequant_t unsupported NcQuantType=%d\n", static_cast<int>(qt));
            return false;
    }
}

bool nc_dequant_t_supports(NcQuantType qt) {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:
        case NcQuantType::Q4_0:
        case NcQuantType::Q4_1:
        case NcQuantType::Q5_0:
        case NcQuantType::Q5_1:
        case NcQuantType::Q8_0:
        case NcQuantType::IQ4_NL:
        case NcQuantType::MXFP4_BLK:
        case NcQuantType::NVFP4:
        case NcQuantType::Q2_0:
        case NcQuantType::Q4_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q2_K:
        case NcQuantType::IQ2_XXS:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S:
        case NcQuantType::IQ4_XS:
        case NcQuantType::IQ1_S:
        case NcQuantType::IQ1_M:
        case NcQuantType::RP_Q2:
        case NcQuantType::RP_Q3:
        case NcQuantType::RP_Q4_IQ3S:
        case NcQuantType::RP_Q4_IQ3XXS:
            return true;
        default:
            return false;
    }
}

template <typename OutT>
bool launch_kquant_gemv_any(NcQuantType qt, const uint8_t* W, const uint8_t* act_img, OutT* C,
                            int M, int N, int K, cudaStream_t stream) {
    switch (qt) {
        case NcQuantType::Q4_K:      launch_kquant_gemv_t<NcQuantType::Q4_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q6_K:      launch_kquant_gemv_t<NcQuantType::Q6_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_K:      launch_kquant_gemv_t<NcQuantType::Q5_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q3_K:      launch_kquant_gemv_t<NcQuantType::Q3_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q8_0:      launch_kquant_gemv_t<NcQuantType::Q8_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q2_K:      launch_kquant_gemv_t<NcQuantType::Q2_K, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_XXS:   launch_kquant_gemv_t<NcQuantType::IQ2_XXS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_XS:    launch_kquant_gemv_t<NcQuantType::IQ2_XS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ3_XXS:   launch_kquant_gemv_t<NcQuantType::IQ3_XXS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ2_S:     launch_kquant_gemv_t<NcQuantType::IQ2_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ3_S:     launch_kquant_gemv_t<NcQuantType::IQ3_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ4_NL:    launch_kquant_gemv_t<NcQuantType::IQ4_NL, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::MXFP4_BLK: launch_kquant_gemv_t<NcQuantType::MXFP4_BLK, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ4_XS:    launch_kquant_gemv_t<NcQuantType::IQ4_XS, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ1_S:     launch_kquant_gemv_t<NcQuantType::IQ1_S, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::IQ1_M:     launch_kquant_gemv_t<NcQuantType::IQ1_M, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q4_0:      launch_kquant_gemv_t<NcQuantType::Q4_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q4_1:      launch_kquant_gemv_t<NcQuantType::Q4_1, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_0:      launch_kquant_gemv_t<NcQuantType::Q5_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q5_1:      launch_kquant_gemv_t<NcQuantType::Q5_1, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::Q2_0:      launch_kquant_gemv_t<NcQuantType::Q2_0, OutT>(W, act_img, C, M, N, K, stream); return true;
        case NcQuantType::NVFP4:     launch_kquant_gemv_t<NcQuantType::NVFP4, OutT>(W, act_img, C, M, N, K, stream); return true;
        default:
            std::fprintf(stderr, "[nc] ERROR: launch_kquant_gemv_any unsupported NcQuantType=%d\n", static_cast<int>(qt));
            return false;
    }
}

__global__ void k_kq_bf16_to_q8_1_blk(const __nv_bfloat16* __restrict__ x,
                                      Q81Block* __restrict__ out,
                                      int total_blks) {
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= total_blks) return;
    const float v = kq_bf16_to_f32(x[(size_t)b * 32 + lane]);
    float amax = fabsf(v);
    float sum = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = q81_finite_clamp(amax / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    out[b].qs[lane] = (int8_t)q;
    if (lane == 0) out[b].ds = __floats2half2_rn(d, q81_finite_clamp(sum));
}

}  // namespace detail
using namespace detail;
// ============================================================================

}  // namespace strata::nemochonk

namespace strata::glimmer {

using strata::nemochonk::NcQuantType;
using strata::nemochonk::nc_qtype_from_gguf;
using strata::nemochonk::glimmer_qtype_row_bytes;

void glimmer_quantize_q8_1(const float* x_f32, void* x_q8_1, int K, int T, cudaStream_t stream) {
    if (!x_f32 || !x_q8_1 || K <= 0 || T <= 0) return;
    const int64_t n_total = static_cast<int64_t>(K) * static_cast<int64_t>(T);
    const unsigned blocks = static_cast<unsigned>((n_total + 255) / 256);
    strata::glimmer::pdl::launch(
        strata::nemochonk::detail::k_glimmer_quantize_q8_1,
        dim3(blocks), dim3(256), 0, stream,
        x_f32, static_cast<strata::nemochonk::detail::Q81Block*>(x_q8_1), n_total);
}

#define GLIMMER_Q81_DISPATCH(QT_, ...) \
    do { \
        switch (QT_) { \
            case NcQuantType::Q4_0:      { constexpr NcQuantType kQT = NcQuantType::Q4_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q4_1:      { constexpr NcQuantType kQT = NcQuantType::Q4_1;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_0:      { constexpr NcQuantType kQT = NcQuantType::Q5_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_1:      { constexpr NcQuantType kQT = NcQuantType::Q5_1;      __VA_ARGS__; break; } \
            case NcQuantType::Q8_0:      { constexpr NcQuantType kQT = NcQuantType::Q8_0;      __VA_ARGS__; break; } \
            case NcQuantType::Q2_K:      { constexpr NcQuantType kQT = NcQuantType::Q2_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q3_K:      { constexpr NcQuantType kQT = NcQuantType::Q3_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q4_K:      { constexpr NcQuantType kQT = NcQuantType::Q4_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q5_K:      { constexpr NcQuantType kQT = NcQuantType::Q5_K;      __VA_ARGS__; break; } \
            case NcQuantType::Q6_K:      { constexpr NcQuantType kQT = NcQuantType::Q6_K;      __VA_ARGS__; break; } \
            case NcQuantType::IQ2_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ2_XXS;   __VA_ARGS__; break; } \
            case NcQuantType::IQ2_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ2_XS;    __VA_ARGS__; break; } \
            case NcQuantType::IQ3_XXS:   { constexpr NcQuantType kQT = NcQuantType::IQ3_XXS;   __VA_ARGS__; break; } \
            case NcQuantType::IQ1_S:     { constexpr NcQuantType kQT = NcQuantType::IQ1_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ4_NL:    { constexpr NcQuantType kQT = NcQuantType::IQ4_NL;    __VA_ARGS__; break; } \
            case NcQuantType::IQ3_S:     { constexpr NcQuantType kQT = NcQuantType::IQ3_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ2_S:     { constexpr NcQuantType kQT = NcQuantType::IQ2_S;     __VA_ARGS__; break; } \
            case NcQuantType::IQ4_XS:    { constexpr NcQuantType kQT = NcQuantType::IQ4_XS;    __VA_ARGS__; break; } \
            case NcQuantType::IQ1_M:     { constexpr NcQuantType kQT = NcQuantType::IQ1_M;     __VA_ARGS__; break; } \
            case NcQuantType::MXFP4_BLK:    { constexpr NcQuantType kQT = NcQuantType::MXFP4_BLK;    __VA_ARGS__; break; } \
            case NcQuantType::NVFP4:        { constexpr NcQuantType kQT = NcQuantType::NVFP4;        __VA_ARGS__; break; } \
            case NcQuantType::Q2_0:         { constexpr NcQuantType kQT = NcQuantType::Q2_0;         __VA_ARGS__; break; } \
            case NcQuantType::RP_Q2:        { constexpr NcQuantType kQT = NcQuantType::RP_Q2;        __VA_ARGS__; break; } \
            case NcQuantType::RP_Q3:        { constexpr NcQuantType kQT = NcQuantType::RP_Q3;        __VA_ARGS__; break; } \
            case NcQuantType::RP_Q4_IQ3S:   { constexpr NcQuantType kQT = NcQuantType::RP_Q4_IQ3S;   __VA_ARGS__; break; } \
            case NcQuantType::RP_Q4_IQ3XXS: { constexpr NcQuantType kQT = NcQuantType::RP_Q4_IQ3XXS; __VA_ARGS__; break; } \
            default: return false; \
        } \
    } while (0)

template <bool SWIGLU_UP>
static inline bool launch_non_t16_unsplit(int qtype, const void* W, const strata::nemochonk::detail::Q81Block* X,
                                          float* Y, int T, int N, int K, cudaStream_t stream) {
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<SWIGLU_UP>(
            static_cast<const uint8_t*>(W), X, Y, T, N, K, stream, /*force_ksplit=*/0);
        return cudaGetLastError() == cudaSuccess;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const auto* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        if (tc == 1) {
            GLIMMER_Q81_DISPATCH(qt, pdl::launch(
                strata::nemochonk::detail::k_glimmer_gemv_q8_1<kQT, 1, 1, 2, SWIGLU_UP>,
                dim3(static_cast<unsigned>((N + 1) / 2)), dim3(64), 0, stream, w, xt, yt, 1, N, K));
        } else {
            GLIMMER_Q81_DISPATCH(qt, pdl::launch(
                strata::nemochonk::detail::k_glimmer_gemv_q8_1<kQT, 3, 1, 4, SWIGLU_UP>,
                dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream, w, xt, yt, tc, N, K));
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static inline bool launch_non_t16_ksplit4(int qtype, const void* W, const strata::nemochonk::detail::Q81Block* X,
                                          float* Y, int T, int N, int K, cudaStream_t stream) {
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
            static_cast<const uint8_t*>(W), X, Y, T, N, K, stream, /*force_ksplit=*/4);
        return cudaGetLastError() == cudaSuccess;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 3) {
        const int tc = (T - t0 < 3) ? (T - t0) : 3;
        const auto* xt = X + static_cast<size_t>(t0) * nb32;
        float* yt = Y + static_cast<size_t>(t0) * N;
        GLIMMER_Q81_DISPATCH(qt, do {
            if constexpr (strata::nemochonk::detail::iq_has_large_smem_ct<kQT>()) {
                if (tc == 1) pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1_ksplit_ldg<kQT, 1, 4, false>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, w, xt, yt, 1, N, K);
                else         pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1_ksplit_ldg<kQT, 3, 4, false>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, w, xt, yt, tc, N, K);
            } else {
                if (tc == 1) pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1_ksplit<kQT, 1, 4, false>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, w, xt, yt, 1, N, K);
                else         pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1_ksplit<kQT, 3, 4, false>, dim3(static_cast<unsigned>(N)), dim3(128), 0, stream, w, xt, yt, tc, N, K);
            }
        } while (0));
    }
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_q8_1(int qtype, const void* W, const void* X_q8_1, float* Y_f32,
                       int K, int N, int T, cudaStream_t stream, bool wide) {
    if (!W || !X_q8_1 || !Y_f32 || K <= 0 || N <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: invalid args qtype=%d K=%d N=%d T=%d\n", qtype, K, N, T);
        return false;
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
            static_cast<const uint8_t*>(W),
            static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1),
            Y_f32, T, N, K, stream);
        return cudaGetLastError() == cudaSuccess;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
            qtype, static_cast<const uint8_t*>(W),
            static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1),
            Y_f32, T, N, K, stream);
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    if (rb == 0 || qtype == 0 || qtype == 1 || qtype == 30) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: unsupported qtype=%d or unaligned K=%d\n", qtype, K);
        return false;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][q8_1] ERROR: unknown qtype=%d\n", qtype);
        return false;
    }
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
    GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(w, x, Y_f32, T, N, K, stream, wide));
    return cudaGetLastError() == cudaSuccess;
}

template <bool SWIGLU_UP>
static inline bool launch_q8_family_unsplit(int qtype, const void* W, const strata::nemochonk::detail::Q81Block* X,
                                            float* Y, int T, int N, int K, cudaStream_t stream) {
    if ((K & 31) != 0) return false;
    if (qtype == kQtRpQ8T16) {
        if ((N & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<SWIGLU_UP>(
            static_cast<const uint8_t*>(W), X, Y, T, N, K, stream, /*force_ksplit=*/0);
        return cudaGetLastError() == cudaSuccess;
    }
    if (qtype == 8) {
        const int nb32 = K >> 5;
        for (int t0 = 0; t0 < T; t0 += 3) {
            const int tc = (T - t0 < 3) ? (T - t0) : 3;
            const auto* xt = X + static_cast<size_t>(t0) * nb32;
            float* yt = Y + static_cast<size_t>(t0) * N;
            if (tc == 1) {
                pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1<NcQuantType::Q8_0, 1, 1, 4, SWIGLU_UP>,
                            dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream,
                            static_cast<const uint8_t*>(W), xt, yt, 1, N, K);
            } else {
                pdl::launch(strata::nemochonk::detail::k_glimmer_gemv_q8_1<NcQuantType::Q8_0, 3, 1, 4, SWIGLU_UP>,
                            dim3(static_cast<unsigned>((N + 3) / 4)), dim3(128), 0, stream,
                            static_cast<const uint8_t*>(W), xt, yt, tc, N, K);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

bool glimmer_gemv_ffn_swiglu_q8_1(int qtype_gate, const void* W_gate,
                                  int qtype_up, const void* W_up,
                                  const void* X_q8_1, float* Y_act,
                                  int K, int N, int T, cudaStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !Y_act || K <= 0 || N <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][swiglu] ERROR: invalid args qg=%d qu=%d K=%d N=%d T=%d\n",
                     qtype_gate, qtype_up, K, N, T);
        return false;
    }
    const size_t rbg = glimmer_qtype_row_bytes(qtype_gate, K);
    const size_t rbu = glimmer_qtype_row_bytes(qtype_up, K);
    if (rbg == 0 || rbu == 0 || qtype_gate == 0 || qtype_gate == 1 || qtype_gate == 30 ||
        qtype_up == 0 || qtype_up == 1 || qtype_up == 30) {
        std::fprintf(stderr, "[glimmer][swiglu] ERROR: unsupported qtypes qg=%d qu=%d (K=%d)\n",
                     qtype_gate, qtype_up, K);
        return false;
    }
    const bool g_t16 = glimmer_is_tile_repack_qtype(qtype_gate);
    const bool u_t16 = glimmer_is_tile_repack_qtype(qtype_up);
    if ((g_t16 && ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0u))) ||
        (u_t16 && ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_up)   & 15u) != 0u)))) {
        return false;
    }
    if ((qtype_gate == kQtRpQ8T16 && ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0u)) ||
        (qtype_up   == kQtRpQ8T16 && ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W_up)   & 15u) != 0u))) {
        return false;
    }
    const auto* x_q = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
    if (g_t16 || u_t16) {
        const bool same_logical = (glimmer_canonical_logical_qtype(qtype_gate) ==
                                   glimmer_canonical_logical_qtype(qtype_up));
        if (g_t16) {
            if (!strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
                    qtype_gate, static_cast<const uint8_t*>(W_gate), x_q, Y_act, T, N, K, stream,
                    same_logical ? 1 : -1)) {
                return false;
            }
        } else if (same_logical) {
            if (!launch_non_t16_unsplit<false>(qtype_gate, W_gate, x_q, Y_act, T, N, K, stream)) return false;
        } else {
            if (!glimmer_gemv_q8_1(qtype_gate, W_gate, X_q8_1, Y_act, K, N, T, stream)) return false;
        }
        if (u_t16) {
            return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<true>(
                qtype_up, static_cast<const uint8_t*>(W_up), x_q, Y_act, T, N, K, stream,
                same_logical ? 1 : -1);
        }
        if (same_logical) {
            return launch_non_t16_unsplit<true>(qtype_up, W_up, x_q, Y_act, T, N, K, stream);
        }
        if (qtype_up == kQtRpQ8T16) {
            strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<true>(
                static_cast<const uint8_t*>(W_up), x_q, Y_act, T, N, K, stream, /*force_ksplit=*/-1);
            return cudaGetLastError() == cudaSuccess;
        }
        NcQuantType qtu_only = NcQuantType::UNKNOWN;
        if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu_only)) return false;
        GLIMMER_Q81_DISPATCH(qtu_only, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, true>(
            static_cast<const uint8_t*>(W_up), x_q, Y_act, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }
    if (qtype_gate == kQtRpQ8T16 || qtype_up == kQtRpQ8T16) {
        const bool both_q8_family = (qtype_gate == 8 || qtype_gate == kQtRpQ8T16) &&
                                    (qtype_up   == 8 || qtype_up   == kQtRpQ8T16);
        if (both_q8_family) {
            // Preserve exact unsplit row-dot reduction order of homogeneous launch_glimmer_ffn_homo_t<Q8_0>
            // across full (62/62) and partial (62/8, 8/62) repacks.
            return launch_q8_family_unsplit<false>(qtype_gate, W_gate, x_q, Y_act, T, N, K, stream) &&
                   launch_q8_family_unsplit<true>(qtype_up, W_up, x_q, Y_act, T, N, K, stream);
        }
        if (qtype_gate == kQtRpQ8T16) {
            NcQuantType qtu_only = NcQuantType::UNKNOWN;
            if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu_only)) return false;
            strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
                static_cast<const uint8_t*>(W_gate), x_q, Y_act, T, N, K, stream, /*force_ksplit=*/-1);
            GLIMMER_Q81_DISPATCH(qtu_only, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, true>(
                static_cast<const uint8_t*>(W_up), x_q, Y_act, T, N, K, stream));
            return cudaGetLastError() == cudaSuccess;
        }
        NcQuantType qtg_only = NcQuantType::UNKNOWN;
        if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg_only)) return false;
        GLIMMER_Q81_DISPATCH(qtg_only, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(
            static_cast<const uint8_t*>(W_gate), x_q, Y_act, T, N, K, stream));
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<true>(
            static_cast<const uint8_t*>(W_up), x_q, Y_act, T, N, K, stream, /*force_ksplit=*/-1);
        return cudaGetLastError() == cudaSuccess;
    }
    NcQuantType qtg = NcQuantType::UNKNOWN, qtu = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg) ||
        !nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu)) {
        return false;
    }
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);

    // Homogeneous fast path: single launch reads X_q8_1 once with dual-row weight MLP.
    if (qtg == qtu) {
        GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_ffn_homo_t<kQT>(wg, wu, x_q, Y_act, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }

    // Specialized 2-launch mixed-QT GSQ-RCO path (zero megakernel, full occupancy & PDL overlap):
    // Pass 1 writes gate into Y_act (L2-resident), Pass 2 dots W_up and fuses SiLU(gate)*up in-place.
    GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(wg, x_q, Y_act, T, N, K, stream));
    GLIMMER_Q81_DISPATCH(qtu, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, true>(wu, x_q, Y_act, T, N, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_ffn_swiglu_to_q8_1(int qtype_gate, const void* W_gate,
                                     int qtype_up, const void* W_up,
                                     const void* X_q8_1, float* Y_f32_tmp,
                                     void* Y_q8_1_out,
                                     int K, int N, int T, cudaStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !Y_q8_1_out || K <= 0 || N <= 0 || T <= 0 || (N & 31) != 0) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: invalid args qg=%d qu=%d K=%d N=%d T=%d\n",
                     qtype_gate, qtype_up, K, N, T);
        return false;
    }
    const size_t rbg = glimmer_qtype_row_bytes(qtype_gate, K);
    const size_t rbu = glimmer_qtype_row_bytes(qtype_up, K);
    if (rbg == 0 || rbu == 0 || qtype_gate == 0 || qtype_gate == 1 || qtype_gate == 30 ||
        qtype_up == 0 || qtype_up == 1 || qtype_up == 30) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: unsupported qtypes qg=%d qu=%d (K=%d)\n",
                     qtype_gate, qtype_up, K);
        return false;
    }
    const bool g_t16 = glimmer_is_tile_repack_qtype(qtype_gate);
    const bool u_t16 = glimmer_is_tile_repack_qtype(qtype_up);
    if ((g_t16 && ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0u))) ||
        (u_t16 && ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_up)   & 15u) != 0u)))) {
        return false;
    }
    if ((qtype_gate == kQtRpQ8T16 && ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0u)) ||
        (qtype_up   == kQtRpQ8T16 && ((K & 31) != 0 || (N & 15) != 0 || (reinterpret_cast<uintptr_t>(W_up)   & 15u) != 0u))) {
        return false;
    }
    const auto* x_q = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
    auto* yq_out = static_cast<strata::nemochonk::detail::Q81Block*>(Y_q8_1_out);
    if (g_t16 || u_t16) {
        if (g_t16 && u_t16 && qtype_gate == qtype_up) {
            return strata::nemochonk::detail::launch_glimmer_ffn_rp_t16_homo_q81(
                qtype_gate, static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
                x_q, yq_out, T, N, K, stream);
        }
        if (!Y_f32_tmp) {
            std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: Y_f32_tmp required for mixed qg=%d qu=%d\n",
                         qtype_gate, qtype_up);
            return false;
        }
        const bool same_logical = (glimmer_canonical_logical_qtype(qtype_gate) ==
                                   glimmer_canonical_logical_qtype(qtype_up));
        if (g_t16) {
            if (!strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
                    qtype_gate, static_cast<const uint8_t*>(W_gate), x_q, Y_f32_tmp, T, N, K, stream,
                    same_logical ? 1 : -1)) {
                return false;
            }
        } else if (same_logical) {
            if (!launch_non_t16_unsplit<false>(qtype_gate, W_gate, x_q, Y_f32_tmp, T, N, K, stream)) return false;
        } else {
            if (!glimmer_gemv_q8_1(qtype_gate, W_gate, X_q8_1, Y_f32_tmp, K, N, T, stream)) return false;
        }
        if (u_t16) {
            return strata::nemochonk::detail::launch_glimmer_ffn_rp_t16_up_q81(
                qtype_up, static_cast<const uint8_t*>(W_up), x_q, Y_f32_tmp, yq_out, T, N, K, stream);
        }
        if (qtype_up == kQtRpQ8T16) {
            strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<true>(
                static_cast<const uint8_t*>(W_up), x_q, Y_f32_tmp, T, N, K, stream, /*force_ksplit=*/0);
            glimmer_quantize_q8_1(Y_f32_tmp, Y_q8_1_out, N, T, stream);
            return cudaGetLastError() == cudaSuccess;
        }
        NcQuantType qtu_only = NcQuantType::UNKNOWN;
        if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu_only)) return false;
        GLIMMER_Q81_DISPATCH(qtu_only, strata::nemochonk::detail::launch_glimmer_ffn_up_q81_t<kQT>(
            static_cast<const uint8_t*>(W_up), x_q, Y_f32_tmp, yq_out, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }
    if (qtype_gate == kQtRpQ8T16 || qtype_up == kQtRpQ8T16) {
        if (!Y_f32_tmp) return false;
        const bool both_q8_family = (qtype_gate == 8 || qtype_gate == kQtRpQ8T16) &&
                                    (qtype_up   == 8 || qtype_up   == kQtRpQ8T16);
        if (both_q8_family) {
            // Match exact unsplit row-dot reduction order of k_glimmer_ffn_swiglu_homo_q81<Q8_0>
            // across full (62/62) and partial (62/8, 8/62) repacks.
            if (!launch_q8_family_unsplit<false>(qtype_gate, W_gate, x_q, Y_f32_tmp, T, N, K, stream)) return false;
            if (!launch_q8_family_unsplit<true>(qtype_up, W_up, x_q, Y_f32_tmp, T, N, K, stream)) return false;
            glimmer_quantize_q8_1(Y_f32_tmp, Y_q8_1_out, N, T, stream);
            return cudaGetLastError() == cudaSuccess;
        }
        if (qtype_gate == kQtRpQ8T16) {
            NcQuantType qtu_only = NcQuantType::UNKNOWN;
            if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu_only)) return false;
            strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
                static_cast<const uint8_t*>(W_gate), x_q, Y_f32_tmp, T, N, K, stream, /*force_ksplit=*/-1);
            GLIMMER_Q81_DISPATCH(qtu_only, strata::nemochonk::detail::launch_glimmer_ffn_up_q81_t<kQT>(
                static_cast<const uint8_t*>(W_up), x_q, Y_f32_tmp, yq_out, T, N, K, stream));
            return cudaGetLastError() == cudaSuccess;
        }
        NcQuantType qtg_only = NcQuantType::UNKNOWN;
        if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg_only)) return false;
        GLIMMER_Q81_DISPATCH(qtg_only, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(
            static_cast<const uint8_t*>(W_gate), x_q, Y_f32_tmp, T, N, K, stream));
        // Mixed launch_glimmer_ffn_up_q81_t uses unsplit row-dots on W_up.
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<true>(
            static_cast<const uint8_t*>(W_up), x_q, Y_f32_tmp, T, N, K, stream, /*force_ksplit=*/0);
        glimmer_quantize_q8_1(Y_f32_tmp, Y_q8_1_out, N, T, stream);
        return cudaGetLastError() == cudaSuccess;
    }
    NcQuantType qtg = NcQuantType::UNKNOWN, qtu = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype_gate), qtg) ||
        !nc_qtype_from_gguf(static_cast<uint32_t>(qtype_up), qtu)) {
        return false;
    }
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);

    if (qtg == qtu) {
        GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_ffn_homo_q81_t<kQT>(wg, wu, x_q, yq_out, T, N, K, stream));
        return cudaGetLastError() == cudaSuccess;
    }
    if (!Y_f32_tmp) {
        std::fprintf(stderr, "[glimmer][swiglu_q81] ERROR: Y_f32_tmp required for mixed qg=%d qu=%d\n",
                     qtype_gate, qtype_up);
        return false;
    }
    GLIMMER_Q81_DISPATCH(qtg, strata::nemochonk::detail::launch_glimmer_gemv_q8_1_t<kQT, false>(wg, x_q, Y_f32_tmp, T, N, K, stream));
    GLIMMER_Q81_DISPATCH(qtu, strata::nemochonk::detail::launch_glimmer_ffn_up_q81_t<kQT>(wu, x_q, Y_f32_tmp, yq_out, T, N, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_pair_q8_1(int qtype, const void* W0, const void* W1,
                            const void* X_q8_1, float* Y0_f32, float* Y1_f32,
                            int K, int N0, int N1, int T, cudaStream_t stream) {
    if (!W0 || !W1 || !X_q8_1 || !Y0_f32 || !Y1_f32 || K <= 0 || N0 <= 0 || N1 <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][pair] ERROR: invalid args qtype=%d K=%d N0=%d N1=%d T=%d\n",
                     qtype, K, N0, N1, T);
        return false;
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || (N0 & 15) != 0 || (N1 & 15) != 0 ||
            (reinterpret_cast<uintptr_t>(W0) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(W1) & 15u) != 0u) {
            return false;
        }
        // Preserve exact unsplit row-dot reduction order of launch_glimmer_gemv_pair_q8_1_t<Q8_0>.
        const auto* x_q = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
            static_cast<const uint8_t*>(W0), x_q, Y0_f32, T, N0, K, stream, /*force_ksplit=*/0);
        strata::nemochonk::detail::launch_glimmer_gemv_rp_q8_t16<false>(
            static_cast<const uint8_t*>(W1), x_q, Y1_f32, T, N1, K, stream, /*force_ksplit=*/0);
        return cudaGetLastError() == cudaSuccess;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        const auto* x_q = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
        return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16_pair(
            qtype, static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x_q, Y0_f32, Y1_f32, T, N0, N1, K, stream);
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    if (rb == 0 || qtype == 0 || qtype == 1 || qtype == 30) {
        std::fprintf(stderr, "[glimmer][pair] ERROR: unsupported qtype=%d or unaligned K=%d\n", qtype, K);
        return false;
    }
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (!nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        return false;
    }
    const auto* w0 = static_cast<const uint8_t*>(W0);
    const auto* w1 = static_cast<const uint8_t*>(W1);
    const auto* x  = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
    GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_pair_q8_1_t<kQT>(w0, w1, x, Y0_f32, Y1_f32, T, N0, N1, K, stream));
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_gemv_qkvg_q8_1(int qtype_q, const void* W_q, int N_q, float* Y_q,
                            int qtype_kv, const void* W_kv, int N_kv, float* Y_kv,
                            int qtype_g, const void* W_g, int N_g, float* Y_g,
                            const void* X_q8_1, int K, int T, cudaStream_t stream) {
    if (!W_q || !W_kv || !W_g || !Y_q || !Y_kv || !Y_g || !X_q8_1 ||
        K <= 0 || N_q <= 0 || N_kv <= 0 || N_g <= 0 || T <= 0) {
        std::fprintf(stderr, "[glimmer][qkvg] ERROR: invalid args K=%d Nq=%d Nkv=%d Ng=%d T=%d\n",
                     K, N_q, N_kv, N_g, T);
        return false;
    }
    const bool q_t16  = glimmer_is_tile_repack_qtype(qtype_q);
    const bool kv_t16 = glimmer_is_tile_repack_qtype(qtype_kv);
    const bool g_t16  = glimmer_is_tile_repack_qtype(qtype_g);
    if ((q_t16  && ((K & 255) != 0 || (N_q  & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_q)  & 15u) != 0u))) ||
        (kv_t16 && ((K & 255) != 0 || (N_kv & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_kv) & 15u) != 0u))) ||
        (g_t16  && ((K & 255) != 0 || (N_g  & 15) != 0 || ((reinterpret_cast<uintptr_t>(W_g)  & 15u) != 0u)))) {
        return false;
    }
    const auto* x_q = static_cast<const strata::nemochonk::detail::Q81Block*>(X_q8_1);
    const int cq  = glimmer_canonical_logical_qtype(qtype_q);
    const int ckv = glimmer_canonical_logical_qtype(qtype_kv);
    const int cg  = glimmer_canonical_logical_qtype(qtype_g);
    // Preserve exact 1-wave Q/G + 4-wave KV reduction schedule of launch_glimmer_gemv_triple_q8_1_t
    // across full and partial RP_T16_* / RP_Q8_T16 repacks of logically homogeneous triples.
    if (cq == cg && cq == ckv && (q_t16 || kv_t16 || g_t16 || qtype_q == kQtRpQ8T16 || qtype_kv == kQtRpQ8T16 || qtype_g == kQtRpQ8T16) &&
        N_q == N_g && N_kv <= 1024 && K >= 1024) {
        if (qtype_q == qtype_g) {
            if (!glimmer_gemv_pair_q8_1(qtype_q, W_q, W_g, X_q8_1, Y_q, Y_g, K, N_q, N_g, T, stream)) return false;
        } else {
            auto run_qg = [&](int qt, bool is_t16, const void* Wp, float* Yp, int Np) -> bool {
                if (is_t16) {
                    return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
                        qt, static_cast<const uint8_t*>(Wp), x_q, Yp, T, Np, K, stream, /*force_wh=*/1);
                }
                return launch_non_t16_unsplit<false>(qt, Wp, x_q, Yp, T, Np, K, stream);
            };
            if (!run_qg(qtype_q, q_t16, W_q, Y_q, N_q)) return false;
            if (!run_qg(qtype_g, g_t16, W_g, Y_g, N_g)) return false;
        }
        if (kv_t16) {
            return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
                qtype_kv, static_cast<const uint8_t*>(W_kv), x_q, Y_kv, T, N_kv, K, stream, /*force_wh=*/4);
        }
        return launch_non_t16_ksplit4(qtype_kv, W_kv, x_q, Y_kv, T, N_kv, K, stream);
    }
    if (qtype_q == qtype_g && qtype_q == qtype_kv && qtype_q != kQtRpQ8T16 && !q_t16 && N_q == N_g && N_kv <= 1024 && K >= 1024) {
        const size_t rb = glimmer_qtype_row_bytes(qtype_q, K);
        NcQuantType qt = NcQuantType::UNKNOWN;
        if (rb != 0 && qtype_q != 0 && qtype_q != 1 && qtype_q != 30 &&
            nc_qtype_from_gguf(static_cast<uint32_t>(qtype_q), qt)) {
            const auto* wq  = static_cast<const uint8_t*>(W_q);
            const auto* wkv = static_cast<const uint8_t*>(W_kv);
            const auto* wg  = static_cast<const uint8_t*>(W_g);
            GLIMMER_Q81_DISPATCH(qt, strata::nemochonk::detail::launch_glimmer_gemv_triple_q8_1_t<kQT>(wq, wkv, wg, x_q, Y_q, Y_kv, Y_g, T, N_q, N_kv, K, stream));
            return cudaGetLastError() == cudaSuccess;
        }
        return false;
    }
    if (qtype_q == qtype_g) {
        return glimmer_gemv_pair_q8_1(qtype_q, W_q, W_g, X_q8_1, Y_q, Y_g, K, N_q, N_g, T, stream) &&
               glimmer_gemv_q8_1(qtype_kv, W_kv, X_q8_1, Y_kv, K, N_kv, T, stream);
    }
    if (cq == cg &&
        (q_t16 || g_t16 || qtype_q == kQtRpQ8T16 || qtype_g == kQtRpQ8T16)) {
        auto run_qg = [&](int qt, bool is_t16, const void* Wp, float* Yp, int Np) -> bool {
            if (is_t16) {
                return strata::nemochonk::detail::launch_glimmer_gemv_rp_t16<false>(
                    qt, static_cast<const uint8_t*>(Wp), x_q, Yp, T, Np, K, stream, /*force_wh=*/1);
            }
            return launch_non_t16_unsplit<false>(qt, Wp, x_q, Yp, T, Np, K, stream);
        };
        return run_qg(qtype_q, q_t16, W_q, Y_q, N_q) &&
               run_qg(qtype_g, g_t16, W_g, Y_g, N_g) &&
               glimmer_gemv_q8_1(qtype_kv, W_kv, X_q8_1, Y_kv, K, N_kv, T, stream);
    }
    return glimmer_gemv_q8_1(qtype_q, W_q, X_q8_1, Y_q, K, N_q, T, stream) &&
           glimmer_gemv_q8_1(qtype_kv, W_kv, X_q8_1, Y_kv, K, N_kv, T, stream) &&
           glimmer_gemv_q8_1(qtype_g, W_g, X_q8_1, Y_g, K, N_g, T, stream);
}

#undef GLIMMER_Q81_DISPATCH

bool glimmer_dequant_tile_bf16(int qtype, const void* W, __nv_bfloat16* dst,
                               int row0, int n_rows, int K, cudaStream_t stream) {
    if (!W || !dst || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_bf16] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        return strata::nemochonk::detail::launch_dequant_rp_t16<__nv_bfloat16>(
            qtype, static_cast<const uint8_t*>(W), dst, row0, n_rows, K, stream);
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
        const int nb32 = K >> 5;
        const int64_t total_blks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nb32);
        strata::nemochonk::detail::k_dequant_rp_q8_t16<__nv_bfloat16><<<static_cast<unsigned>((total_blks + 7) / 8), 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), dst, row0, n_rows, nb32);
        return cudaGetLastError() == cudaSuccess;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_bf16] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

bool glimmer_dequant_tile_fp16(int qtype, const void* W, __half* dst,
                               int row0, int n_rows, int K, cudaStream_t stream) {
    if (!W || !dst || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_fp16] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        return strata::nemochonk::detail::launch_dequant_rp_t16<__half>(
            qtype, static_cast<const uint8_t*>(W), dst, row0, n_rows, K, stream);
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
        const int nb32 = K >> 5;
        const int64_t total_blks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nb32);
        strata::nemochonk::detail::k_dequant_rp_q8_t16<__half><<<static_cast<unsigned>((total_blks + 7) / 8), 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), dst, row0, n_rows, nb32);
        return cudaGetLastError() == cudaSuccess;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_fp16] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

bool glimmer_dequant_tile_f32(int qtype, const void* W, float* dst,
                              int row0, int n_rows, int K, cudaStream_t stream) {
    if (!W || !dst || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_f32] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        return strata::nemochonk::detail::launch_dequant_rp_t16<float>(
            qtype, static_cast<const uint8_t*>(W), dst, row0, n_rows, K, stream);
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
        const int nb32 = K >> 5;
        const int64_t total_blks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nb32);
        strata::nemochonk::detail::k_dequant_rp_q8_t16<float><<<static_cast<unsigned>((total_blks + 7) / 8), 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), dst, row0, n_rows, nb32);
        return cudaGetLastError() == cudaSuccess;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_f32] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<float>(qt, src, dst, total_elems, stream);
}

bool glimmer_dequant_tile_fp8_e4m3(int qtype, const void* W, uint8_t* dst_fp8,
                                   float* dst_scale_or_null, int row0, int n_rows,
                                   int K, float fixed_scale, cudaStream_t stream) {
    if (!W || !dst_fp8 || row0 < 0 || n_rows <= 0 || K <= 0) {
        std::fprintf(stderr, "[glimmer][deq_fp8] ERROR: invalid args qtype=%d row0=%d n_rows=%d K=%d\n",
                     qtype, row0, n_rows, K);
        return false;
    }
    if (glimmer_is_tile_repack_qtype(qtype)) {
        const float scale = (fixed_scale > 0.0f) ? fixed_scale : 32.0f;
        return strata::nemochonk::detail::launch_dequant_rp_t16<uint8_t>(
            qtype, static_cast<const uint8_t*>(W), dst_fp8, row0, n_rows, K, stream, scale, dst_scale_or_null);
    }
    if (qtype == kQtRpQ8T16) {
        if ((K & 31) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
        const float scale = (fixed_scale > 0.0f) ? fixed_scale : 32.0f;
        const int nb32 = K >> 5;
        const int64_t total_blks = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nb32);
        strata::nemochonk::detail::k_dequant_rp_q8_t16<uint8_t><<<static_cast<unsigned>((total_blks + 7) / 8), 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), dst_fp8, row0, n_rows, nb32, scale, dst_scale_or_null);
        return cudaGetLastError() == cudaSuccess;
    }
    const size_t rb = glimmer_qtype_row_bytes(qtype, K);
    NcQuantType qt = NcQuantType::UNKNOWN;
    if (rb == 0 || !nc_qtype_from_gguf(static_cast<uint32_t>(qtype), qt)) {
        std::fprintf(stderr, "[glimmer][deq_fp8] ERROR: unsupported qtype=%d or K=%d\n", qtype, K);
        return false;
    }
    const float scale = (fixed_scale > 0.0f) ? fixed_scale : 32.0f;
    const uint8_t* src = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * rb;
    const int64_t total_elems = static_cast<int64_t>(n_rows) * static_cast<int64_t>(K);
    return strata::nemochonk::detail::launch_dequant_t<uint8_t>(qt, src, dst_fp8, total_elems, stream, scale, dst_scale_or_null);
}

void glimmer_widen_bf16_tile_f16(const uint16_t* src_bf16, __half* dst_f16,
                                 int64_t n, cudaStream_t stream) {
    if (!src_bf16 || !dst_f16 || n <= 0) return;
    if (((reinterpret_cast<uintptr_t>(src_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f16)  & 7u) == 0u)) {
        const int64_t n4 = (n + 3) / 4;
        const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f16_vec<<<blocks, 256, 0, stream>>>(src_bf16, dst_f16, n);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f16_scalar<<<blocks, 256, 0, stream>>>(src_bf16, dst_f16, n);
    }
}

void glimmer_widen_bf16_tile_f32(const uint16_t* src_bf16, float* dst_f32,
                                 int64_t n, cudaStream_t stream) {
    if (!src_bf16 || !dst_f32 || n <= 0) return;
    if (((reinterpret_cast<uintptr_t>(src_bf16) & 7u)  == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f32)  & 15u) == 0u)) {
        const int64_t n4 = (n + 3) / 4;
        const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f32_vec<<<blocks, 256, 0, stream>>>(src_bf16, dst_f32, n);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        strata::nemochonk::detail::k_widen_bf16_u16_to_f32_scalar<<<blocks, 256, 0, stream>>>(src_bf16, dst_f32, n);
    }
}

bool glimmer_repack_iq_gpu(int src_qtype, const void* src_W, int dst_qtype, void* dst_W,
                           int K, int N, cudaStream_t stream) {
    if (!src_W || !dst_W || K <= 0 || N <= 0 || (K & 255) != 0) return false;
    if (glimmer_repack_target_qtype(src_qtype) != dst_qtype) return false;
    const int64_t nsb = static_cast<int64_t>(N) * static_cast<int64_t>(K >> 8);
    const unsigned blocks = static_cast<unsigned>((nsb + 255) / 256);
    const auto* src = static_cast<const uint8_t*>(src_W);
    auto* dst = static_cast<uint8_t*>(dst_W);
    using namespace strata::nemochonk::detail;
    switch (src_qtype) {
        case 19: k_repack_iq1s_to_rp_q2<<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 29: k_repack_iq1m_to_rp_q2<<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 16: k_repack_iq2_to_rp_q3<16><<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 17: k_repack_iq2_to_rp_q3<17><<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 22: k_repack_iq2_to_rp_q3<22><<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 21: k_repack_iq3s_to_rp_q4<<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        case 18: k_repack_iq3xxs_to_rp_q4<<<blocks, 256, 0, stream>>>(src, dst, nsb); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_repack_q8_t16_gpu(const void* src_W, void* dst_W, int K, int N, cudaStream_t stream) {
    if (!src_W || !dst_W || K <= 0 || N <= 0 || (K & 31) != 0 || (N & 15) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(dst_W) & 15u) != 0u) return false;
    const int nb32 = K >> 5;
    const int n_tiles = N >> 4;
    const int64_t total_jobs = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(nb32) * 16LL;
    const unsigned blocks = static_cast<unsigned>((total_jobs + 255) / 256);
    strata::nemochonk::detail::k_repack_q8_0_to_t16<<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(src_W), static_cast<uint8_t*>(dst_W), nb32, n_tiles);
    return cudaGetLastError() == cudaSuccess;
}

bool glimmer_repack_t16_gpu(int src_qtype, const void* src_W, int dst_qtype, void* dst_W,
                            int K, int N, cudaStream_t stream) {
    if (!src_W || !dst_W || K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(dst_W) & 15u) != 0u) return false;
    if (glimmer_tile_repack_target_qtype(src_qtype) != dst_qtype) return false;
    const int nsb = K >> 8;
    const int n_tiles = N >> 4;
    const int64_t total_jobs = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(nsb) * 16LL;
    const unsigned blocks = static_cast<unsigned>((total_jobs + 255) / 256);
    const auto* src = static_cast<const uint8_t*>(src_W);
    auto* dst = static_cast<uint8_t*>(dst_W);
    using namespace strata::nemochonk::detail;
    switch (src_qtype) {
        case 19: k_repack_t16<19><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 29: k_repack_t16<29><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 50: k_repack_t16<50><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 16: k_repack_t16<16><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 17: k_repack_t16<17><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 22: k_repack_t16<22><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 51: k_repack_t16<51><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 21: k_repack_t16<21><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 52: k_repack_t16<52><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 18: k_repack_t16<18><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 53: k_repack_t16<53><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 11: k_repack_t16<11><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 10: k_repack_t16<10><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 12: k_repack_t16<12><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        case 23: k_repack_t16<23><<<blocks, 256, 0, stream>>>(src, dst, nsb, n_tiles); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::glimmer
