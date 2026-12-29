#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int64_t slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else if constexpr (KV_FMT == 4) {
        // Q4_1 (KV_FMT == 4): per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    } else {
        // NVFP4 (KV_FMT == 5): 1x16 E2M1 + OCP E4M3FN scale (9 B/blk, 72 B/head, 144 B/tok for n_kv=2)
        const int stride = (n_kv * D / 16) * 9;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 4;
        const int loc = elem_off & 15;
        const uint8_t* blk = row + grp * 9;
        const uint32_t u = static_cast<uint32_t>(__ldg(blk) & 0x7Fu);
        const uint32_t exp = (u >> 3) & 0xFu;
        const uint32_t man = u & 0x7u;
        const float sc = (exp == 0u)
            ? (static_cast<float>(man) * (1.0f / 512.0f))
            : __uint_as_float(((exp + 120u) << 23) | (man << 20));
        const uint8_t qb = __ldg(blk + 1 + (loc >> 1));
        const uint32_t nib = (loc & 1) ? (qb >> 4) : (qb & 0x0Fu);
        const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
        const float v = static_cast<float>(mag2) * (0.5f * sc);
        return (nib & 8u) ? -v : v;
    }
}

// Vectorized 4-element KV dequantizer (d0 must be a multiple of 4 in 0..124).
// Cuts loop iterations 4x, coalesces Q8_0/Q4_1/FP16/NVFP4 memory loads, and shares scale decodes.
template <int KV_FMT>
__device__ __forceinline__ void load_kv_vec4(
    const void* __restrict__ cache, int64_t slot, int kv_h, int d0, int n_kv, float4& out) {
    constexpr int D = 128;
    const int elem0 = kv_h * D + d0;
    if constexpr (KV_FMT == 0) {
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + elem0;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        out = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row + elem0));
        const int grp = elem0 >> 5;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2))));
        out = make_float4(
            static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * sc);
    } else if constexpr (KV_FMT == 4) {
        // Q4_1: 20 B per 32-elem block (__half2 dm + uint32_t qs[4], 4-byte aligned!)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 5;
        const int loc = elem0 & 31;
        const uint8_t* blk = row + grp * 20;
        const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_u));
        const int w_idx = (loc & 15) >> 2;
        const uint32_t qword = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
        const uint32_t q = (loc >= 16) ? (qword >> 4) : qword;
        out = make_float4(
            fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
    } else if constexpr (KV_FMT == 5) {
        // NVFP4: 9 B per 16-elem block (byte 0: E4M3FN scale, bytes 1..8: 16 E2M1 nibbles)
        const int stride = (n_kv * D / 16) * 9;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 4;
        const int loc = elem0 & 15;
        const uint8_t* blk = row + grp * 9;
        const uint32_t u = static_cast<uint32_t>(__ldg(blk) & 0x7Fu);
        const uint32_t exp = (u >> 3) & 0xFu;
        const uint32_t man = u & 0x7u;
        const float half_s = 0.5f * ((exp == 0u)
            ? (static_cast<float>(man) * (1.0f / 512.0f))
            : __uint_as_float(((exp + 120u) << 23) | (man << 20)));
        const uint8_t b0 = __ldg(blk + 1 + (loc >> 1));
        const uint8_t b1 = __ldg(blk + 2 + (loc >> 1));
        auto deq = [&](uint32_t nib) -> float {
            const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
            const float v = static_cast<float>(mag2) * half_s;
            return (nib & 8u) ? -v : v;
        };
        out = make_float4(deq(b0 & 0xFu), deq(b0 >> 4), deq(b1 & 0xFu), deq(b1 >> 4));
    } else {
        out = make_float4(
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 0, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 1, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 2, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 3, n_kv));
    }
}

// Direct packed FP16 (uint2 = 4 x _Float16) KV dequantizer for Q4_1/FP16/Q8_0/NVFP4.
// For Q4_1: unpacks 4 nibbles via v_perm_b32(0x64646464u) + packed v_pk_fma_f16 (zero float4 round-trip!).
using fa_h2_t = _Float16 __attribute__((ext_vector_type(2)));

template <int KV_FMT>
__device__ __forceinline__ uint2 load_kv_vec4_h2(
    const void* __restrict__ cache, int64_t slot, int kv_h, int d0, int n_kv) {
    constexpr int D = 128;
    const int elem0 = kv_h * D + d0;
    if constexpr (KV_FMT == 0) {
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + elem0;
        return __ldg(reinterpret_cast<const uint2*>(p));
    } else if constexpr (KV_FMT == 1) {
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const uint32_t u4 = __ldg(reinterpret_cast<const uint32_t*>(row + elem0)) ^ 0x80808080u;
        const int grp = elem0 >> 5;
        const _Float16 sc = __builtin_bit_cast(_Float16, __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2)));
        const fa_h2_t sc2 = {sc, sc};
        const fa_h2_t off = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
        const fa_h2_t h0 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, u4, 0x07010700u)) + off) * sc2;
        const fa_h2_t h1 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, u4, 0x07030702u)) + off) * sc2;
        return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    } else if constexpr (KV_FMT == 4) {
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 5;
        const int loc = elem0 & 31;
        const uint8_t* blk = row + grp * 20;
        const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const fa_h2_t dm = __builtin_bit_cast(fa_h2_t, dm_u);
        const fa_h2_t sc2 = {dm[0], dm[0]};
        const fa_h2_t mn2 = {dm[1], dm[1]};
        const fa_h2_t off = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const int w_idx = (loc & 15) >> 2;
        const uint32_t qword = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
        const uint32_t q = ((loc >= 16) ? (qword >> 4) : qword) & 0x0F0F0F0Fu;
        const fa_h2_t h0 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, q, 0x07010700u)) + off) * sc2 + mn2;
        const fa_h2_t h1 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, q, 0x07030702u)) + off) * sc2 + mn2;
        return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    } else {
        float4 vf;
        load_kv_vec4<KV_FMT>(cache, slot, kv_h, d0, n_kv, vf);
        const __half2 h0 = __floats2half2_rn(vf.x, vf.y);
        const __half2 h1 = __floats2half2_rn(vf.z, vf.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__device__ __forceinline__ uint32_t sanitize_h2_finite(uint32_t h2) {
    const uint32_t lo = ((h2 & 0x7C00u) == 0x7C00u) ? 0u : (h2 & 0xFFFFu);
    const uint32_t hi = ((h2 & 0x7C000000u) == 0x7C000000u) ? 0u : (h2 & 0xFFFF0000u);
    return lo | hi;
}

__device__ __forceinline__ void store_kv_tile_h2(
    _Float16 (&s_k)[16][136], _Float16 (&s_vt)[128][24],
    int kt, int d0, uint2 ku, uint2 vu) {
    *reinterpret_cast<uint2*>(&s_k[kt][d0]) = ku;
    const fa_h2_t vh0 = __builtin_bit_cast(fa_h2_t, sanitize_h2_finite(vu.x));
    const fa_h2_t vh1 = __builtin_bit_cast(fa_h2_t, sanitize_h2_finite(vu.y));
    s_vt[d0 + 0][kt] = vh0[0];
    s_vt[d0 + 1][kt] = vh0[1];
    s_vt[d0 + 2][kt] = vh1[0];
    s_vt[d0 + 3][kt] = vh1[1];
}

inline bool env_attn_kv_prefetch() {
    static const bool enabled = []() {
        const char* e = std::getenv("GLIMMER_ATTN_KV_PREFETCH");
        return e && *e && std::atoi(e) != 0;
    }();
    return enabled;
}

// Wave32 FP16 WMMA FlashAttention-2 Prefill:
//   Grid: ((T + 3) / 4, n_kv), Block: 128 threads (4 waves = 4 query tokens x 16 Q heads each).
//   Static LDS: s_k[16][136] (4.35 KiB) + s_vt[128][24] (6.14 KiB) + s_p[4][16][24] (3.07 KiB) = 13.6 KiB!
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // Shared KV tiles + per-wave probability staging (13.6 KiB total LDS << 64 KiB!)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] into FP16 WMMA fragments (8 fragments per lane, zero LDS!)
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    // Online softmax state for the 8 heads owned by this lane half (h = wmma_d_row(i, hi)).
    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];  // 8 tiles of 16 output dims -> full 128 head_dim!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        // Cooperatively load K_TILE x 128 K and transposed V into LDS via packed FP16 load_kv_vec4_h2.
        const int d0 = lane << 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kt = wave + i * 4;
            const int kp = k0 + kt;
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if (kp <= max_k_block) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                ku = load_kv_vec4_h2<KV_FMT>(cache_k, slot, kv_h, d0, n_kv);
                vu = load_kv_vec4_h2<KV_FMT>(cache_v, slot, kv_h, d0, n_kv);
            }
            store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP online softmax -> stage P into s_p[wave][h][l16]
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -1e29f) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -1e29f) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P[h, 0..15] * V[0..15, d]
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

// Wave32 FP16 WMMA Split-KV GQA-16 Decode/Verify Attention (Stage 1, T = 2..16, head_dim=128).
// Pairs with existing launch_gqa_split_reduce (natural-log part_m, unnormalized part_l & part_o).
// Grid: ((T + 3) / 4, n_kv, num_splits), Block: 128 (4 waves = 4 query rows x 16 GQA heads each).
// Static LDS: 13.6 KiB (identical to prefill FA2). Eliminates per-key Wave32 shuffles and cuts
// KV reads by 2x vs scalar kRowTile=2 split attention on long-context (32K-128K) DFlash-2 verify.
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_split_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits, int split_stride,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;
    const int sp = static_cast<int>(blockIdx.z);
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const bool has_tree = (d_tree_mask != nullptr || d_tree_depth != nullptr);
    const int min_k_block = (sw_win > 0)
        ? max(0, (has_tree ? pos0 : (pos0 + row_base)) - sw_win + 1)
        : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int n_pos_tile = max(0, max_k_block - min_k_block + 1);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = min_k_block + sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, max_k_block + 1); // exclusive

    if (sp_start >= sp_end) {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int my_depth = (row_ok && d_tree_depth != nullptr) ? d_tree_depth[row] : row;
    const uint16_t my_tmask = (row_ok && d_tree_mask != nullptr) ? d_tree_mask[row] : 0u;
    const int my_k_start = (sw_win > 0) ? max(0, (pos0 + my_depth) - sw_win + 1) : 0;

    for (int k0 = sp_start; k0 < sp_end; k0 += K_TILE) {
        const int d0 = lane << 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kt = wave + i * 4;
            const int kp = k0 + kt;
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if (kp < sp_end) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                ku = load_kv_vec4_h2<KV_FMT>(cache_k, slot, kv_h, d0, n_kv);
                vu = load_kv_vec4_h2<KV_FMT>(cache_v, slot, kv_h, d0, n_kv);
            }
            store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            bool k_valid = (kp_lane < sp_end) && (kp_lane >= my_k_start) && (kp_lane <= my_abs);
            if (k_valid && d_tree_mask != nullptr && kp_lane >= pos0) {
                const int tb = kp_lane - pos0;
                k_valid = (tb >= 0 && tb < 16 && (((my_tmask >> tb) & 1u) != 0u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)sw_mask; (void)scale; (void)num_splits; (void)split_stride;
    (void)d_tree_mask; (void)d_tree_depth;
#endif
}

// Phase 3: Wave32 FP16 WMMA Q_WAVES=16 Solo Split-KV GQA-16 Decode/Verify Attention (T = 5..16).
// Eliminates 4.0x redundant KV cache reads vs Q_WAVES=4 (1 CTA per (kv_h, sp), 512 threads = 16 waves!).
// Static LDS: 22.25 KiB (0 spills). Includes on-GPU eff_splits pruning so short prompts skip empty splits!
template <int KV_FMT, bool PREFETCH = false>
__global__ void __launch_bounds__(512) k_hip_flash_split_gqa16_wmma_w16(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits, int split_stride, bool use_eff_splits,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row = wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;
    const int sp = static_cast<int>(blockIdx.z);
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const int min_k_block = (sw_win > 0) ? max(0, pos0 - sw_win + 1) : 0;
    const int max_k_block = pos0 + T - 1;
    const int n_pos_tile  = max(0, max_k_block - min_k_block + 1);
    const int eff_sp      = use_eff_splits ? max(1, min(num_splits, (n_pos_tile + 127) >> 7)) : num_splits;
    const int chunk_sz    = (n_pos_tile + eff_sp - 1) / eff_sp;
    const int sp_start    = (sp < eff_sp) ? (min_k_block + sp * chunk_sz) : (max_k_block + 1);
    const int sp_end      = min(sp_start + chunk_sz, max_k_block + 1);

    if (sp_start >= sp_end) {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int my_depth = (row_ok && d_tree_depth != nullptr) ? d_tree_depth[row] : row;
    const uint16_t my_tmask = (row_ok && d_tree_mask != nullptr) ? d_tree_mask[row] : 0u;
    const int my_k_start = (sw_win > 0) ? max(0, (pos0 + my_depth) - sw_win + 1) : 0;
    const int d0 = lane << 2;

    auto fetch_solo_tile = [&](int k_base, uint2& out_k, uint2& out_v) {
        out_k = make_uint2(0u, 0u);
        out_v = make_uint2(0u, 0u);
        const int kp = k_base + wave;
        if (kp < sp_end) {
            const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
            out_k = load_kv_vec4_h2<KV_FMT>(cache_k, slot, kv_h, d0, n_kv);
            out_v = load_kv_vec4_h2<KV_FMT>(cache_v, slot, kv_h, d0, n_kv);
        }
    };

    uint2 ku = make_uint2(0u, 0u);
    uint2 vu = make_uint2(0u, 0u);
    if constexpr (PREFETCH) {
        if (sp_start < sp_end) fetch_solo_tile(sp_start, ku, vu);
    }

    for (int k0 = sp_start; k0 < sp_end; k0 += K_TILE) {
        if constexpr (!PREFETCH) {
            fetch_solo_tile(k0, ku, vu);
        }
        store_kv_tile_h2(s_k, s_vt, wave, d0, ku, vu);
        hip_dev::lds_barrier();
        if constexpr (PREFETCH) {
            if (k0 + K_TILE < sp_end) fetch_solo_tile(k0 + K_TILE, ku, vu);
        }

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            bool k_valid = (kp_lane < sp_end) && (kp_lane >= my_k_start) && (kp_lane <= my_abs);
            if (k_valid && d_tree_mask != nullptr && kp_lane >= pos0) {
                const int tb = kp_lane - pos0;
                k_valid = (tb >= 0 && tb < 16 && (((my_tmask >> tb) & 1u) != 0u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)sw_mask; (void)scale; (void)num_splits; (void)split_stride; (void)use_eff_splits;
    (void)d_tree_mask; (void)d_tree_depth;
#endif
}

// Wave32 FP16 WMMA Paged/SWA Split-KV GQA-16 Batched Decode/Verify Attention (Stage 1).
// Each workgroup (blockIdx.x = group g, blockIdx.y = kv_h, blockIdx.z = split sp) processes
// up to Q_WAVES=4 contiguous query rows [row0 .. row0 + glen - 1] belonging to ONE slot at
// positions [pos0 .. pos0 + glen - 1], sharing EVERY K/V page load across all glen rows!
// Pairs with launch_gqa_split_reduce(..., attn_gate) for 100% CU saturation up to 512K context.
template <int KV_FMT, bool IS_SWA>
__global__ void __launch_bounds__(128) k_hip_paged_flash_split_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_group_slots,
    const int* __restrict__ d_group_pos0,
    const int* __restrict__ d_group_row0,
    const int* __restrict__ d_group_len,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int sw_win, int swa_cap, int sw_mask,
    float scale, int num_splits, int split_stride, bool use_eff_splits = true,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int g    = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int sp   = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);
    const int h_base = kv_h * GQA;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const int slot = d_group_slots[g];
    const int pos0 = d_group_pos0[g];
    const int row0 = d_group_row0[g];
    const int glen = min(d_group_len[g], Q_WAVES);
    const int row  = row0 + wave;
    const bool row_ok = (wave < glen);

    auto write_empty = [&]() {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
    };

    const bool has_tree = (d_tree_mask != nullptr || d_tree_depth != nullptr);
    if (slot < 0 || pos0 < 0 || glen <= 0 ||
        (has_tree && (pos0 < row0 || row0 < 0 || row0 + glen > 16))) {
        write_empty();
        return;
    }

    const int tree_pos0   = has_tree ? (pos0 - row0) : pos0;
    const int min_k_block = (sw_win > 0) ? max(0, tree_pos0 - sw_win + 1) : 0;
    const int max_k_block = pos0 + glen - 1;
    const int n_pos_tile  = max(0, max_k_block - min_k_block + 1);
    const int eff_sp      = use_eff_splits ? max(1, min(num_splits, (n_pos_tile + 127) >> 7)) : num_splits;
    const int chunk_sz    = (n_pos_tile + eff_sp - 1) / eff_sp;
    const int sp_start    = (sp < eff_sp) ? (min_k_block + sp * chunk_sz) : (max_k_block + 1);
    const int sp_end      = min(sp_start + chunk_sz, max_k_block + 1);

    if (sp_start >= sp_end) {
        write_empty();
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + wave;
    const int my_abs_depth = (row_ok && d_tree_depth != nullptr) ? (tree_pos0 + d_tree_depth[row]) : my_abs;
    const uint16_t my_tmask = (row_ok && d_tree_mask != nullptr) ? d_tree_mask[row] : 0u;
    const int my_k_start = (sw_win > 0) ? max(0, my_abs_depth - sw_win + 1) : 0;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    for (int k0 = sp_start; k0 < sp_end; k0 += K_TILE) {
        const int d0 = lane << 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kt = wave + i * 4;
            const int kp = k0 + kt;
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if (kp < sp_end) {
                int64_t phys_tok = -1;
                if constexpr (IS_SWA) {
                    const int rslot = fa_sw_slot(kp, swa_cap, sw_mask);
                    phys_tok = static_cast<int64_t>(slot) * static_cast<int64_t>(swa_cap) + rslot;
                } else {
                    const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
                    const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
                    const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
                    if (phys_page >= 0) {
                        phys_tok = static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off;
                    }
                }
                if (phys_tok >= 0) {
                    ku = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
                    vu = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
                }
            }
            store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            bool k_valid = (kp_lane < sp_end) && (kp_lane >= my_k_start) && (kp_lane <= my_abs);
            if (k_valid && d_tree_mask != nullptr && kp_lane >= tree_pos0) {
                const int tb = kp_lane - tree_pos0;
                k_valid = (tb >= 0 && tb < 16 && (((my_tmask >> tb) & 1u) != 0u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_group_slots; (void)d_group_pos0; (void)d_group_row0; (void)d_group_len;
    (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)n_head; (void)n_kv; (void)sw_win; (void)swa_cap; (void)sw_mask;
    (void)scale; (void)num_splits; (void)split_stride; (void)use_eff_splits;
    (void)d_tree_mask; (void)d_tree_depth;
#endif
}

// Wave32 FP16 WMMA Paged/SWA Split-KV GQA-16 Decode/Verify Attention — Wide Q_WAVES=16 variant.
// Used for single-slot (B=1, T=5..16) and dual-slot (B=2, V=5..8) paged verification so all rows
// of a slot share ONE cooperative K/V load (4x less KV traffic on B=1, 2x less on B=2!).
// Grid: (n_groups, n_kv, num_splits), Block: 512 (16 waves), Static LDS: 22.25 KiB.
template <int KV_FMT, bool IS_SWA, bool PREFETCH = false>
__global__ void __launch_bounds__(512) k_hip_paged_flash_split_gqa16_wmma_w16(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_group_slots,
    const int* __restrict__ d_group_pos0,
    const int* __restrict__ d_group_row0,
    const int* __restrict__ d_group_len,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int page_size,
    int n_head, int n_kv, int sw_win, int swa_cap, int sw_mask,
    float scale, int num_splits, int split_stride, bool use_eff_splits = true,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const int32_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_TILE = 16;

    const int g    = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int sp   = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);
    const int h_base = kv_h * GQA;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const int slot = d_group_slots[g];
    const int pos0 = d_group_pos0[g];
    const int row0 = d_group_row0[g];
    const int glen = min(d_group_len[g], Q_WAVES);
    const int row  = row0 + wave;
    const bool row_ok = (wave < glen);

    auto write_empty = [&]() {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
    };

    const bool has_tree = (d_tree_mask != nullptr || d_tree_depth != nullptr);
    if (slot < 0 || pos0 < 0 || glen <= 0 ||
        (has_tree && (pos0 < row0 || row0 < 0 || row0 + glen > 16))) {
        write_empty();
        return;
    }

    const int tree_pos0   = has_tree ? (pos0 - row0) : pos0;
    const int min_k_block = (sw_win > 0) ? max(0, tree_pos0 - sw_win + 1) : 0;
    const int max_k_block = pos0 + glen - 1;
    const int n_pos_tile  = max(0, max_k_block - min_k_block + 1);
    const int eff_sp      = use_eff_splits ? max(1, min(num_splits, (n_pos_tile + 127) >> 7)) : num_splits;
    const int chunk_sz    = (n_pos_tile + eff_sp - 1) / eff_sp;
    const int sp_start    = (sp < eff_sp) ? (min_k_block + sp * chunk_sz) : (max_k_block + 1);
    const int sp_end      = min(sp_start + chunk_sz, max_k_block + 1);

    if (sp_start >= sp_end) {
        write_empty();
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + wave;
    const int my_abs_depth = (row_ok && d_tree_depth != nullptr) ? (tree_pos0 + d_tree_depth[row]) : my_abs;
    const uint16_t my_tmask = (row_ok && d_tree_mask != nullptr) ? d_tree_mask[row] : 0u;
    const int my_k_start = (sw_win > 0) ? max(0, my_abs_depth - sw_win + 1) : 0;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    const int d0 = lane << 2;
    auto fetch_paged_tile = [&](int k_base, uint2& out_k, uint2& out_v) {
        out_k = make_uint2(0u, 0u);
        out_v = make_uint2(0u, 0u);
        const int kp = k_base + wave;
        if (kp < sp_end) {
            int64_t phys_tok = -1;
            if constexpr (IS_SWA) {
                const int rslot = fa_sw_slot(kp, swa_cap, sw_mask);
                phys_tok = static_cast<int64_t>(slot) * static_cast<int64_t>(swa_cap) + rslot;
            } else {
                const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
                const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
                const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
                if (phys_page >= 0) {
                    phys_tok = static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off;
                }
            }
            if (phys_tok >= 0) {
                out_k = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
                out_v = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
            }
        }
    };

    uint2 ku = make_uint2(0u, 0u);
    uint2 vu = make_uint2(0u, 0u);
    if constexpr (PREFETCH) {
        if (sp_start < sp_end) fetch_paged_tile(sp_start, ku, vu);
    }

    for (int k0 = sp_start; k0 < sp_end; k0 += K_TILE) {
        if constexpr (!PREFETCH) {
            fetch_paged_tile(k0, ku, vu);
        }
        store_kv_tile_h2(s_k, s_vt, wave, d0, ku, vu);
        hip_dev::lds_barrier();
        if constexpr (PREFETCH) {
            if (k0 + K_TILE < sp_end) fetch_paged_tile(k0 + K_TILE, ku, vu);
        }

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            bool k_valid = (kp_lane < sp_end) && (kp_lane >= my_k_start) && (kp_lane <= my_abs);
            if (k_valid && d_tree_mask != nullptr && kp_lane >= tree_pos0) {
                const int tb = kp_lane - tree_pos0;
                k_valid = (tb >= 0 && tb < 16 && (((my_tmask >> tb) & 1u) != 0u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_group_slots; (void)d_group_pos0; (void)d_group_row0; (void)d_group_len;
    (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)n_head; (void)n_kv; (void)sw_win; (void)swa_cap; (void)sw_mask;
    (void)scale; (void)num_splits; (void)split_stride; (void)use_eff_splits;
    (void)d_tree_mask; (void)d_tree_depth;
#endif
}

// Wave32 FP16 WMMA Paged/SWA FlashAttention-2 Prefill (single slot, T >= 16, fused attn_gate sigmoid).
// Grid: ((T + 3) / 4, n_kv), Block: 128. Zero Split-KV scratch needed.
template <int KV_FMT, bool IS_SWA>
__global__ void __launch_bounds__(128) k_hip_paged_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    int slot, int pos0,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int swa_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;
    const int* slot_pt = IS_SWA ? nullptr : (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot);

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        const int d0 = lane << 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kt = wave + i * 4;
            const int kp = k0 + kt;
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if (kp <= max_k_block) {
                int64_t phys_tok = -1;
                if constexpr (IS_SWA) {
                    const int rslot = fa_sw_slot(kp, swa_cap, sw_mask);
                    phys_tok = static_cast<int64_t>(slot) * static_cast<int64_t>(swa_cap) + rslot;
                } else {
                    const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
                    const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
                    const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
                    if (phys_page >= 0) {
                        phys_tok = static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off;
                    }
                }
                if (phys_tok >= 0) {
                    ku = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
                    vu = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
                }
            }
            store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            const size_t rh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                   static_cast<size_t>(h_base + h)) * D;
            float* out_r = out + rh_off;
            const float* g_r = attn_gate ? (attn_gate + rh_off) : nullptr;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                float v = o_acc[dt][i] * inv_l;
                if (g_r) {
                    const float gv = __ldg(g_r + dt * 16 + l16);
                    v *= 1.0f / (1.0f + expf(-gv));
                }
                out_r[dt * 16 + l16] = v;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)attn_gate; (void)out;
    (void)slot; (void)pos0; (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)swa_cap; (void)sw_mask; (void)scale;
#endif
}

// Phase G2: Q_WAVES=16 (512-thread, 22.25 KiB static LDS) Long-Context Global Paged Prefill Attention.
// Cuts 64K-490K global prefill KV bandwidth by 4.0x vs Q_WAVES=4 (1 coalesced load_kv_vec4_h2 per thread!).
template <int KV_FMT>
__global__ void __launch_bounds__(512) k_hip_paged_flash_prefill_gqa16_wmma_w16(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    int slot, int pos0,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_TILE = 16;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // 4,352 + 6,144 + 12,288 = 22,784 B = 22.25 KiB static LDS (<< 64 KiB RDNA3 WGP ceiling)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int* slot_pt = d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot;
    const int d0 = lane << 2;

    for (int k0 = 0; k0 <= max_k_block; k0 += K_TILE) {
        const int kp = k0 + wave;
        uint2 ku = make_uint2(0u, 0u);
        uint2 vu = make_uint2(0u, 0u);
        if (kp <= max_k_block) {
            const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
            const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
            const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
            if (phys_page >= 0) {
                const int64_t phys_tok = static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off;
                ku = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
                vu = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
            }
        }
        store_kv_tile_h2(s_k, s_vt, wave, d0, ku, vu);
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            const size_t rh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                   static_cast<size_t>(h_base + h)) * D;
            float* out_r = out + rh_off;
            const float* g_r = attn_gate ? (attn_gate + rh_off) : nullptr;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                float v = o_acc[dt][i] * inv_l;
                if (g_r) {
                    const float gv = __ldg(g_r + dt * 16 + l16);
                    v *= 1.0f / (1.0f + expf(-gv));
                }
                out_r[dt * 16 + l16] = v;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)attn_gate; (void)out;
    (void)slot; (void)pos0; (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)T; (void)n_head; (void)n_kv; (void)scale;
#endif
}

// Phase 5B: Unified Double-Buffered Q_WAVES=16, K_TILE=32 Wave32 FP16 WMMA FlashAttention-2 Prefill v2.
// Covers BOTH solo contiguous (IS_PAGED=false) AND paged (IS_PAGED=true), BOTH global (IS_SWA=false) AND SWA (IS_SWA=true),
// ALL 6 KV formats (0..5), and optional fused attn_gate epilogue (attn_gate != nullptr).
// Key improvements vs legacy v1:
//   - Q_WAVES=16, K_TILE=32: 4x fewer KV reads on solo global & ALL 39 SWA layers, 4x fewer barriers (1/32 keys vs 2/16 keys)!
//   - Double-buffered LDS (49.0 KiB static LDS; 1 WG/WGP = 16 waves/WGP under RDNA3 208-253 VGPR ceiling): overlaps KV global loads with 32 WMMAs!
//   - Packed ds_write_b32 for s_vt (halves V LDS stores), LPT reverse causal block scheduling, exact -INFINITY mask & SWA skip!
template <int KV_FMT, bool IS_PAGED, bool IS_SWA>
__global__ void __launch_bounds__(512) k_hip_flash_prefill_gqa16_wmma_v2(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int slot, int pos0_arg,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_TILE = 32;

    const int pos0 = IS_PAGED ? pos0_arg : (*d_pos);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    // LPT (Longest Processing Time First) reverse causal scheduling: longest blocks start first across all WGPs!
    const int q_blk = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int row_base = q_blk * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // 2*32*136*2 (17.0 KiB) + 2*128*40*2 (20.0 KiB) + 16*16*24*2 (12.0 KiB) = 49.0 KiB static LDS!
    __shared__ alignas(16) _Float16 s_k[2][K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[2][D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][16 + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
            f16_frag_t qf;
#if GLIMMER_HIP_IS_GFX12
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
#else
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
#endif
            q_frag[dk] = qf;
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;
    const int* slot_pt = (IS_PAGED && !IS_SWA) ? (d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot) : nullptr;
    const int d0 = lane << 2;
    const int kt0 = wave << 1;

    auto resolve_phys = [&](int kp) -> int64_t {
        if (kp < 0 || kp > max_k_block) return -1;
        if constexpr (IS_PAGED) {
            if constexpr (IS_SWA) {
                const int rslot = fa_sw_slot(kp, kv_cap, sw_mask);
                return static_cast<int64_t>(slot) * static_cast<int64_t>(kv_cap) + rslot;
            } else {
                const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
                const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
                const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
                return (phys_page >= 0) ? (static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off) : -1;
            }
        } else {
            if constexpr (!IS_SWA) {
                return static_cast<int64_t>(kp);
            } else {
                return static_cast<int64_t>(fa_sw_slot(kp, kv_cap, sw_mask));
            }
        }
    };

    auto fetch_pair = [&](int k_base, uint2& ku0, uint2& vu0, uint2& ku1, uint2& vu1) {
        ku0 = make_uint2(0u, 0u); vu0 = make_uint2(0u, 0u);
        ku1 = make_uint2(0u, 0u); vu1 = make_uint2(0u, 0u);
        const int64_t pt0 = resolve_phys(k_base + kt0);
        if (pt0 >= 0) {
            ku0 = load_kv_vec4_h2<KV_FMT>(cache_k, pt0, kv_h, d0, n_kv);
            vu0 = load_kv_vec4_h2<KV_FMT>(cache_v, pt0, kv_h, d0, n_kv);
        }
        const int64_t pt1 = resolve_phys(k_base + kt0 + 1);
        if (pt1 >= 0) {
            ku1 = load_kv_vec4_h2<KV_FMT>(cache_k, pt1, kv_h, d0, n_kv);
            vu1 = load_kv_vec4_h2<KV_FMT>(cache_v, pt1, kv_h, d0, n_kv);
        }
    };

    auto store_pair = [&](int buf, uint2 ku0, uint2 vu0, uint2 ku1, uint2 vu1) {
        *reinterpret_cast<uint2*>(&s_k[buf][kt0 + 0][d0]) = ku0;
        *reinterpret_cast<uint2*>(&s_k[buf][kt0 + 1][d0]) = ku1;
        const uint32_t v0x = sanitize_h2_finite(vu0.x);
        const uint32_t v0y = sanitize_h2_finite(vu0.y);
        const uint32_t v1x = sanitize_h2_finite(vu1.x);
        const uint32_t v1y = sanitize_h2_finite(vu1.y);
        // Pack (v_kt0[j], v_kt1[j]) into aligned uint32_t (ds_write_b32) at even column kt0!
        *reinterpret_cast<uint32_t*>(&s_vt[buf][d0 + 0][kt0]) = (v0x & 0xFFFFu) | ((v1x & 0xFFFFu) << 16);
        *reinterpret_cast<uint32_t*>(&s_vt[buf][d0 + 1][kt0]) = (v0x >> 16)     | (v1x & 0xFFFF0000u);
        *reinterpret_cast<uint32_t*>(&s_vt[buf][d0 + 2][kt0]) = (v0y & 0xFFFFu) | ((v1y & 0xFFFFu) << 16);
        *reinterpret_cast<uint32_t*>(&s_vt[buf][d0 + 3][kt0]) = (v0y >> 16)     | (v1y & 0xFFFF0000u);
    };

    auto compute_sub16 = [&](int buf, int sub_off, int k_sub_base) {
        if (!row_ok || k_sub_base > my_abs || (k_sub_base + 15) < my_k_start) return;
        f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const f16_frag_t kf = WmmaF16::load_frag(&s_k[buf][sub_off + l16][dk * 16 + k_sub]);
            s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
        }

        const int kp_lane = k_sub_base + l16;
        const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
            const float tile_m = dpp16_max(sc);
            if (tile_m > -INFINITY) {
                if (tile_m > m_max[i]) {
                    const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                    l_sum[i] *= alpha;
                    m_max[i] = tile_m;
                }
                const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
                l_sum[i] += tile_l;
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            } else {
                s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

        const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const f16_frag_t vf = WmmaF16::load_frag(&s_vt[buf][dt * 16 + l16][sub_off + k_sub]);
            o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
        }
    };

    if (min_k_block <= max_k_block) {
        uint2 ku0, vu0, ku1, vu1;
        fetch_pair(min_k_block, ku0, vu0, ku1, vu1);
        store_pair(0, ku0, vu0, ku1, vu1);
        hip_dev::lds_barrier();

        for (int k0 = min_k_block, buf = 0; k0 <= max_k_block; k0 += K_TILE, buf ^= 1) {
            const bool has_next = (k0 + K_TILE <= max_k_block);
            if (has_next) {
                fetch_pair(k0 + K_TILE, ku0, vu0, ku1, vu1);
            }
            compute_sub16(buf, 0, k0);
            compute_sub16(buf, 16, k0 + 16);
            if (has_next) {
                store_pair(buf ^ 1, ku0, vu0, ku1, vu1);
                hip_dev::lds_barrier();
            }
        }
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            const size_t rh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                   static_cast<size_t>(h_base + h)) * D;
            float* out_r = out + rh_off;
            const float* g_r = attn_gate ? (attn_gate + rh_off) : nullptr;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                float v = o_acc[dt][i] * inv_l;
                if (g_r) {
                    const float gv = __ldg(g_r + dt * 16 + l16);
                    v *= 1.0f / (1.0f + expf(-gv));
                }
                out_r[dt * 16 + l16] = v;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)attn_gate; (void)out; (void)d_pos;
    (void)slot; (void)pos0_arg; (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

template <bool IS_PAGED, bool IS_SWA>
inline bool dispatch_flash_prefill_v2_impl(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    const int* d_pos, int slot, int pos0,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(n_kv));
#define LAUNCH_FA_V2(FMT) do { \
    k_hip_flash_prefill_gqa16_wmma_v2<FMT, IS_PAGED, IS_SWA><<<grid, 512, 0, stream>>>( \
        q, cache_k, cache_v, attn_gate, out, d_pos, slot, pos0, \
        d_page_tables, max_pages_per_slot, page_size, \
        T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale); \
    return hipGetLastError() == hipSuccess; \
} while (0)
    switch (kv_fmt) {
        case 0: LAUNCH_FA_V2(0);
        case 1: LAUNCH_FA_V2(1);
        case 2: LAUNCH_FA_V2(2);
        case 3: LAUNCH_FA_V2(3);
        case 4: LAUNCH_FA_V2(4);
        case 5: LAUNCH_FA_V2(5);
        default: return false;
    }
#undef LAUNCH_FA_V2
}

// Phase G2: Universal Cross-Slot Shared-Page Q_WAVES=16 (512-thread, 22.25 KiB static LDS)
// Global Paged Split-KV Attention (B_tot <= 16 rows across 2..16 slots in ONE CTA per (kv_h, split)!).
// Automatically deduplicates CoW-shared physical pages across all active slots on GPU (100% HIP-Graph-capturable!):
//   - All 4 slots sharing a 64K-490K prefix -> n_uniq == 1 -> EXACT 4.0x GDDR6 KV bandwidth reduction!
//   - Partially shared / diverged tail pages -> exact per-unique-page pass -> 100% bit-exact!
template <int KV_FMT, bool PREFETCH = false>
__global__ void __launch_bounds__(512) k_hip_paged_flash_split_allrows_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_sids,
    const int* __restrict__ d_spos,
    const int* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int B_tot, int n_head, int n_kv,
    float scale, int num_splits, int split_stride, bool use_eff_splits = true) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_TILE = 16;
    constexpr int PAGE_SZ = 64;

    const int kv_h = static_cast<int>(blockIdx.y);
    const int sp   = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);
    const int h_base = kv_h * GQA;
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const int row = wave;
    const int my_slot = (row < B_tot) ? __ldg(d_sids + row) : -1;
    const int my_abs  = (row < B_tot) ? __ldg(d_spos + row) : -1;
    const bool row_ok = (row < B_tot && my_slot >= 0 && my_abs >= 0);

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];
    __shared__ int s_meta[16];
    __shared__ int s_abs_arr[16];
    __shared__ int s_uniq[16];
    __shared__ int s_uniq_max[16];
    __shared__ int s_n_uniq;

    if (lane == 0) {
        s_abs_arr[wave] = row_ok ? my_abs : -1;
    }
    hip_dev::lds_barrier();

    int max_abs = -1;
#pragma unroll
    for (int w = 0; w < 16; ++w) max_abs = max(max_abs, s_abs_arr[w]);

    auto write_empty = [&]() {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
    };

    if (max_abs < 0) {
        write_empty();
        return;
    }

    // Round split chunk size to a multiple of PAGE_SZ (64) so every K_TILE=16 slice stays strictly inside ONE page!
    const int n_pos_tile = max_abs + 1;
    const int eff_sp     = use_eff_splits ? max(1, min(num_splits, (n_pos_tile + 255) >> 8)) : num_splits;
    const int raw_chunk  = (n_pos_tile + eff_sp - 1) / eff_sp;
    const int chunk_sz   = (raw_chunk + PAGE_SZ - 1) & ~(PAGE_SZ - 1);
    const int sp_start   = (sp < eff_sp) ? (sp * chunk_sz) : n_pos_tile;
    const int sp_end     = min(sp_start + chunk_sz, n_pos_tile);

    if (sp_start >= sp_end) {
        write_empty();
        return;
    }

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int* my_pt = row_ok ? (d_page_tables + static_cast<size_t>(my_slot) * max_pages_per_slot) : nullptr;
    const int d0 = lane << 2;

    // Step page by page (64 tokens = 4 tiles of K_TILE=16) so page deduplication runs only ONCE per 64 tokens!
    for (int page_k0 = sp_start; page_k0 < sp_end; page_k0 += PAGE_SZ) {
        const int p_idx = page_k0 >> 6;
        const int my_pg = (row_ok && page_k0 <= my_abs && p_idx >= 0 && p_idx < max_pages_per_slot)
                              ? __ldg(my_pt + p_idx)
                              : -1;
        if (lane == 0) s_meta[wave] = my_pg;
        hip_dev::lds_barrier();

        if (tid == 0) {
            int nu = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                const int pg = s_meta[w];
                const int ab = s_abs_arr[w];
                if (pg >= 0) {
                    int found = -1;
                    for (int u = 0; u < nu; ++u) {
                        if (s_uniq[u] == pg) { found = u; break; }
                    }
                    if (found >= 0) {
                        s_uniq_max[found] = max(s_uniq_max[found], ab);
                    } else {
                        s_uniq[nu] = pg;
                        s_uniq_max[nu] = ab;
                        ++nu;
                    }
                }
            }
            s_n_uniq = nu;
        }
        hip_dev::lds_barrier();

        const int n_uniq = s_n_uniq;
        const int page_end = min(page_k0 + PAGE_SZ, sp_end);
        for (int ui = 0; ui < n_uniq; ++ui) {
            const int upg = s_uniq[ui];
            const int eff_page_end = min(page_end, s_uniq_max[ui] + 1);
            const bool match_pg = (my_pg == upg);
            auto fetch_ar_tile = [&](int k_base, uint2& out_k, uint2& out_v) {
                out_k = make_uint2(0u, 0u);
                out_v = make_uint2(0u, 0u);
                const int kp = k_base + wave;
                if (kp < eff_page_end) {
                    const int64_t phys_tok = static_cast<int64_t>(upg) * PAGE_SZ + (kp & 63);
                    out_k = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
                    out_v = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
                }
            };
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if constexpr (PREFETCH) {
                if (page_k0 < eff_page_end) fetch_ar_tile(page_k0, ku, vu);
            }
            for (int k0 = page_k0; k0 < eff_page_end; k0 += K_TILE) {
                if constexpr (!PREFETCH) {
                    fetch_ar_tile(k0, ku, vu);
                }
                store_kv_tile_h2(s_k, s_vt, wave, d0, ku, vu);
                hip_dev::lds_barrier();
                if constexpr (PREFETCH) {
                    if (k0 + K_TILE < eff_page_end) fetch_ar_tile(k0 + K_TILE, ku, vu);
                }

                if (match_pg && k0 <= my_abs) {
                    f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int dk = 0; dk < 8; ++dk) {
                        const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                        s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
                    }

                    const int kp_lane = k0 + l16;
                    const bool k_valid = (kp_lane < eff_page_end) && (kp_lane <= my_abs);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                        const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                        const float tile_m = dpp16_max(sc);
                        if (tile_m > -INFINITY) {
                            if (tile_m > m_max[i]) {
                                const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                                for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                                l_sum[i] *= alpha;
                                m_max[i] = tile_m;
                            }
                            const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                            const float tile_l = dpp16_sum(p_val);
                            l_sum[i] += tile_l;
                            s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                        } else {
                            s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                        }
                    }

                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

                    const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                        o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
                    }
                }
                hip_dev::lds_barrier();
            }
        }
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_sids; (void)d_spos; (void)d_page_tables; (void)max_pages_per_slot;
    (void)B_tot; (void)n_head; (void)n_kv; (void)scale; (void)num_splits; (void)split_stride; (void)use_eff_splits;
#endif
}

template <bool IS_SWA>
inline bool dispatch_paged_split_wmma_impl(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_group_slots, const int* d_group_pos0,
    const int* d_group_row0, const int* d_group_len,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int n_groups, int n_head, int n_kv, int sw_win, int swa_cap, int sw_mask,
    float scale, int num_splits, int split_stride, hipStream_t stream,
    int max_group_len = 4,
    const uint16_t* d_tree_mask = nullptr, const int32_t* d_tree_depth = nullptr,
    int prefetch_override = -1) {
    static const bool use_eff_splits = []() {
        const char* e = std::getenv("GLIMMER_ATTN_EFF_SPLITS");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool use_pf = (prefetch_override >= 0) ? (prefetch_override != 0) : env_attn_kv_prefetch();
    if (max_group_len <= 0) return false;
    const dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>(n_kv), static_cast<unsigned>(num_splits));
    if (max_group_len > 4) {
        if (max_group_len > 16) return false;
        switch (kv_fmt) {
            case 0:
                k_hip_paged_flash_split_gqa16_wmma_w16<0, IS_SWA, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l,
                    d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                    d_page_tables, max_pages_per_slot, page_size,
                    n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                    d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 1:
                if (use_pf) {
                    k_hip_paged_flash_split_gqa16_wmma_w16<1, IS_SWA, true><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l,
                        d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                        d_page_tables, max_pages_per_slot, page_size,
                        n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                        d_tree_mask, d_tree_depth);
                } else {
                    k_hip_paged_flash_split_gqa16_wmma_w16<1, IS_SWA, false><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l,
                        d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                        d_page_tables, max_pages_per_slot, page_size,
                        n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                        d_tree_mask, d_tree_depth);
                }
                return hipGetLastError() == hipSuccess;
            case 2:
                k_hip_paged_flash_split_gqa16_wmma_w16<2, IS_SWA, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l,
                    d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                    d_page_tables, max_pages_per_slot, page_size,
                    n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                    d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 3:
                k_hip_paged_flash_split_gqa16_wmma_w16<3, IS_SWA, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l,
                    d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                    d_page_tables, max_pages_per_slot, page_size,
                    n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                    d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 4:
                if (use_pf) {
                    k_hip_paged_flash_split_gqa16_wmma_w16<4, IS_SWA, true><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l,
                        d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                        d_page_tables, max_pages_per_slot, page_size,
                        n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                        d_tree_mask, d_tree_depth);
                } else {
                    k_hip_paged_flash_split_gqa16_wmma_w16<4, IS_SWA, false><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l,
                        d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                        d_page_tables, max_pages_per_slot, page_size,
                        n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                        d_tree_mask, d_tree_depth);
                }
                return hipGetLastError() == hipSuccess;
            case 5:
                k_hip_paged_flash_split_gqa16_wmma_w16<5, IS_SWA, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l,
                    d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                    d_page_tables, max_pages_per_slot, page_size,
                    n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                    d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            default:
                return false;
        }
    }
    switch (kv_fmt) {
        case 0:
            k_hip_paged_flash_split_gqa16_wmma<0, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 1:
            k_hip_paged_flash_split_gqa16_wmma<1, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 2:
            k_hip_paged_flash_split_gqa16_wmma<2, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 3:
            k_hip_paged_flash_split_gqa16_wmma<3, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 4:
            k_hip_paged_flash_split_gqa16_wmma<4, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 5:
            k_hip_paged_flash_split_gqa16_wmma<5, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l,
                d_group_slots, d_group_pos0, d_group_row0, d_group_len,
                d_page_tables, max_pages_per_slot, page_size,
                n_head, n_kv, sw_win, swa_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits,
                d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

template <bool IS_SWA>
inline bool dispatch_paged_prefill_wmma_impl(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    int slot, int pos0,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int swa_cap, int sw_mask,
    float scale, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    switch (kv_fmt) {
        case 0:
            k_hip_paged_flash_prefill_gqa16_wmma<0, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            k_hip_paged_flash_prefill_gqa16_wmma<1, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            k_hip_paged_flash_prefill_gqa16_wmma<2, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            k_hip_paged_flash_prefill_gqa16_wmma<3, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            k_hip_paged_flash_prefill_gqa16_wmma<4, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 5:
            k_hip_paged_flash_prefill_gqa16_wmma<5, IS_SWA><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, attn_gate, out, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

// ============================================================================
// Sprint D: 2-Pass Pre-Tiled Zero-KV-LDS Register-Only Prefill Attention
//   Pass 1: Dequantize K/V ONCE per layer (or per <=32K-key L3 chunk) into
//           exact WMMA fragment layout in scratch_buf (aliases w.tile_deq_buf, 0 extra VRAM!).
//   Pass 2: 4-wave (128 thr), 0 B KV LDS, 3 KiB wave-local s_p, ZERO cross-wave lds_barrier(),
//           exact online multi-chunk softmax for >32K context + fused attn_gate epilogue!
// ============================================================================

template <int KV_FMT, bool IS_PAGED, bool IS_SWA>
__global__ void __launch_bounds__(512) k_dequant_kv_pretiled(
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    _Float16* __restrict__ K_tiles,
    _Float16* __restrict__ V_tiles,
    int slot, int c_start, int n_keys, int n_kv,
    const int* __restrict__ d_page_tables, int max_pages_per_slot, int page_size,
    int kv_cap, int sw_mask) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    const int kb   = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int kt   = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31 -> d0 = lane*4
    const int d0   = lane << 2;
    const int kp   = c_start + kb * 16 + kt;
    const int n_kb = static_cast<int>(gridDim.x);

    uint2 ku = make_uint2(0u, 0u);
    uint2 vu = make_uint2(0u, 0u);
    if (kb * 16 + kt < n_keys) {
        int64_t phys_tok = -1;
        if constexpr (IS_PAGED) {
            if constexpr (IS_SWA) {
                const int rslot = fa_sw_slot(kp, kv_cap, sw_mask);
                phys_tok = static_cast<int64_t>(slot) * static_cast<int64_t>(kv_cap) + rslot;
            } else {
                const int p_idx = (page_size == 64) ? (kp >> 6) : (kp / page_size);
                const int p_off = (page_size == 64) ? (kp & 63) : (kp - p_idx * page_size);
                const int* slot_pt = d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
                const int phys_page = (p_idx >= 0 && p_idx < max_pages_per_slot) ? __ldg(slot_pt + p_idx) : -1;
                if (phys_page >= 0) {
                    phys_tok = static_cast<int64_t>(phys_page) * static_cast<int64_t>(page_size) + p_off;
                }
            }
        } else {
            if constexpr (!IS_SWA) {
                phys_tok = static_cast<int64_t>(kp);
            } else {
                phys_tok = static_cast<int64_t>(fa_sw_slot(kp, kv_cap, sw_mask));
            }
        }
        if (phys_tok >= 0) {
            ku = load_kv_vec4_h2<KV_FMT>(cache_k, phys_tok, kv_h, d0, n_kv);
            vu = load_kv_vec4_h2<KV_FMT>(cache_v, phys_tok, kv_h, d0, n_kv);
        }
    }

    // Store K directly in WMMA fragment order [kv_h][kb][dk=0..7][kt=0..15][j=0..15] (0 LDS needed!).
    // Sanitize NaN/Inf FP16 lanes (0-ULP on all finite FP16) so padded/unwritten slots cannot poison Q*K^T!
    const int dk = d0 >> 4;
    const int dl = d0 & 15;
    const size_t tile_base = (static_cast<size_t>(kv_h) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)) * (16u * D);
    *reinterpret_cast<uint2*>(&K_tiles[tile_base + (dk * 16 + kt) * 16 + dl]) =
        make_uint2(sanitize_h2_finite(ku.x), sanitize_h2_finite(ku.y));

    // Sanitize & transpose V via 6 KiB LDS into [dt=0..7][dv=0..15][kt=0..15] -> coalesced 16-elem stores!
    __shared__ alignas(16) _Float16 s_vt[D][16 + 8];
    const fa_h2_t vh0 = __builtin_bit_cast(fa_h2_t, sanitize_h2_finite(vu.x));
    const fa_h2_t vh1 = __builtin_bit_cast(fa_h2_t, sanitize_h2_finite(vu.y));
    s_vt[d0 + 0][kt] = vh0[0];
    s_vt[d0 + 1][kt] = vh0[1];
    s_vt[d0 + 2][kt] = vh1[0];
    s_vt[d0 + 3][kt] = vh1[1];
    hip_dev::lds_barrier();

    const int vr = tid >> 2;        // 0..127
    const int vc = (tid & 3) << 2;  // 0, 4, 8, 12
    *reinterpret_cast<uint2*>(&V_tiles[tile_base + vr * 16 + vc]) =
        *reinterpret_cast<const uint2*>(&s_vt[vr][vc]);
#else
    (void)cache_k; (void)cache_v; (void)K_tiles; (void)V_tiles;
    (void)slot; (void)c_start; (void)n_keys; (void)n_kv;
    (void)d_page_tables; (void)max_pages_per_slot; (void)page_size;
    (void)kv_cap; (void)sw_mask;
#endif
}

template <bool HasGate, bool MultiChunk>
__global__ void __launch_bounds__(128, 4) k_hip_flash_prefill_pretiled_g11(
    const float* __restrict__ q,
    const _Float16* __restrict__ K_tiles,
    const _Float16* __restrict__ V_tiles,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    float* __restrict__ m_buf,
    float* __restrict__ l_buf,
    int pos0, int c_start, int c_end, int n_kb,
    int T, int n_head, int n_kv, int sw_win, float scale,
    bool is_first, bool is_last) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    // LPT reverse causal scheduling (longest causal rows launch first -> minimal tail wave imbalance!)
    const int q_blk = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int row = q_blk * Q_WAVES + wave;
    if (row >= T) return;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    const int my_abs = pos0 + row;
    const int my_k_start = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;
    const int eff_lo = max(c_start, my_k_start);
    const int eff_hi = min(c_end - 1, my_abs);
    const bool has_work = (eff_lo <= eff_hi);

    // Middle chunk with zero active keys for this row: nothing to update!
    if constexpr (MultiChunk) {
        if (!is_first && !is_last && !has_work) return;
    }

    // Only 3 KiB wave-local s_p -> ZERO cross-wave lds_barrier(), up to 4 CTAs/WGP!
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][16 + 8];

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
    if constexpr (MultiChunk) {
        if (!is_first) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_idx = static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h_base + h);
                m_max[i] = m_buf[ml_idx];
                l_sum[i] = l_buf[ml_idx];
                const float* out_r = out + ml_idx * D;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][i] = out_r[dt * 16 + l16];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                m_max[i] = -INFINITY;
                l_sum[i] = 0.0f;
                o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_max[i] = -INFINITY;
            l_sum[i] = 0.0f;
            o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    if (has_work) {
        constexpr float kLog2e = 1.4426950408889634074f;
        const float scale2 = scale * kLog2e;
        f16_frag_t q_frag[8];
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
            f16_frag_t qf;
#if GLIMMER_HIP_IS_GFX12
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
#else
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
#endif
            q_frag[dk] = qf;
        }

        const int kb_begin = (eff_lo - c_start) >> 4;
        const int kb_end   = (eff_hi - c_start) >> 4;
        const size_t head_base = static_cast<size_t>(kv_h) * static_cast<size_t>(n_kb) * (16u * D);

        for (int kb = kb_begin; kb <= kb_end; ++kb) {
            const size_t t_off = head_base + static_cast<size_t>(kb) * (16u * D);
            const _Float16* kt_ptr = K_tiles + t_off;
            const _Float16* vt_ptr = V_tiles + t_off;

            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(kt_ptr + (dk * 16 + l16) * 16 + k_sub);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = c_start + kb * 16 + l16;
            const bool k_valid = (kp_lane >= eff_lo) && (kp_lane <= eff_hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? ((s_vec[i] > 1e30f) ? 1e30f : s_vec[i]) : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(vt_ptr + (dt * 16 + l16) * 16 + k_sub);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
    }

    if constexpr (MultiChunk) {
        if (!is_last) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_idx = static_cast<size_t>(row) * static_cast<size_t>(n_head) + static_cast<size_t>(h_base + h);
                if (l16 == 0) {
                    m_buf[ml_idx] = m_max[i];
                    l_buf[ml_idx] = l_sum[i];
                }
                float* out_r = out + ml_idx * D;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_r[dt * 16 + l16] = o_acc[dt][i];
                }
            }
            return;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
        const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
        const size_t rh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + h)) * D;
        float* out_r = out + rh_off;
        const float* g_r = HasGate ? (attn_gate + rh_off) : nullptr;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            float v = o_acc[dt][i] * inv_l;
            if constexpr (HasGate) {
                const float gv = __ldg(g_r + dt * 16 + l16);
                v *= 1.0f / (1.0f + expf(-gv));
            }
            out_r[dt * 16 + l16] = v;
        }
    }
#else
    (void)q; (void)K_tiles; (void)V_tiles; (void)attn_gate; (void)out; (void)m_buf; (void)l_buf;
    (void)pos0; (void)c_start; (void)c_end; (void)n_kb; (void)T; (void)n_head; (void)n_kv;
    (void)sw_win; (void)scale; (void)is_first; (void)is_last;
#endif
}

template <bool IS_PAGED, bool IS_SWA>
inline bool dispatch_flash_prefill_pretiled_impl(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    int slot, int pos0,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, void* scratch_buf, size_t scratch_bytes, hipStream_t stream,
    int max_chunk_keys_override = 0) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        !q || !cache_k || !cache_v || !out ||
        !scratch_buf || scratch_bytes == 0 || ((reinterpret_cast<uintptr_t>(scratch_buf) & 15u) != 0u) ||
        pos0 < 0 || T <= 0 || n_kv <= 0 || n_head != n_kv * 16 ||
        kv_fmt < 0 || kv_fmt > 5) {
        return false;
    }
    if constexpr (IS_PAGED) {
        if (slot < 0) return false;
        if constexpr (IS_SWA) {
            if (kv_cap <= 0) return false;
        } else {
            if (d_page_tables == nullptr || max_pages_per_slot <= 0 || page_size <= 0) return false;
        }
    }
    const int k_start = (sw_win > 0) ? ((pos0 - sw_win + 1 > 0) ? (pos0 - sw_win + 1) : 0) : 0;
    const int k_end   = pos0 + T;
    const int total_keys = k_end - k_start;
    if (total_keys <= 0) return false;

    const size_t bytes_per_kb = static_cast<size_t>(n_kv) * 2u * 16u * 128u * sizeof(_Float16); // n_kv * 8192 B
    const size_t ml_elems     = static_cast<size_t>(T) * static_cast<size_t>(n_head);
    const size_t ml_bytes     = (2u * ml_elems * sizeof(float) + 255u) & ~size_t(255u);
    if (scratch_bytes < ml_bytes + bytes_per_kb) return false;

    const size_t avail_kb_sz = (scratch_bytes - ml_bytes) / bytes_per_kb;
    const int avail_kb = static_cast<int>((avail_kb_sz < static_cast<size_t>(0x7fffffff / 16))
                                              ? avail_kb_sz
                                              : static_cast<size_t>(0x7fffffff / 16));
    static const int env_chunk_keys = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_CHUNK_KEYS");
        if (!e || !*e) return 32768; // 32K keys = 32 MiB K+V -> 100% Infinity Cache resident!
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || v <= 0) return 32768;
        if (v < 16) return 16;
        if (v > (1LL << 24)) return (1 << 24);
        return static_cast<int>(v);
    }();
    const int want_keys = (max_chunk_keys_override > 0) ? max_chunk_keys_override : env_chunk_keys;
    const int want_kb = (want_keys >= 16) ? (want_keys / 16) : 1;
    const int cap_kb = (avail_kb < want_kb) ? avail_kb : want_kb;
    if (cap_kb < 1) return false;

    const int chunk_keys = cap_kb * 16;
    const bool multi_chunk = (total_keys > chunk_keys);
    const bool has_gate = (attn_gate != nullptr);

    const size_t k_half_bytes = (static_cast<size_t>(cap_kb) * bytes_per_kb) / 2u;
    auto* K_tiles = reinterpret_cast<_Float16*>(scratch_buf);
    auto* V_tiles = reinterpret_cast<_Float16*>(static_cast<uint8_t*>(scratch_buf) + k_half_bytes);
    float* m_buf  = multi_chunk ? reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_buf) + 2u * k_half_bytes) : nullptr;
    float* l_buf  = multi_chunk ? (m_buf + ml_elems) : nullptr;

    const dim3 g2(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    for (int c_start = k_start; c_start < k_end; c_start += chunk_keys) {
        const int rem_keys = k_end - c_start;
        const int c_keys = (rem_keys < chunk_keys) ? rem_keys : chunk_keys;
        const int c_end = c_start + c_keys;
        const int n_kb = (c_keys + 15) / 16;
        const dim3 g1(static_cast<unsigned>(n_kb), static_cast<unsigned>(n_kv));
        switch (kv_fmt) {
            case 0: k_dequant_kv_pretiled<0, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            case 1: k_dequant_kv_pretiled<1, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            case 2: k_dequant_kv_pretiled<2, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            case 3: k_dequant_kv_pretiled<3, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            case 4: k_dequant_kv_pretiled<4, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            case 5: k_dequant_kv_pretiled<5, IS_PAGED, IS_SWA><<<g1, 512, 0, stream>>>(cache_k, cache_v, K_tiles, V_tiles, slot, c_start, c_keys, n_kv, d_page_tables, max_pages_per_slot, page_size, kv_cap, sw_mask); break;
            default: return false;
        }
        if (hipGetLastError() != hipSuccess) return false;
        const bool is_first = (c_start == k_start);
        const bool is_last  = (c_end >= k_end);
        if (!multi_chunk) {
            if (has_gate) {
                k_hip_flash_prefill_pretiled_g11<true, false><<<g2, 128, 0, stream>>>(
                    q, K_tiles, V_tiles, attn_gate, out, nullptr, nullptr,
                    pos0, c_start, c_end, n_kb, T, n_head, n_kv, sw_win, scale, true, true);
            } else {
                k_hip_flash_prefill_pretiled_g11<false, false><<<g2, 128, 0, stream>>>(
                    q, K_tiles, V_tiles, nullptr, out, nullptr, nullptr,
                    pos0, c_start, c_end, n_kb, T, n_head, n_kv, sw_win, scale, true, true);
            }
        } else {
            if (has_gate) {
                k_hip_flash_prefill_pretiled_g11<true, true><<<g2, 128, 0, stream>>>(
                    q, K_tiles, V_tiles, attn_gate, out, m_buf, l_buf,
                    pos0, c_start, c_end, n_kb, T, n_head, n_kv, sw_win, scale, is_first, is_last);
            } else {
                k_hip_flash_prefill_pretiled_g11<false, true><<<g2, 128, 0, stream>>>(
                    q, K_tiles, V_tiles, nullptr, out, m_buf, l_buf,
                    pos0, c_start, c_end, n_kb, T, n_head, n_kv, sw_win, scale, is_first, is_last);
            }
        }
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

}  // namespace detail

// Dispatch Wave32 FP16 WMMA Paged/SWA Split-KV GQA-16 Batched Decode/Verify Attention (Stage 1).
inline bool launch_paged_flash_split_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_group_slots, const int* d_group_pos0,
    const int* d_group_row0, const int* d_group_len,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int n_groups, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale, int num_splits, hipStream_t stream,
    int split_stride = 0, int max_group_len = 4,
    const uint16_t* d_tree_mask = nullptr, const int32_t* d_tree_depth = nullptr,
    int prefetch_override = -1) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        n_groups <= 0 || num_splits <= 0 ||
        (swa_cap <= 0 && (page_size <= 0 || max_pages_per_slot <= 0))) {
        return false;
    }
    if ((d_tree_mask != nullptr || d_tree_depth != nullptr) &&
        (max_group_len > 16 || n_groups * max_group_len > 16 || (sw_win > 0 && sw_win < 16))) {
        return false;
    }
    const int sw_mask = (swa_cap <= 0) ? -1 : (((swa_cap & (swa_cap - 1)) == 0) ? (swa_cap - 1) : 0);
    if (swa_cap > 0) {
        return detail::dispatch_paged_split_wmma_impl<true>(
            kv_fmt, q, cache_k, cache_v, part_o, part_m, part_l,
            d_group_slots, d_group_pos0, d_group_row0, d_group_len,
            d_page_tables, max_pages_per_slot, page_size,
            n_groups, n_head, n_kv, sw_win, swa_cap, sw_mask,
            scale, num_splits, split_stride, stream, max_group_len, d_tree_mask, d_tree_depth, prefetch_override);
    }
    return detail::dispatch_paged_split_wmma_impl<false>(
        kv_fmt, q, cache_k, cache_v, part_o, part_m, part_l,
        d_group_slots, d_group_pos0, d_group_row0, d_group_len,
        d_page_tables, max_pages_per_slot, page_size,
        n_groups, n_head, n_kv, sw_win, swa_cap, sw_mask,
        scale, num_splits, split_stride, stream, max_group_len, d_tree_mask, d_tree_depth, prefetch_override);
}

// Dispatch Phase G2 Cross-Slot Shared-Page Q_WAVES=16 Global Paged Split-KV Attention (B_tot <= 16).
inline bool launch_paged_flash_split_allrows_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_sids, const int* d_spos,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int B_tot, int n_head, int n_kv, int head_dim,
    float scale, int num_splits, hipStream_t stream, int split_stride = 0,
    int prefetch_override = -1) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        page_size != 64 || max_pages_per_slot <= 0 || B_tot <= 0 || B_tot > 16 || num_splits <= 0) {
        return false;
    }
    static const bool use_eff_splits = []() {
        const char* e = std::getenv("GLIMMER_ATTN_EFF_SPLITS");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool use_pf = (prefetch_override >= 0) ? (prefetch_override != 0) : detail::env_attn_kv_prefetch();
    const dim3 grid(1u, static_cast<unsigned>(n_kv), static_cast<unsigned>(num_splits));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_paged_flash_split_allrows_wmma<0, false><<<grid, 512, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            return hipGetLastError() == hipSuccess;
        case 1:
            if (use_pf) {
                detail::k_hip_paged_flash_split_allrows_wmma<1, true><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                    d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            } else {
                detail::k_hip_paged_flash_split_allrows_wmma<1, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                    d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            }
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_paged_flash_split_allrows_wmma<2, false><<<grid, 512, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_paged_flash_split_allrows_wmma<3, false><<<grid, 512, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            return hipGetLastError() == hipSuccess;
        case 4:
            if (use_pf) {
                detail::k_hip_paged_flash_split_allrows_wmma<4, true><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                    d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            } else {
                detail::k_hip_paged_flash_split_allrows_wmma<4, false><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                    d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            }
            return hipGetLastError() == hipSuccess;
        case 5:
            detail::k_hip_paged_flash_split_allrows_wmma<5, false><<<grid, 512, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_sids, d_spos,
                d_page_tables, max_pages_per_slot, B_tot, n_head, n_kv, scale, num_splits, split_stride, use_eff_splits);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

// Dispatch Wave32 FP16 WMMA Paged/SWA FlashAttention-2 Prefill (single slot, T >= 16, fused attn_gate).
inline bool launch_paged_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    const float* attn_gate, float* out,
    int slot, int pos0,
    const int* d_page_tables, int max_pages_per_slot, int page_size,
    int T, int n_head, int n_kv, int head_dim,
    int sw_win, int swa_cap, float scale, hipStream_t stream,
    void* scratch_buf = nullptr, size_t scratch_bytes = 0) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        !q || !cache_k || !cache_v || !out ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        T < 16 || slot < 0 || pos0 < 0 ||
        (swa_cap <= 0 && (d_page_tables == nullptr || page_size <= 0 || max_pages_per_slot <= 0))) {
        return false;
    }
    const int sw_mask = (swa_cap <= 0) ? -1 : (((swa_cap & (swa_cap - 1)) == 0) ? (swa_cap - 1) : 0);
    static const int fa_pretiled_mode = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_PRETILED");
        return (e && *e) ? std::atoi(e) : 1; // 1=0-ULP default (all Global + SWA pos0+T<=sw_win), 2=all SWA incl. wrapped + T<64, 0=rollback to FA2_v2
    }();
    if (fa_pretiled_mode >= 1 && scratch_buf != nullptr && scratch_bytes >= (4ull << 20) &&
        ((reinterpret_cast<uintptr_t>(scratch_buf) & 15u) == 0u) &&
        (T >= 64 || fa_pretiled_mode >= 2)) {
        if (swa_cap > 0) {
            if (fa_pretiled_mode >= 2 || (sw_win > 0 && pos0 >= 0 && static_cast<int64_t>(pos0) + T <= sw_win)) {
                if (detail::dispatch_flash_prefill_pretiled_impl<true, true>(
                        kv_fmt, q, cache_k, cache_v, attn_gate, out, slot, pos0,
                        d_page_tables, max_pages_per_slot, page_size,
                        T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale,
                        scratch_buf, scratch_bytes, stream)) {
                    return true;
                }
            }
        } else if (sw_win <= 0 || fa_pretiled_mode >= 2 || (pos0 >= 0 && static_cast<int64_t>(pos0) + T <= sw_win)) {
            if (detail::dispatch_flash_prefill_pretiled_impl<true, false>(
                    kv_fmt, q, cache_k, cache_v, attn_gate, out, slot, pos0,
                    d_page_tables, max_pages_per_slot, page_size,
                    T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale,
                    scratch_buf, scratch_bytes, stream)) {
                return true;
            }
        }
    }
    static const int fa_v2_mode = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_V2");
        return (e && *e) ? std::atoi(e) : 1; // 1=0-ULP FA2 v2 (all Global + SWA pos+T<=sw_win), 2=all SWA too, 0=legacy
    }();
    if (fa_v2_mode >= 1) {
        if (swa_cap > 0) {
            if (fa_v2_mode >= 2 || (sw_win > 0 && pos0 >= 0 && static_cast<int64_t>(pos0) + T <= sw_win)) {
                return detail::dispatch_flash_prefill_v2_impl<true, true>(
                    kv_fmt, q, cache_k, cache_v, attn_gate, out, nullptr, slot, pos0,
                    d_page_tables, max_pages_per_slot, page_size,
                    T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale, stream);
            }
        } else if (d_page_tables != nullptr && page_size > 0 && max_pages_per_slot > 0 &&
                   (sw_win <= 0 || fa_v2_mode >= 2 || (pos0 >= 0 && static_cast<int64_t>(pos0) + T <= sw_win))) {
            return detail::dispatch_flash_prefill_v2_impl<true, false>(
                kv_fmt, q, cache_k, cache_v, attn_gate, out, nullptr, slot, pos0,
                d_page_tables, max_pages_per_slot, page_size,
                T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale, stream);
        }
    }
    if (swa_cap > 0) {
        return detail::dispatch_paged_prefill_wmma_impl<true>(
            kv_fmt, q, cache_k, cache_v, attn_gate, out, slot, pos0,
            d_page_tables, max_pages_per_slot, page_size,
            T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale, stream);
    }
    static const bool use_w16 = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_W16");
        return !(e && e[0] == '0');
    }();
    if (use_w16 && T >= 128 && (pos0 + T) >= 4096) {
        const dim3 grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(n_kv));
        switch (kv_fmt) {
            case 0: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<0><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            case 1: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<1><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            case 2: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<2><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            case 3: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<3><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            case 4: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<4><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            case 5: detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<5><<<grid, 512, 0, stream>>>(q, cache_k, cache_v, attn_gate, out, slot, pos0, d_page_tables, max_pages_per_slot, page_size, T, n_head, n_kv, scale); return hipGetLastError() == hipSuccess;
            default: break;
        }
    }
    return detail::dispatch_paged_prefill_wmma_impl<false>(
        kv_fmt, q, cache_k, cache_v, attn_gate, out, slot, pos0,
        d_page_tables, max_pages_per_slot, page_size,
        T, n_head, n_kv, sw_win, swa_cap, sw_mask, scale, stream);
}

// Dispatch Wave32 FP16 WMMA Split-KV GQA-16 Decode/Verify Attention (Stage 1, T = 2..16).
inline bool launch_flash_split_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits, hipStream_t stream,
    int split_stride = 0,
    const uint16_t* d_tree_mask = nullptr, const int32_t* d_tree_depth = nullptr,
    int prefetch_override = -1, int force_w16_override = -1) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        T < 2 || num_splits <= 0) {
        return false;
    }
    if ((d_tree_mask != nullptr || d_tree_depth != nullptr) &&
        (T > 16 || (sw_win > 0 && sw_win < 16))) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    static const int split_w16_mode = []() {
        const char* e = std::getenv("GLIMMER_ATTN_SPLIT_W16");
        return (e && *e) ? std::atoi(e) : 1; // 0=off, 1=paged solo/B=2 only (default), 2=paged+contiguous
    }();
    static const bool use_eff_splits = []() {
        const char* e = std::getenv("GLIMMER_ATTN_EFF_SPLITS");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool use_pf = (prefetch_override >= 0) ? (prefetch_override != 0) : detail::env_attn_kv_prefetch();
    const bool use_w16 = (force_w16_override >= 0) ? (force_w16_override != 0) : (split_w16_mode >= 2);
    if (use_w16 && T >= 5 && T <= 16) {
        const dim3 grid16(1u, static_cast<unsigned>(n_kv), static_cast<unsigned>(num_splits));
        switch (kv_fmt) {
            case 0: detail::k_hip_flash_split_gqa16_wmma_w16<0, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth); return hipGetLastError() == hipSuccess;
            case 1:
                if (use_pf) detail::k_hip_flash_split_gqa16_wmma_w16<1, true><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth);
                else        detail::k_hip_flash_split_gqa16_wmma_w16<1, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 2: detail::k_hip_flash_split_gqa16_wmma_w16<2, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth); return hipGetLastError() == hipSuccess;
            case 3: detail::k_hip_flash_split_gqa16_wmma_w16<3, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth); return hipGetLastError() == hipSuccess;
            case 4:
                if (use_pf) detail::k_hip_flash_split_gqa16_wmma_w16<4, true><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth);
                else        detail::k_hip_flash_split_gqa16_wmma_w16<4, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 5: detail::k_hip_flash_split_gqa16_wmma_w16<5, false><<<grid16, 512, 0, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, use_eff_splits, d_tree_mask, d_tree_depth); return hipGetLastError() == hipSuccess;
            default: return false;
        }
    }
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv), static_cast<unsigned>(num_splits));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_split_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_split_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_split_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_split_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_split_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 5:
            detail::k_hip_flash_split_gqa16_wmma<5><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream,
    const float* attn_gate = nullptr, bool* out_fused_gate_done = nullptr,
    int pos0_hint = -1, void* scratch_buf = nullptr, size_t scratch_bytes = 0) {
    if (out_fused_gate_done) *out_fused_gate_done = false;
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        !q || !cache_k || !cache_v || !out ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    static const int fa_pretiled_mode = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_PRETILED");
        return (e && *e) ? std::atoi(e) : 1; // 1=0-ULP default (all Global + SWA pos0+T<=sw_win), 2=all SWA incl. wrapped + T<64, 0=rollback to FA2_v2
    }();
    if (fa_pretiled_mode >= 1 && pos0_hint >= 0 && scratch_buf != nullptr && scratch_bytes >= (4ull << 20) &&
        ((reinterpret_cast<uintptr_t>(scratch_buf) & 15u) == 0u) &&
        (T >= 64 || fa_pretiled_mode >= 2)) {
        const bool swa_allowed = (sw_win <= 0) || (fa_pretiled_mode >= 2) ||
                                 (static_cast<int64_t>(pos0_hint) + T <= sw_win);
        if (swa_allowed) {
            const bool ok = (sw_win > 0)
                ? detail::dispatch_flash_prefill_pretiled_impl<false, true>(
                      kv_fmt, q, cache_k, cache_v, attn_gate, out, 0, pos0_hint,
                      nullptr, 0, 0, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale,
                      scratch_buf, scratch_bytes, stream)
                : detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                      kv_fmt, q, cache_k, cache_v, attn_gate, out, 0, pos0_hint,
                      nullptr, 0, 0, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale,
                      scratch_buf, scratch_bytes, stream);
            if (ok) {
                if (out_fused_gate_done && attn_gate != nullptr) *out_fused_gate_done = true;
                return true;
            }
        }
    }
    static const int fa_v2_mode = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_FA_V2");
        return (e && *e) ? std::atoi(e) : 1; // 1=0-ULP FA2 v2 (all Global + SWA pos+T<=sw_win), 2=all SWA too, 0=legacy
    }();
    if (fa_v2_mode >= 1) {
        if (sw_win <= 0) {
            if (detail::dispatch_flash_prefill_v2_impl<false, false>(
                    kv_fmt, q, cache_k, cache_v, attn_gate, out, d_pos, 0, 0,
                    nullptr, 0, 0, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream)) {
                if (out_fused_gate_done && attn_gate != nullptr) *out_fused_gate_done = true;
                return true;
            }
        } else if (fa_v2_mode >= 2 || (pos0_hint >= 0 && static_cast<int64_t>(pos0_hint) + T <= sw_win)) {
            if (detail::dispatch_flash_prefill_v2_impl<false, true>(
                    kv_fmt, q, cache_k, cache_v, attn_gate, out, d_pos, 0, 0,
                    nullptr, 0, 0, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream)) {
                if (out_fused_gate_done && attn_gate != nullptr) *out_fused_gate_done = true;
                return true;
            }
        }
    }
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_prefill_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_prefill_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_prefill_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_prefill_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_prefill_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 5:
            detail::k_hip_flash_prefill_gqa16_wmma<5><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

}  // namespace strata::glimmer::hip_fa
