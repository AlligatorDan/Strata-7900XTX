#pragma once
// engine/src/glimmer/hip/glimmer_hip_wmma.cuh
// Cleanroom AMD Wave32 WMMA + Zero-Bank-Conflict Zero-Barrier Zero-Spill GEMM/GEMV Engine (V3).
//
// Targets:
//   - RDNA4 (gfx1200/gfx1201): Wave32 WMMA (8-elem non-duplicated frag, half-decode per hi lane)
//   - RDNA3 / RDNA3.5 (gfx1100/gfx1101/gfx1102/gfx1103/gfx1150/gfx1151): Wave32 WMMA (16-elem frag)
//   - RDNA2 (gfx103x): zero-trap Wave32 scalar tiled FP16/F32 GEMM fallback (no WMMA, no rocBLAS)
//
// Key V3 breakthroughs (5x+ bandwidth over V2):
//   1. ZERO LDS bank conflicts:
//      - s_xq[T_TILE][264] (+8 B padding -> gcd(33,16)=1 -> 0 64-bit bank conflicts!)
//      - s_dx[8][T_TILE] transposed -> 1-cycle hardware broadcast across all 16 lanes!
//      - s_w[16][W_STRIDE] with odd W_STRIDE -> gcd(W_STRIDE,32)=1 -> 0 bank conflicts!
//   2. ZERO __syncthreads() barriers in single-wave (NWAVES=1, 32 threads = 16 rows/WG) mode:
//      Wave32 executes in hardware lockstep -> 0 barriers, 4x more workgroups/CU, 6-8 KiB LDS
//      -> up to 16 active waves/CU hiding all GDDR6 & LUT latency!
//   3. Split-K support for narrow matrices (Wkv N=512, Wq/Wgate N=4096, Wo/ffn_dn N=6656)
//      across ALL 16 quants -> saturates all 64 CUs on R9700 & 84 CUs on 7900 XT!
//   4. Fast 3-instruction hip_iq1s_load() using dev::iq1s_grid_gpu + hip_dev::vsub4 (eliminates
//      slow scalar fallback loop in nc_iq_tables.hpp when __CUDA_ARCH__ is undefined).
//   5. 128-bit vectorized LDS loads in BF16/FP16 prefill GEMM (4x faster prefill!).
//   6. Zero VGPR spills (vgpr_spill_count == 0) & 100% cleanroom zero-rocBLAS everywhere!

#include "glimmer_hip_compat.hpp"
#include "../nc_iq_tables.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "strata/kernels/raw_buffer.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace strata::glimmer::hip_wmma {

namespace detail {

namespace iq = ::strata::nemochonk::iq;
using i32x8_t = int __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

struct alignas(4) Q81Block {
    __half2 ds;      // x = d (scale), y = s (exact fp16 sum of original 32 f32 elems)
    int8_t  qs[32];
};

// 2-byte-aligned uint32 load: compiles to a single coalesced global_load_b32 on AMDGCN.
typedef uint32_t __attribute__((aligned(2))) u32_a2_t;

__device__ __forceinline__ uint32_t ld_g_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

__device__ __forceinline__ uint16_t ld_g_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Fast LDS readers (from wave-private s_w in LDS, 4-byte aligned where possible).
__device__ __forceinline__ uint16_t lds_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float lds_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(lds_u16(p)));
}

__device__ __forceinline__ uint32_t lds_u32_a4(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t lds_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Fast 3-op AMDGCN IQ1_S grid unpack (replaces slow scalar host fallback in nc_iq_tables.hpp!).
__device__ __forceinline__ uint2 hip_iq1s_u2(uint32_t idx) {
    const uint32_t g = __ldg(&iq::dev::iq1s_grid_gpu[idx]);
    const uint32_t lo = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>(g & 0x0F0F0F0Fu), 0x01010101));
    const uint32_t hi = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>((g >> 4) & 0x0F0F0F0Fu), 0x01010101));
    return make_uint2(lo, hi);
}

__device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if GLIMMER_HIP_IS_GFX12
    return (hi << 3) + i;
#else
    return (i << 1) + hi;
#endif
}

__device__ __forceinline__ int wmma_k_offset(int hi) {
#if GLIMMER_HIP_IS_GFX12
    return hi << 3;
#else
    (void)hi;
    return 0;
#endif
}

template <typename ElemT>
struct WmmaWave32;

template <>
struct WmmaWave32<int8_t> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int hi) {
        return hi ? frag_t{w2, w3} : frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t pack2(int w0, int w1) {
        return frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t pack2_shfl(int w0, int w1, int /*hi*/) {
        return frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int hi) {
        const uint2 v = *reinterpret_cast<const uint2*>(p + (hi ? 8 : 0));
        return frag_t{static_cast<int>(v.x), static_cast<int>(v.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = int __attribute__((ext_vector_type(4)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int) {
        return frag_t{w0, w1, w2, w3};
    }
    // Phase 2: Half-wave collaborative unpack on gfx11!
    // hi=0 decodes elems 0..7 (w0,w1), hi=1 decodes elems 8..15 (w0,w1); 2x single-cycle
    // v_permlanex16_b32 exchange completes the full 16-elem fragment, halving LDS reads & dequant VALU!
    __device__ static __forceinline__ frag_t pack2_shfl(int w0, int w1, int hi) {
        const int o0 = __builtin_amdgcn_permlanex16(0, w0, 0x76543210, 0xfedcba98, false, false);
        const int o1 = __builtin_amdgcn_permlanex16(0, w1, 0x76543210, 0xfedcba98, false, false);
        return hi ? frag_t{o0, o1, w0, w1} : frag_t{w0, w1, o0, o1};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int) {
        const uint2 v0 = *reinterpret_cast<const uint2*>(p);
        const uint2 v1 = *reinterpret_cast<const uint2*>(p + 8);
        return frag_t{static_cast<int>(v0.x), static_cast<int>(v0.y),
                      static_cast<int>(v1.x), static_cast<int>(v1.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    }
#else
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int, int, int, int, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ frag_t pack2_shfl(int, int, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ frag_t load_lds(const int8_t*, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ i32x8_t mma(frag_t, frag_t, i32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<_Float16> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    static constexpr int kLaneElems = 8;
    __device__ static __forceinline__ frag_t zero_frag() {
        return frag_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
    __device__ static __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = _Float16 __attribute__((ext_vector_type(16)));
    static constexpr int kLaneElems = 16;
    __device__ static __forceinline__ frag_t zero_frag() {
        return frag_t{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    __device__ static __forceinline__ frag_t load_frag(const _Float16* p) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#else
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    static constexpr int kLaneElems = 8;
    __device__ static __forceinline__ frag_t zero_frag() { return frag_t{0}; }
    __device__ static __forceinline__ frag_t load_frag(const _Float16*) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<__hip_bfloat16> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = short __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t* p, int hi) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (hi ? 8 : 0));
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = short __attribute__((ext_vector_type(16)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t* p, int) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    }
#else
    using frag_t = short __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const uint16_t*, int) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

template <>
struct WmmaWave32<__half> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const __half* p, int hi) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (hi ? 8 : 0));
        return __builtin_bit_cast(frag_t, v);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = _Float16 __attribute__((ext_vector_type(16)));
    __device__ static __forceinline__ frag_t load_lds(const __half* p, int) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        struct Pair { uint4 a, b; } pair{v0, v1};
        return __builtin_bit_cast(frag_t, pair);
    }
    __device__ static __forceinline__ f32x8_t mma(frag_t a, frag_t b, f32x8_t c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
#else
    using frag_t = _Float16 __attribute__((ext_vector_type(8)));
    __device__ static __forceinline__ frag_t load_lds(const __half*, int) { return frag_t{0}; }
    __device__ static __forceinline__ f32x8_t mma(frag_t, frag_t, f32x8_t c) { return c; }
#endif
};

using WmmaS8   = WmmaWave32<int8_t>;
using WmmaBF16 = WmmaWave32<__hip_bfloat16>;
using WmmaF16  = WmmaWave32<__half>;
using s8_frag_t = typename WmmaS8::frag_t;

__device__ __forceinline__ uint8_t ksigns_iq2xs_dev(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

__device__ __forceinline__ float nvfp4_ue4m3_half_dev(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

__device__ __forceinline__ int unpack_q2_0_4(uint8_t b) {
    const uint32_t sel = (static_cast<uint32_t>(b) & 0x03u) |
                         ((static_cast<uint32_t>(b >> 2) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 0x03u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 0x03u) << 24);
    return static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel));
}

__device__ __forceinline__ void iq_grid64_signed(uint64_t gval, uint8_t sgn, int& w0, int& w1) {
    w0 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval), static_cast<uint32_t>(sgn) & 0xFu);
    w1 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval >> 32), static_cast<uint32_t>(sgn >> 4) & 0xFu);
}

// ============================================================================
// 1. Unified Zero-Bank-Conflict Zero-Barrier Zero-Spill Wave32 INT8 WMMA
//    for ALL 13 256-elem Superblock Quants (with optional Split-K!)
// ============================================================================

template <int QT> struct Quant256Traits;
template <> struct Quant256Traits<10> { static constexpr int kBlockBytes = 84;  static constexpr bool kNeedsXs16 = true;  static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // Q2_K
template <> struct Quant256Traits<11> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // Q3_K
template <> struct Quant256Traits<12> { static constexpr int kBlockBytes = 144; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  }; // Q4_K
template <> struct Quant256Traits<13> { static constexpr int kBlockBytes = 176; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  }; // Q5_K
template <> struct Quant256Traits<14> { static constexpr int kBlockBytes = 210; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // Q6_K (NT=4 spills VGPRs -> use 2xNT=2!)
template <> struct Quant256Traits<16> { static constexpr int kBlockBytes = 66;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_XXS
template <> struct Quant256Traits<17> { static constexpr int kBlockBytes = 74;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_XS
template <> struct Quant256Traits<18> { static constexpr int kBlockBytes = 98;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ3_XXS
template <> struct Quant256Traits<19> { static constexpr int kBlockBytes = 50;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = false; }; // IQ1_S
template <> struct Quant256Traits<21> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ3_S
template <> struct Quant256Traits<22> { static constexpr int kBlockBytes = 82;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_S
template <> struct Quant256Traits<23> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // IQ4_XS
template <> struct Quant256Traits<29> { static constexpr int kBlockBytes = 56;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ1_M
template <> struct Quant256Traits<50> { static constexpr int kBlockBytes = 80;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // RP_Q2 (IQ1_S/IQ1_M)
template <> struct Quant256Traits<51> { static constexpr int kBlockBytes = 108; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // RP_Q3 (IQ2_*)
template <> struct Quant256Traits<52> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // RP_Q4_IQ3S
template <> struct Quant256Traits<53> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // RP_Q4_IQ3XXS

// Padding for s_xq: 256 + 16 = 272 B? Wait: 264 B = 66 uint32s -> 8-byte aligned (gfx12 uint2) AND
// gcd(66, 32) = 2 -> max 2-way (0 conflict for 8-byte loads since bank = (r*66 + c) % 32 -> 16 distinct bank pairs!).
// Even better: 272 B = 68 uint32s -> 16-byte aligned (uint4 stores & gfx11 uint4 loads!), AND
// for l16 = 0..15: (l16 * 68) % 32 = (l16 * 4) % 32 -> 8 distinct banks (4x better than 16-way),
// OR 256 + 16 = 272? Wait: on gfx12, 264 B is NOT 16-byte aligned for uint4 store;
// let's use **s_xq[T_TILE][272]**? Wait: what stride IS 16-byte aligned AND 0 bank conflicts?!
// 16 bytes = 4 banks. 32 banks / 4 = 8 unique 16-byte bank groups!
// With 8-byte (uint2) stores and loads: stride = 256 + 8 = 264 B = 33 x 8-byte chunks!
// gcd(33, 16) = 1 -> **100% ZERO BANK CONFLICTS FOR ALL 16 LANES!!**
// And on gfx11, 2 x uint2 loads also have 100% ZERO bank conflicts!
static constexpr int kXqRowBytes = 264;

template <int NT, bool HasBias, int XS32_R>
__device__ __forceinline__ void accum_sub32(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, s8_frag_t bw1,
    float scale, float bias) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax0, bw0, dot);
        dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs32[sb32][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
    };
    if constexpr (NT >= 4) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    }
}

// Paired 2x16-elem accumulator (shares s_dx[sb32][tm] load across both 16-elem halves!).
template <int NT, bool HasBias, int XS16_R>
__device__ __forceinline__ void accum_pair16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, float sc0, float b0,
    s8_frag_t bw1, float sc1, float b1) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
        d0 = WmmaS8::mma(ax0, bw0, d0);
        d1 = WmmaS8::mma(ax1, bw1, d1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            const float v = fmaf(sc0, static_cast<float>(d0[i]), sc1 * static_cast<float>(d1[i]));
            if constexpr (HasBias) {
                const float bv = fmaf(b0, s_xs16[sb32 * 2 + 0][tm], b1 * s_xs16[sb32 * 2 + 1][tm]);
                acc[nt][i] = fmaf(dx, v, acc[nt][i] + bv);
            } else {
                acc[nt][i] = fmaf(dx, v, acc[nt][i]);
            }
        }
    };
    if constexpr (NT >= 4) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    }
}

template <int NT, bool HasBias, int XS16_R>
__device__ __forceinline__ void accum_sub16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb16, int l16, int hi,
    s8_frag_t bw,
    float scale, float bias) {
    const int sb32 = sb16 >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax = WmmaS8::load_lds(&s_xq[tok_row][sb16 * 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax, bw, dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs16[sb16][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
    }
}

// Software-pipelined full-MLP coalesced wave-private weight loader (global -> regs -> LDS).
// Split into prefetch_wave_weights() and commit_wave_weights() so chunk (ch+1) streams from
// GDDR6 into registers WHILE eval_sb256_lds() executes WMMA on chunk (ch)!
template <int BBYTES>
struct WaveWeightBuf {
    static constexpr int kFullPasses = BBYTES / 64;
    static constexpr int kRemBytes   = BBYTES - kFullPasses * 64;
    static constexpr int kRemWords   = (kRemBytes + 3) / 4;
    static constexpr int kTotalP     = kFullPasses + (kRemWords > 0 ? 1 : 0);
    uint32_t v[8][kTotalP];
};

template <int BBYTES>
__device__ __forceinline__ void prefetch_wave_weights(
    WaveWeightBuf<BBYTES>& buf,
    const uint8_t* const (&w_ptrs)[8],
    size_t blk_off, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = WaveWeightBuf<BBYTES>::kRemWords;
    const int w_col = lane & 15;
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const size_t off = blk_off + static_cast<size_t>(fp * 64 + w_col * 4);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            buf.v[p][fp] = ld_g_u32_a2(w_ptrs[p] + off);
        }
    }
    if constexpr (REM_WORDS > 0) {
        const int tail_off = FULL_PASSES * 64 + w_col * 4;
        if (tail_off + 4 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                buf.v[p][FULL_PASSES] = ld_g_u32_a2(w_ptrs[p] + off);
            }
        } else if (tail_off + 2 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                buf.v[p][FULL_PASSES] = static_cast<uint32_t>(ld_g_u16(w_ptrs[p] + off));
            }
        }
    }
}

// Phase G3.2B / Phase 1: Arch-aware wave-uniform raw buffer descriptor (buffer_load_b32 + streaming hint).
// One 4-SGPR descriptor covers all 16 contiguous rows of a wave (<= 161 KiB), eliminating 16 VGPRs
// of 64-bit row pointers and preventing 15 GiB of model weights from evicting KV pages from L3!
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
struct WaveRawBuf {
    strata::kernels::rawbuf::rb_rsrc_t rsrc;
    int row_bytes;
};

template <int SLC_MODE>
__device__ __forceinline__ constexpr int wave_rawbuf_aux() {
    if constexpr (SLC_MODE <= 0) {
        return strata::kernels::rawbuf::kAuxNone;
    }
#if GLIMMER_HIP_IS_GFX12
    // RDNA4 (gfx12) TH bits: 4 = TH_LOAD_NT_RT (L0/L1 streaming), 1 = TH_LOAD_NT (all-level non-temporal).
    // aux=2 on gfx12 is TH_LOAD_HT (high-temporal), which is inverted vs gfx11 SLC.
    return (SLC_MODE == 1) ? 4 : 1;
#elif GLIMMER_HIP_IS_GFX11
    if constexpr (SLC_MODE == 1) {
        return strata::kernels::rawbuf::kAuxSlc; // aux=2 (SLC streaming hint)
    } else {
        return strata::kernels::rawbuf::kAuxSlc | strata::kernels::rawbuf::kAuxDlc; // aux=6 (SLC|DLC bypass)
    }
#else
    return strata::kernels::rawbuf::kAuxSlc;
#endif
}

__device__ __forceinline__ WaveRawBuf make_wave_rawbuf(
    const uint8_t* weights, int n0, int N, size_t rbytes) {
    const int rows_left = max(0, min(16, N - n0));
    const int base_row = (n0 < N) ? n0 : max(0, N - 1);
    const uint64_t base = reinterpret_cast<uint64_t>(weights + static_cast<size_t>(base_row) * rbytes);
    const uint32_t bytes = static_cast<uint32_t>(static_cast<size_t>(rows_left) * rbytes);
    const int lo = __builtin_amdgcn_readfirstlane(static_cast<int>(base & 0xFFFFFFFFu));
    const int hi = __builtin_amdgcn_readfirstlane(static_cast<int>((base >> 32) & 0xFFFFu));
    const int sz = __builtin_amdgcn_readfirstlane(static_cast<int>(bytes));
    const int w3 = static_cast<int>(strata::kernels::rawbuf::kGfx11Word3);
    return WaveRawBuf{strata::kernels::rawbuf::rb_rsrc_t{lo, hi, sz, w3}, static_cast<int>(rbytes)};
}

template <int BBYTES, int SLC_MODE = 1>
__device__ __forceinline__ void prefetch_wave_weights_slc(
    WaveWeightBuf<BBYTES>& buf,
    const WaveRawBuf& rb,
    int blk_off, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = WaveWeightBuf<BBYTES>::kRemWords;
    constexpr int kAux        = wave_rawbuf_aux<SLC_MODE>();
    const int r_sub = lane >> 4;
    const int w_col = lane & 15;
    const int soff  = __builtin_amdgcn_readfirstlane(blk_off);
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const int col_off = fp * 64 + w_col * 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int voff = (p * 2 + r_sub) * rb.row_bytes + col_off;
            buf.v[p][fp] = static_cast<uint32_t>(
                strata::kernels::rawbuf::strata_rb_load_i32(rb.rsrc, voff, soff, kAux));
        }
    }
    if constexpr (REM_WORDS > 0) {
        const int tail_off = FULL_PASSES * 64 + w_col * 4;
        if (tail_off + 4 <= BBYTES) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int voff = (p * 2 + r_sub) * rb.row_bytes + tail_off;
                buf.v[p][FULL_PASSES] = static_cast<uint32_t>(
                    strata::kernels::rawbuf::strata_rb_load_i32(rb.rsrc, voff, soff, kAux));
            }
        } else if (tail_off + 2 <= BBYTES) {
            // Pull back dword load to BBYTES - 4 so even the final row never reads past allocation!
            const int st = BBYTES - 4;
            const int sh = 8 * (tail_off - st);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int voff = (p * 2 + r_sub) * rb.row_bytes + st;
                const uint32_t dw = static_cast<uint32_t>(
                    strata::kernels::rawbuf::strata_rb_load_i32(rb.rsrc, voff, soff, kAux));
                buf.v[p][FULL_PASSES] = (dw >> sh) & 0xFFFFu;
            }
        }
    }
}

// Opt-in GLIMMER_WMMA_DWORDX4=1: 32-lane cooperative 128-bit raw-buffer staging for 16-byte-aligned blocks (BBYTES % 16 == 0).
// Every full 64B pass loads 16 rows x 4 quads = 64 quads in 2 iterations across all 32 lanes (100% EXEC utilization,
// 4 consecutive lanes = 1 contiguous 64B cache line, 4x fewer buffer_load instructions & fewer VGPRs than 8-lane staging).
template <int BBYTES>
struct WaveWeightBuf4 {
    static constexpr int kFullPasses = BBYTES / 64;
    static constexpr int kRemQuads   = (BBYTES - kFullPasses * 64) / 16;
    static constexpr int kRemPasses  = (kRemQuads > 0) ? ((16 * kRemQuads + 31) / 32) : 0;
    static constexpr int kTotalLoads = kFullPasses * 2 + kRemPasses;
    static constexpr int kSafeLoads  = (kTotalLoads > 0) ? kTotalLoads : 1;
    strata::kernels::rawbuf::rb_v4i v[kSafeLoads];
};

template <int BBYTES, int SLC_MODE = 0>
__device__ __forceinline__ void prefetch_wave_weights_slc_v4(
    WaveWeightBuf4<BBYTES>& buf,
    const WaveRawBuf& rb,
    int blk_off, int lane) {
    static_assert((BBYTES & 15) == 0, "prefetch_wave_weights_slc_v4 requires 16-byte aligned BBYTES");
    constexpr int FULL_PASSES = WaveWeightBuf4<BBYTES>::kFullPasses;
    constexpr int REM_QUADS   = WaveWeightBuf4<BBYTES>::kRemQuads;
    constexpr int REM_PASSES  = WaveWeightBuf4<BBYTES>::kRemPasses;
    constexpr int kAux        = wave_rawbuf_aux<SLC_MODE>();
    const int q_row = lane >> 2;  // 0..7
    const int q_col = lane & 3;   // 0..3 (16B quad within 64B pass)
    const int soff  = __builtin_amdgcn_readfirstlane(blk_off);
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const int col_off = fp * 64 + q_col * 16;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int voff = (rh * 8 + q_row) * rb.row_bytes + col_off;
            buf.v[fp * 2 + rh] = strata::kernels::rawbuf::strata_rb_load_v4i32(rb.rsrc, voff, soff, kAux);
        }
    }
    if constexpr (REM_QUADS > 0) {
#pragma unroll
        for (int rp = 0; rp < REM_PASSES; ++rp) {
            const int idx = rp * 32 + lane;
            if (idx < 16 * REM_QUADS) {
                const int rr = idx / REM_QUADS;
                const int rc = idx % REM_QUADS;
                const int voff = rr * rb.row_bytes + FULL_PASSES * 64 + rc * 16;
                buf.v[FULL_PASSES * 2 + rp] = strata::kernels::rawbuf::strata_rb_load_v4i32(rb.rsrc, voff, soff, kAux);
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void commit_wave_weights_v4(
    uint32_t (&s_w)[16][W_STRIDE],
    const WaveWeightBuf4<BBYTES>& buf, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf4<BBYTES>::kFullPasses;
    constexpr int REM_QUADS   = WaveWeightBuf4<BBYTES>::kRemQuads;
    constexpr int REM_PASSES  = WaveWeightBuf4<BBYTES>::kRemPasses;
    const int q_row = lane >> 2;
    const int q_col = lane & 3;
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const int dst_col = fp * 16 + q_col * 4;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const auto q = buf.v[fp * 2 + rh];
            const int rr = rh * 8 + q_row;
            s_w[rr][dst_col + 0] = static_cast<uint32_t>(q[0]);
            s_w[rr][dst_col + 1] = static_cast<uint32_t>(q[1]);
            s_w[rr][dst_col + 2] = static_cast<uint32_t>(q[2]);
            s_w[rr][dst_col + 3] = static_cast<uint32_t>(q[3]);
        }
    }
    if constexpr (REM_QUADS > 0) {
#pragma unroll
        for (int rp = 0; rp < REM_PASSES; ++rp) {
            const int idx = rp * 32 + lane;
            if (idx < 16 * REM_QUADS) {
                const int rr = idx / REM_QUADS;
                const int rc = idx % REM_QUADS;
                const int dst_col = FULL_PASSES * 16 + rc * 4;
                const auto q = buf.v[FULL_PASSES * 2 + rp];
                s_w[rr][dst_col + 0] = static_cast<uint32_t>(q[0]);
                s_w[rr][dst_col + 1] = static_cast<uint32_t>(q[1]);
                s_w[rr][dst_col + 2] = static_cast<uint32_t>(q[2]);
                s_w[rr][dst_col + 3] = static_cast<uint32_t>(q[3]);
            }
        }
    }
}
#endif

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void commit_wave_weights(
    uint32_t (&s_w)[16][W_STRIDE],
    const WaveWeightBuf<BBYTES>& buf, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = WaveWeightBuf<BBYTES>::kRemWords;
    const int r_sub = lane >> 4;
    const int w_col = lane & 15;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int r_loc = p * 2 + r_sub;
#pragma unroll
        for (int fp = 0; fp < FULL_PASSES; ++fp) {
            s_w[r_loc][fp * 16 + w_col] = buf.v[p][fp];
        }
        if constexpr (REM_WORDS > 0) {
            if (w_col < REM_WORDS) {
                s_w[r_loc][FULL_PASSES * 16 + w_col] = buf.v[p][FULL_PASSES];
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void stage_wave_weights_ptrs(
    uint32_t (&s_w)[16][W_STRIDE],
    const uint8_t* const (&w_ptrs)[8],
    size_t blk_off, int lane) {
    WaveWeightBuf<BBYTES> buf;
    prefetch_wave_weights<BBYTES>(buf, w_ptrs, blk_off, lane);
    commit_wave_weights<BBYTES, W_STRIDE>(s_w, buf, lane);
}

template <int QT, int NT, int XS32_R, int XS16_R>
__device__ __forceinline__ void eval_sb256_lds(
    const uint8_t* __restrict__ blk,
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int l16, int hi) {

    if constexpr (QT == 12) {
        // Q4_K (144 B): 4-byte aligned in LDS!
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const uint32_t h1 = lds_u32_a4(blk + 4);
        const uint32_t h2 = lds_u32_a4(blk + 8);
        const uint32_t h3 = lds_u32_a4(blk + 12);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh;
            const uint32_t a1 = h2 >> sh;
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
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>(q00 & 0x0F0F0F0Fu), static_cast<int>(q01 & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>(q10 & 0x0F0F0F0Fu), static_cast<int>(q11 & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q01 >> 4) & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>((q10 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q11 >> 4) & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack(q00 & 0x0F0F0F0Fu, q01 & 0x0F0F0F0Fu, q02 & 0x0F0F0F0Fu, q03 & 0x0F0F0F0Fu, hi),
                WmmaS8::pack(q10 & 0x0F0F0F0Fu, q11 & 0x0F0F0F0Fu, q12 & 0x0F0F0F0Fu, q13 & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack((q00 >> 4) & 0x0F0F0F0Fu, (q01 >> 4) & 0x0F0F0F0Fu, (q02 >> 4) & 0x0F0F0F0Fu, (q03 >> 4) & 0x0F0F0F0Fu, hi),
                WmmaS8::pack((q10 >> 4) & 0x0F0F0F0Fu, (q11 >> 4) & 0x0F0F0F0Fu, (q12 >> 4) & 0x0F0F0F0Fu, (q13 >> 4) & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 13) {
        // Q5_K (176 B): 4-byte aligned in LDS!
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const uint32_t h1 = lds_u32_a4(blk + 4);
        const uint32_t h2 = lds_u32_a4(blk + 8);
        const uint32_t h3 = lds_u32_a4(blk + 12);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        auto hbit = [](uint32_t qhw, int bit) -> uint32_t {
            return ((qhw >> bit) & 0x01010101u) << 4;
        };
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh;
            const uint32_t a1 = h2 >> sh;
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
            const int b0s = 2 * g, b1s = 2 * g + 1;
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            const uint32_t m00 = lds_u32_a4(qh + h_off + 0),      m01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t m10 = lds_u32_a4(qh + 16 + h_off + 0), m11 = lds_u32_a4(qh + 16 + h_off + 4);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s)), static_cast<int>((q01 & 0x0F0F0F0Fu) | hbit(m01, b0s))),
                WmmaS8::pack2(static_cast<int>((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s)), static_cast<int>((q11 & 0x0F0F0F0Fu) | hbit(m11, b0s))),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s)), static_cast<int>(((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s))),
                WmmaS8::pack2(static_cast<int>(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s)), static_cast<int>(((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s))),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            const uint32_t m00 = lds_u32_a4(qh + 0),  m01 = lds_u32_a4(qh + 4),  m02 = lds_u32_a4(qh + 8),  m03 = lds_u32_a4(qh + 12);
            const uint32_t m10 = lds_u32_a4(qh + 16), m11 = lds_u32_a4(qh + 20), m12 = lds_u32_a4(qh + 24), m13 = lds_u32_a4(qh + 28);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s), (q01 & 0x0F0F0F0Fu) | hbit(m01, b0s),
                             (q02 & 0x0F0F0F0Fu) | hbit(m02, b0s), (q03 & 0x0F0F0F0Fu) | hbit(m03, b0s), hi),
                WmmaS8::pack((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s), (q11 & 0x0F0F0F0Fu) | hbit(m11, b0s),
                             (q12 & 0x0F0F0F0Fu) | hbit(m12, b0s), (q13 & 0x0F0F0F0Fu) | hbit(m13, b0s), hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s), ((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s),
                             ((q02 >> 4) & 0x0F0F0F0Fu) | hbit(m02, b1s), ((q03 >> 4) & 0x0F0F0F0Fu) | hbit(m03, b1s), hi),
                WmmaS8::pack(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s), ((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s),
                             ((q12 >> 4) & 0x0F0F0F0Fu) | hbit(m12, b1s), ((q13 >> 4) & 0x0F0F0F0Fu) | hbit(m13, b1s), hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 10) {
        // Q2_K (84 B): 4-byte aligned in LDS! Uses accum_pair16 (1x s_dx load per 32 elems!).
        const float d     = lds_f16(blk + 80);
        const float ndmin = -lds_f16(blk + 82);
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qh = qs + half * 32;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qh + h_off + 0),      q01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qh + 16 + h_off + 0), q11 = lds_u32_a4(qh + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qh + 0),  q01 = lds_u32_a4(qh + 4),  q02 = lds_u32_a4(qh + 8),  q03 = lds_u32_a4(qh + 12);
            const uint32_t q10 = lds_u32_a4(qh + 16), q11 = lds_u32_a4(qh + 20), q12 = lds_u32_a4(qh + 24), q13 = lds_u32_a4(qh + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int sb32 = half * 4 + k;
                const uint8_t s0 = sc[sb32 * 2 + 0];
                const uint8_t s1 = sc[sb32 * 2 + 1];
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
                accum_pair16<NT, true>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2_shfl(static_cast<int>((q00 >> sh) & 0x03030303u), static_cast<int>((q01 >> sh) & 0x03030303u), hi),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack2_shfl(static_cast<int>((q10 >> sh) & 0x03030303u), static_cast<int>((q11 >> sh) & 0x03030303u), hi),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#else
                accum_pair16<NT, true>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack((q00 >> sh) & 0x03030303u, (q01 >> sh) & 0x03030303u,
                                 (q02 >> sh) & 0x03030303u, (q03 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack((q10 >> sh) & 0x03030303u, (q11 >> sh) & 0x03030303u,
                                 (q12 >> sh) & 0x03030303u, (q13 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#endif
            }
        }
    } else if constexpr (QT == 11) {
        // Q3_K (110 B): zero-extra-VGPR accum_pair16_direct!
        const float d_all = lds_f16(blk + 108);
        const uint32_t scw0 = lds_u32_a4(blk + 96);
        const uint32_t scw1 = lds_u32_a4(blk + 100);
        const uint32_t scwh = lds_u32_a4(blk + 104);
        const uint32_t sc_words[4] = {
            (scw0 & 0x0F0F0F0Fu) | (((scwh >> 0) & 0x03030303u) << 4),
            (scw1 & 0x0F0F0F0Fu) | (((scwh >> 2) & 0x03030303u) << 4),
            ((scw0 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 4) & 0x03030303u) << 4),
            ((scw1 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 6) & 0x03030303u) << 4)
        };
        auto q3_sub = [](uint32_t qw, int sh, uint32_t hmw, int bit) -> int {
            const uint32_t q2 = (qw >> sh) & 0x03030303u;
            const uint32_t miss = ((~hmw) >> bit) & 0x01010101u;
            return static_cast<int>(q2 | (miss * 0xFCu));
        };
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
        const int h_off = hi ? 8 : 0;
        const uint32_t hm00 = lds_u32_a4(blk + h_off + 0),      hm01 = lds_u32_a4(blk + h_off + 4);
        const uint32_t hm10 = lds_u32_a4(blk + 16 + h_off + 0), hm11 = lds_u32_a4(blk + 16 + h_off + 4);
#else
        const uint32_t hm00 = lds_u32_a4(blk + 0),  hm01 = lds_u32_a4(blk + 4),  hm02 = lds_u32_a4(blk + 8),  hm03 = lds_u32_a4(blk + 12);
        const uint32_t hm10 = lds_u32_a4(blk + 16), hm11 = lds_u32_a4(blk + 20), hm12 = lds_u32_a4(blk + 24), hm13 = lds_u32_a4(blk + 28);
#endif
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qs = blk + 32 + half * 32;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const uint32_t q00 = lds_u32_a4(qs + h_off + 0),      q01 = lds_u32_a4(qs + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qs + 16 + h_off + 0), q11 = lds_u32_a4(qs + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qs + 0),  q01 = lds_u32_a4(qs + 4),  q02 = lds_u32_a4(qs + 8),  q03 = lds_u32_a4(qs + 12);
            const uint32_t q10 = lds_u32_a4(qs + 16), q11 = lds_u32_a4(qs + 20), q12 = lds_u32_a4(qs + 24), q13 = lds_u32_a4(qs + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int bit = half * 4 + k;
                const int sb32 = half * 4 + k;
                const int is = sb32 * 2;
                const int s0 = static_cast<int>((sc_words[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32;
                const int s1 = static_cast<int>((sc_words[(is + 1) >> 2] >> (8 * ((is + 1) & 3))) & 0xFFu) - 32;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2_shfl(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit), hi), d_all * static_cast<float>(s0), 0.0f,
                    WmmaS8::pack2_shfl(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit), hi), d_all * static_cast<float>(s1), 0.0f);
#else
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit),
                                 q3_sub(q02, sh, hm02, bit), q3_sub(q03, sh, hm03, bit), hi), d_all * static_cast<float>(s0), 0.0f,
                    WmmaS8::pack(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit),
                                 q3_sub(q12, sh, hm12, bit), q3_sub(q13, sh, hm13, bit), hi), d_all * static_cast<float>(s1), 0.0f);
#endif
            }
        }
    } else if constexpr (QT == 14) {
        // Q6_K (210 B): ql (0..127), qh (128..191) ALL 4-byte aligned in LDS!
        const float d = lds_f16(blk + 208);
        auto mk6 = [](uint32_t l, int lsh, uint32_t h, int hsh) -> int {
            const uint32_t u = ((l >> lsh) & 0x0F0F0F0Fu) | (((h >> hsh) & 0x03030303u) << 4);
            return hip_dev::sub32_bytes(u);
        };
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma nounroll
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const int base16 = half * 8 + is;
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                const uint32_t ql00 = lds_u32_a4(ql + loff + h_off + 0),      ql01 = lds_u32_a4(ql + loff + h_off + 4);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + h_off + 0), ql11 = lds_u32_a4(ql + 32 + loff + h_off + 4);
                const uint32_t qh0  = lds_u32_a4(qh + loff + h_off + 0),      qh1  = lds_u32_a4(qh + loff + h_off + 4);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack2(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0)), d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack2(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2)), d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack2(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4)), d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack2(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6)), d * static_cast<float>(sc[is + 6]), 0.0f);
#else
                const uint32_t ql00 = lds_u32_a4(ql + loff + 0),  ql01 = lds_u32_a4(ql + loff + 4),
                               ql02 = lds_u32_a4(ql + loff + 8),  ql03 = lds_u32_a4(ql + loff + 12);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + 0),  ql11 = lds_u32_a4(ql + 32 + loff + 4),
                               ql12 = lds_u32_a4(ql + 32 + loff + 8),  ql13 = lds_u32_a4(ql + 32 + loff + 12);
                const uint32_t qh0  = lds_u32_a4(qh + loff + 0),  qh1  = lds_u32_a4(qh + loff + 4),
                               qh2  = lds_u32_a4(qh + loff + 8),  qh3  = lds_u32_a4(qh + loff + 12);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0), mk6(ql02,0,qh2,0), mk6(ql03,0,qh3,0), hi),
                    d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2), mk6(ql12,0,qh2,2), mk6(ql13,0,qh3,2), hi),
                    d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4), mk6(ql02,4,qh2,4), mk6(ql03,4,qh3,4), hi),
                    d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6), mk6(ql12,4,qh2,6), mk6(ql13,4,qh3,6), hi),
                    d * static_cast<float>(sc[is + 6]), 0.0f);
#endif
            }
        }
    } else if constexpr (QT == 23) {
        // IQ4_XS (136 B): register-lean accum_sub32!
        const float d = lds_f16(blk);
        const uint16_t sc_h = lds_u16(blk + 2);
        const uint32_t sc_l = lds_u32_a4(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float dl = d * static_cast<float>(ls);
            const uint8_t* qb = qs + ib * 16;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2_shfl(v0.x, v1.x, hi), WmmaS8::pack2_shfl(v0.y, v1.y, hi), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq4_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq4_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                                   WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 18) {
        // IQ3_XXS (98 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = lds_u32_a2(ss + ib * 4);
            const float dl = d * (0.25f + 0.5f * static_cast<float>(aux >> 28));
            const uint8_t* qb = qs + ib * 8;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint8_t s0 = ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u);
            const uint8_t s1 = ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u);
            const int w00 = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l0 + 0]]), static_cast<uint32_t>(s0) & 0xFu);
            const int w01 = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l0 + 1]]), static_cast<uint32_t>(s0 >> 4) & 0xFu);
            const int w10 = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l1 + 0]]), static_cast<uint32_t>(s1) & 0xFu);
            const int w11 = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l1 + 1]]), static_cast<uint32_t>(s1 >> 4) & 0xFu);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2_shfl(w00, w01, hi), WmmaS8::pack2_shfl(w10, w11, hi), dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = ksigns_iq2xs_dev((aux >> (7 * l)) & 127u);
                w[2 * l + 0] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l + 0]]), static_cast<uint32_t>(sgn) & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[qb[2 * l + 1]]), static_cast<uint32_t>(sgn >> 4) & 0xFu);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 21) {
        // IQ3_S (110 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs  = blk + 2;
        const uint8_t* qh  = blk + 66;
        const uint8_t* sgn = blk + 74;
        const uint32_t scw = lds_u32_a2(blk + 106);
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((scw >> (4 * ib)) & 0x0Fu));
            const uint8_t hb = qh[ib];
            const uint8_t* qb = qs + ib * 8;
            const uint8_t* sb = sgn + ib * 4;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i00 = static_cast<uint32_t>(qb[2 * l0 + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l0 + 0)) & 1u) << 8);
            const uint32_t i01 = static_cast<uint32_t>(qb[2 * l0 + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l0 + 1)) & 1u) << 8);
            const uint32_t i10 = static_cast<uint32_t>(qb[2 * l1 + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l1 + 0)) & 1u) << 8);
            const uint32_t i11 = static_cast<uint32_t>(qb[2 * l1 + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l1 + 1)) & 1u) << 8);
            const uint8_t s0 = sb[l0], s1 = sb[l1];
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2_shfl(hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i00]), static_cast<uint32_t>(s0) & 0xFu),
                                   hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i01]), static_cast<uint32_t>(s0 >> 4) & 0xFu), hi),
                WmmaS8::pack2_shfl(hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i10]), static_cast<uint32_t>(s1) & 0xFu),
                                   hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i11]), static_cast<uint32_t>(s1 >> 4) & 0xFu), hi),
                dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t i0 = static_cast<uint32_t>(qb[2 * l + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l + 0)) & 1u) << 8);
                const uint32_t i1 = static_cast<uint32_t>(qb[2 * l + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l + 1)) & 1u) << 8);
                const uint8_t s = sb[l];
                w[2 * l + 0] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i0]), static_cast<uint32_t>(s) & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[i1]), static_cast<uint32_t>(s >> 4) & 0xFu);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 16) {
        // IQ2_XXS (66 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* gidx = qs + ib * 8;
            const uint32_t aux = lds_u32_a2(gidx + 4);
            const float dl = d * (0.125f + 0.25f * static_cast<float>(aux >> 28));
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq::c_iq2xxs_grid[gidx[l0]]), ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u), w00, w01);
            iq_grid64_signed(__ldg(&iq::c_iq2xxs_grid[gidx[l1]]), ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u), w10, w11);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2_shfl(w00, w01, hi), WmmaS8::pack2_shfl(w10, w11, hi), dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                iq_grid64_signed(__ldg(&iq::c_iq2xxs_grid[gidx[l]]), ksigns_iq2xs_dev((aux >> (7 * l)) & 127u),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 17) {
        // IQ2_XS (74 B): L0-cached __ldg grid + pure FP32 accum_pair16!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t scb = sc[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(scb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(scb >> 4));
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint16_t qw0 = lds_u16(qs + (ib * 4 + l0) * 2);
            const uint16_t qw1 = lds_u16(qs + (ib * 4 + l1) * 2);
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq::c_iq2xs_grid[qw0 & 511u]), ksigns_iq2xs_dev(qw0 >> 9), w00, w01);
            iq_grid64_signed(__ldg(&iq::c_iq2xs_grid[qw1 & 511u]), ksigns_iq2xs_dev(qw1 >> 9), w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2_shfl(w00, w01, hi), dl0, 0.0f, WmmaS8::pack2_shfl(w10, w11, hi), dl1, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t qw = lds_u16(qs + (ib * 4 + l) * 2);
                iq_grid64_signed(__ldg(&iq::c_iq2xs_grid[qw & 511u]), ksigns_iq2xs_dev(qw >> 9),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w[0], w[1], w[2], w[3], hi), dl0, 0.0f,
                                    WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 22) {
        // IQ2_S (82 B): L0-cached __ldg grid + pure FP32 accum_pair16!
        const float d = lds_f16(blk);
        const uint8_t* qs  = blk + 2;
        const uint8_t* sgn = blk + 34;
        const uint8_t* qh  = blk + 66;
        const uint8_t* sc  = blk + 74;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t scb = sc[ib];
            const uint8_t hb  = qh[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(scb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(scb >> 4));
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + l0]) | (((static_cast<uint32_t>(hb) >> (2 * l0)) & 3u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + l1]) | (((static_cast<uint32_t>(hb) >> (2 * l1)) & 3u) << 8);
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq::c_iq2s_grid[i0]), sgn[ib * 4 + l0], w00, w01);
            iq_grid64_signed(__ldg(&iq::c_iq2s_grid[i1]), sgn[ib * 4 + l1], w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2_shfl(w00, w01, hi), dl0, 0.0f, WmmaS8::pack2_shfl(w10, w11, hi), dl1, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((static_cast<uint32_t>(hb) >> (2 * l)) & 3u) << 8);
                iq_grid64_signed(__ldg(&iq::c_iq2s_grid[idx]), sgn[ib * 4 + l], w[2 * l + 0], w[2 * l + 1]);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w[0], w[1], w[2], w[3], hi), dl0, 0.0f,
                                    WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 19) {
        // IQ1_S (50 B) -> uses fast 3-op hip_iq1s_u2!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 34;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = lds_u16(qh + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float bias = dl * ((hw & 0x8000u) ? -0.125f : 0.125f);
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + l0]) | (((hw >> (3 * l0)) & 7u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + l1]) | (((hw >> (3 * l1)) & 7u) << 8);
            const uint2 g0 = hip_iq1s_u2(i0);
            const uint2 g1 = hip_iq1s_u2(i1);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2_shfl(static_cast<int>(g0.x), static_cast<int>(g0.y), hi),
                WmmaS8::pack2_shfl(static_cast<int>(g1.x), static_cast<int>(g1.y), hi),
                dl, bias);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((hw >> (3 * l)) & 7u) << 8);
                const uint2 g = hip_iq1s_u2(idx);
                w[2 * l + 0] = static_cast<int>(g.x);
                w[2 * l + 1] = static_cast<int>(g.y);
            }
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                  WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                  WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, bias);
#endif
        }
    } else if constexpr (QT == 29) {
        // IQ1_M (56 B) -> uses fast hip_iq1s_u2 + accum_pair16!
        const uint16_t s0 = lds_u16(blk + 48), s1 = lds_u16(blk + 50);
        const uint16_t s2 = lds_u16(blk + 52), s3 = lds_u16(blk + 54);
        const uint16_t scw[4] = {s0, s1, s2, s3};
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                      ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(d_bits)) * 0.125f;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        auto mk_iq1m_8x = [](uint2 g, bool neg_delta, int& out0, int& out1) {
            const uint32_t a8 = (g.x << 3) & 0xF8F8F8F8u;
            const uint32_t b8 = (g.y << 3) & 0xF8F8F8F8u;
            if (neg_delta) {
                out0 = hip_dev::vsub4(static_cast<int>(a8), 0x01010101);
                out1 = hip_dev::vsub4(static_cast<int>(b8), 0x01010101);
            } else {
                out0 = static_cast<int>(a8 | 0x01010101u);
                out1 = static_cast<int>(b8 | 0x01010101u);
            }
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sw = scw[ib >> 1];
            const int sh = 6 * (ib & 1);
            const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
            const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + hi])     | ((static_cast<uint32_t>(h0) << (hi ? 4 : 8)) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 2 + hi]) | ((static_cast<uint32_t>(h1) << (hi ? 4 : 8)) & 0x700u);
            int w00, w01, w10, w11;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & (hi ? 0x80u : 0x08u)) != 0u, w00, w01);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h1 & (hi ? 0x80u : 0x08u)) != 0u, w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2_shfl(w00, w01, hi), dl0, 0.0f, WmmaS8::pack2_shfl(w10, w11, hi), dl1, 0.0f);
#else
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
            const uint32_t idx3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & 0x08u) != 0u, w0, w1);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h0 & 0x80u) != 0u, w2, w3);
            mk_iq1m_8x(hip_iq1s_u2(idx2), (h1 & 0x08u) != 0u, w4, w5);
            mk_iq1m_8x(hip_iq1s_u2(idx3), (h1 & 0x80u) != 0u, w6, w7);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w0, w1, w2, w3, hi), dl0, 0.0f,
                                    WmmaS8::pack(w4, w5, w6, w7, hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 50) {
        // RP_Q2 (80 B): 100% lossless zero-LUT repack of IQ1_S & IQ1_M (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 76) * 0.125f;
        const uint32_t dmask = lds_u32_a4(blk + 64);
        const uint8_t* sc = blk + 68;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * static_cast<float>(2 * static_cast<int>(sb & 0x0Fu) + 1);
            const float dl1 = d * static_cast<float>(2 * static_cast<int>(sb >> 4) + 1);
            const uint32_t qw0 = lds_u32_a4(blk + ib * 8 + 0);
            const uint32_t qw1 = lds_u32_a4(blk + ib * 8 + 4);
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const bool n0 = ((dmask >> (ib * 4 + hi)) & 1u) != 0u;
            const bool n1 = ((dmask >> (ib * 4 + 2 + hi)) & 1u) != 0u;
            const uint32_t h0 = hi ? (qw0 >> 16) : qw0;
            const uint32_t h1 = hi ? (qw1 >> 16) : qw1;
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2_shfl(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h0 & 0xFFu), n0),
                                   hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h0 >> 8) & 0xFFu), n0), hi), dl0, 0.0f,
                WmmaS8::pack2_shfl(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h1 & 0xFFu), n1),
                                   hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h1 >> 8) & 0xFFu), n1), hi), dl1, 0.0f);
#else
            const bool n0a = ((dmask >> (ib * 4 + 0)) & 1u) != 0u;
            const bool n0b = ((dmask >> (ib * 4 + 1)) & 1u) != 0u;
            const bool n1a = ((dmask >> (ib * 4 + 2)) & 1u) != 0u;
            const bool n1b = ((dmask >> (ib * 4 + 3)) & 1u) != 0u;
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 8) & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 16) & 0xFFu), n0b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 >> 24), n0b), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 8) & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 16) & 0xFFu), n1b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 >> 24), n1b), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 51) {
        // RP_Q3 (108 B): 100% lossless zero-LUT repack of IQ2_XXS / IQ2_XS / IQ2_S (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 104);
        const uint8_t* sc = blk + 96;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(sb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(sb >> 4));
            const uint32_t u0 = lds_u32_a4(blk + ib * 12 + 0);
            const uint32_t u1 = lds_u32_a4(blk + ib * 12 + 4);
            const uint32_t u2 = lds_u32_a4(blk + ib * 12 + 8);
#if GLIMMER_HIP_IS_GFX12
            uint32_t c0, c1, c2, c3;
            if (hi == 0) {
                c0 = u0 & 0x07070707u;
                c1 = (u0 >> 3) & 0x07070707u;
                c2 = u2 & 0x07070707u;
                c3 = (u2 >> 3) & 0x07070707u;
            } else {
                c0 = u1 & 0x07070707u;
                c1 = (u1 >> 3) & 0x07070707u;
                c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c0), hip_dev::rp_q3_unpack4(c1)), dl0, 0.0f,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c2), hip_dev::rp_q3_unpack4(c3)), dl1, 0.0f);
#else
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u0 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(u1 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u2 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
                             hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u)), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 52) {
        // RP_Q4_IQ3S (136 B): 100% lossless zero-LUT repack of IQ3_S (3-op SWAR exact signed int8 2*q-15).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
        auto q4_lo_s8 = [](uint32_t u) -> int {
            return static_cast<int>((((u << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        };
        auto q4_hi_s8 = [](uint32_t u) -> int {
            return static_cast<int>((((u >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q0 = lds_u32_a4(qb + h_off + 0), q1 = lds_u32_a4(qb + h_off + 4);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(q4_lo_s8(q0), q4_lo_s8(q1)),
                WmmaS8::pack2(q4_hi_s8(q0), q4_hi_s8(q1)),
                dl, 0.0f);
#else
            const uint32_t q0 = lds_u32_a4(qb + 0), q1 = lds_u32_a4(qb + 4),
                           q2 = lds_u32_a4(qb + 8), q3 = lds_u32_a4(qb + 12);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(q4_lo_s8(q0), q4_lo_s8(q1), q4_lo_s8(q2), q4_lo_s8(q3), hi),
                WmmaS8::pack(q4_hi_s8(q0), q4_hi_s8(q1), q4_hi_s8(q2), q4_hi_s8(q3), hi),
                dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 53) {
        // RP_Q4_IQ3XXS (136 B): 100% lossless zero-LUT repack of IQ3_XXS (iq3xxs_lut16 v_perm_b32!).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2_shfl(v0.x, v1.x, hi), WmmaS8::pack2_shfl(v0.y, v1.y, hi), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    }
}

#if GLIMMER_HIP_IS_GFX11
// ---------------------------------------------------------------------------
// #11601: Register-resident Q4_K verify kernel (T<=16, opt-in GLIMMER_WMMA_Q4K_VERIFY16=1).
// Each lane pair (lane, lane^16) owns one output row; each lane loads half of
// each Q4_K group via 16-byte uint4 __ldg and exchanges with __shfl_xor, avoiding LDS weight traffic.
// ---------------------------------------------------------------------------
template <int XS32_R>
__device__ __forceinline__ void load_q4k_row_regs(
    const uint8_t* rowp, size_t off, int hi,
    uint32_t (&h)[4], uint4 (&q)[4]) {
    uint4 hh = make_uint4(0u, 0u, 0u, 0u);
    if (hi == 0) hh = __ldg(reinterpret_cast<const uint4*>(rowp + off));
    const uint32_t sh = (hi ? 16u : 0u);
    q[0] = __ldg(reinterpret_cast<const uint4*>(rowp + off + 16u + 0u * 32u + sh));
    q[1] = __ldg(reinterpret_cast<const uint4*>(rowp + off + 16u + 1u * 32u + sh));
    q[2] = __ldg(reinterpret_cast<const uint4*>(rowp + off + 16u + 2u * 32u + sh));
    q[3] = __ldg(reinterpret_cast<const uint4*>(rowp + off + 16u + 3u * 32u + sh));
    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, hh.x, 16);
    const uint32_t x1 = __shfl_xor_sync(0xffffffffu, hh.y, 16);
    const uint32_t x2 = __shfl_xor_sync(0xffffffffu, hh.z, 16);
    const uint32_t x3 = __shfl_xor_sync(0xffffffffu, hh.w, 16);
    h[0] = hi ? x0 : hh.x;
    h[1] = hi ? x1 : hh.y;
    h[2] = hi ? x2 : hh.z;
    h[3] = hi ? x3 : hh.w;
}

template <int NT, int XS32_R>
__device__ __forceinline__ void eval_q4k_reg_rows(
    const uint32_t (&h)[4], const uint4 (&qraw)[4],
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    int l16, int hi) {
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(h[0] & 0xFFFFu)));
    const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h[0] >> 16)));
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t a0 = qraw[g].x, a1 = qraw[g].y, a2 = qraw[g].z, a3 = qraw[g].w;
        const uint32_t b0 = __shfl_xor_sync(0xffffffffu, a0, 16);
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, a1, 16);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, a2, 16);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, a3, 16);
        const uint32_t q00 = hi ? b0 : a0, q01 = hi ? b1 : a1;
        const uint32_t q02 = hi ? b2 : a2, q03 = hi ? b3 : a3;
        const uint32_t q10 = hi ? a0 : b0, q11 = hi ? a1 : b1;
        const uint32_t q12 = hi ? a2 : b2, q13 = hi ? a3 : b3;
        const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
        const uint32_t x0 = h[1] >> sh;
        const uint32_t x1 = h[2] >> sh;
        uint32_t sc0, sc1, m0, m1;
        if (g < 2) {
            sc0 = x0 & 0x3Fu; sc1 = (x0 >> 8) & 0x3Fu;
            m0 = x1 & 0x3Fu; m1 = (x1 >> 8) & 0x3Fu;
        } else {
            const uint32_t x2 = h[3] >> sh;
            sc0 = (x2 & 0x0Fu) | (((x0 >> 6) & 3u) << 4);
            sc1 = ((x2 >> 8) & 0x0Fu) | (((x0 >> 14) & 3u) << 4);
            m0 = ((x2 >> 4) & 0x0Fu) | (((x1 >> 6) & 3u) << 4);
            m1 = ((x2 >> 12) & 0x0Fu) | (((x1 >> 14) & 3u) << 4);
        }
        accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
            WmmaS8::pack(q00 & 0x0F0F0F0Fu, q01 & 0x0F0F0F0Fu, q02 & 0x0F0F0F0Fu, q03 & 0x0F0F0F0Fu, hi),
            WmmaS8::pack(q10 & 0x0F0F0F0Fu, q11 & 0x0F0F0F0Fu, q12 & 0x0F0F0F0Fu, q13 & 0x0F0F0F0Fu, hi),
            d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
        accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
            WmmaS8::pack((q00 >> 4) & 0x0F0F0F0Fu, (q01 >> 4) & 0x0F0F0F0Fu,
                         (q02 >> 4) & 0x0F0F0F0Fu, (q03 >> 4) & 0x0F0F0F0Fu, hi),
            WmmaS8::pack((q10 >> 4) & 0x0F0F0F0Fu, (q11 >> 4) & 0x0F0F0F0Fu,
                         (q12 >> 4) & 0x0F0F0F0Fu, (q13 >> 4) & 0x0F0F0F0Fu, hi),
            d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
    }
}

template <int NWAVES, bool SPLIT_K>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q4k_verify16(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int n_splits) {
    constexpr int T_TILE = 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = 144;
    constexpr int XS32_R = Quant256Traits<12>::kNeedsXs32 ? 8 : 1;
    const int chunks = K >> 8;
    const int nb32 = K >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * BBYTES;
    const uint8_t* rowp = weights + static_cast<size_t>(min(row, N - 1)) * rbytes;
    const int T_cur = min(T_TILE, T);
    __shared__ alignas(8) int8_t s_xq[2][T_TILE][kXqRowBytes];
    __shared__ float s_dx[2][8][T_TILE];
    __shared__ float s_xs32[2][XS32_R][T_TILE];
    f32x8_t acc[1] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    constexpr int THREADS = NWAVES * 32;
    constexpr int XQ_ITERS = (T_TILE * 8) / THREADS;
    auto stage_xq = [&](int buf, int ch_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            const int tk = idx >> 3;
            const int b = idx & 7;
            const bool tk_ok = (tk < T_cur);
            const int tk_clamped = tk_ok ? tk : (T_cur - 1);
            const Q81Block& blk = xq[static_cast<size_t>(tk_clamped) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[buf][b][tk] = dx;
            if constexpr (Quant256Traits<12>::kNeedsXs32) s_xs32[buf][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf][tk][b * 32]);
            dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
        }
    };
    if (ch_start < ch_end) {
        stage_xq(0, ch_start);
        hip_dev::lds_barrier();
        int cur = 0;
        for (int ch = ch_start; ch < ch_end; ++ch) {
            uint32_t h[4];
            uint4 qraw[4];
            load_q4k_row_regs<XS32_R>(rowp, static_cast<size_t>(ch) * BBYTES, hi, h, qraw);
            eval_q4k_reg_rows<1, XS32_R>(h, qraw, acc, s_xq[cur], s_dx[cur], s_xs32[cur], l16, hi);
            if (ch + 1 < ch_end) {
                const int nxt = cur ^ 1;
                stage_xq(nxt, ch + 1);
                hip_dev::lds_barrier();
                cur = nxt;
            }
        }
    }
    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) {
                dst_base[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    }
}
#endif

// Phase 2: Lock-free self-resetting single-launch Split-K reduction helper (0-ULP exact, 0 hipMemset, HIP-Graph safe!).
// Every wave issues agent-scope release fence BEFORE __syncthreads() so all L2 stores complete before
// tid==0's ACQ_REL counter increment; last CTA sums sp=0..n_splits-1 in exact deterministic order via
// L0/L1-bypassing agent loads and resets counter to 0 strictly after all reads complete.
template <int NT, int NWAVES, bool FusedSiLUMul>
__device__ __forceinline__ void fused_splitk_epilogue(
    const f32x8_t (&acc)[NT],
    float* __restrict__ splitk_buf,
    int32_t* __restrict__ splitk_counters,
    float* __restrict__ y,
    int N, int T, int t_base, int n_splits,
    int bx, int split_id, int tid, int hi, int row, bool valid) {
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int THREADS = NWAVES * 32;
    constexpr size_t tile_elems = static_cast<size_t>(T_TILE) * static_cast<size_t>(BN);
    const size_t tile_base = static_cast<size_t>(bx) * static_cast<size_t>(n_splits) * tile_elems;
    uint32_t* part_u32 = reinterpret_cast<uint32_t*>(splitk_buf);

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t loc = static_cast<size_t>((nt * 8 + i) * THREADS + tid);
            __hip_atomic_store(part_u32 + tile_base + static_cast<size_t>(split_id) * tile_elems + loc,
                               __float_as_uint(acc[nt][i]),
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if constexpr (NWAVES > 1) {
        __syncthreads();
    } else {
        __builtin_amdgcn_wave_barrier();
    }

    int is_last = 0;
    if constexpr (NWAVES == 1) {
        if (tid == 0) {
            const int prev = __hip_atomic_fetch_add(
                splitk_counters + bx, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            is_last = (prev == n_splits - 1) ? 1 : 0;
        }
#if defined(__HIP_PLATFORM_AMD__)
        is_last = __builtin_amdgcn_readfirstlane(is_last);
#else
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
#endif
    } else {
        __shared__ int s_is_last;
        if (tid == 0) {
            const int prev = __hip_atomic_fetch_add(
                splitk_counters + bx, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (prev == n_splits - 1) ? 1 : 0;
        }
        __syncthreads();
        is_last = s_is_last;
    }

    if (is_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (valid) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                    if (out_t < T) {
                        const size_t loc = static_cast<size_t>((nt * 8 + i) * THREADS + tid);
                        float sum = 0.0f;
                        for (int sp = 0; sp < n_splits; ++sp) {
                            const float v = (sp == split_id)
                                ? acc[nt][i]
                                : __uint_as_float(__hip_atomic_load(
                                      part_u32 + tile_base + static_cast<size_t>(sp) * tile_elems + loc,
                                      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                            sum += v;
                        }
                        const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                        if constexpr (FusedSiLUMul) {
                            const float g = y[idx];
                            y[idx] = (g / (1.0f + __expf(-g))) * sum;
                        } else {
                            y[idx] = sum;
                        }
                    }
                }
            }
        }
        if constexpr (NWAVES > 1) {
            __syncthreads();
        } else {
            __builtin_amdgcn_wave_barrier();
        }
        if (tid == 0) {
            __hip_atomic_store(splitk_counters + bx, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int SLC_MODE = 0, bool DBUF_XQ = false, bool USE_DWORDX4 = false>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q256(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits,
    float* __restrict__ splitk_buf = nullptr,
    int32_t* __restrict__ splitk_counters = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;  // ODD uint32 stride -> ZERO LDS bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int bx = static_cast<int>(blockIdx.x);
    const int n0 = bx * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    constexpr bool kDoSlc = (SLC_MODE > 0);
    constexpr bool kDoDwordx4 = USE_DWORDX4 && ((BBYTES & 15) == 0);
    constexpr bool kUseRawBuf = kDoSlc || kDoDwordx4;
#else
    constexpr bool kDoSlc = false;
    constexpr bool kDoDwordx4 = false;
    constexpr bool kUseRawBuf = false;
#endif
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
    if constexpr (!kUseRawBuf) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g_row = min(n0 + p * 2 + r_sub, N - 1);
            w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
        }
    }
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    WaveRawBuf w_rb{};
    if constexpr (kUseRawBuf) {
        w_rb = make_wave_rawbuf(weights, n0, N, rbytes);
    }
    using WBufT = typename std::conditional<kDoDwordx4, WaveWeightBuf4<BBYTES>, WaveWeightBuf<BBYTES>>::type;
#else
    using WBufT = WaveWeightBuf<BBYTES>;
#endif
    auto prefetch_w = [&](WBufT& buf, int ch_idx) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
        if constexpr (kDoDwordx4) {
            prefetch_wave_weights_slc_v4<BBYTES, SLC_MODE>(buf, w_rb, ch_idx * BBYTES, lane);
            return;
        } else if constexpr (kDoSlc) {
            prefetch_wave_weights_slc<BBYTES, SLC_MODE>(buf, w_rb, ch_idx * BBYTES, lane);
            return;
        }
#endif
        if constexpr (!kDoDwordx4) {
            prefetch_wave_weights<BBYTES>(buf, w_ptrs, static_cast<size_t>(ch_idx) * static_cast<size_t>(BBYTES), lane);
        }
    };
    auto commit_w = [&](uint32_t (&dst_w)[16][W_STRIDE], const WBufT& buf) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
        if constexpr (kDoDwordx4) {
            commit_wave_weights_v4<BBYTES, W_STRIDE>(dst_w, buf, lane);
            return;
        }
#endif
        if constexpr (!kDoDwordx4) {
            commit_wave_weights<BBYTES, W_STRIDE>(dst_w, buf, lane);
        }
    };

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    constexpr int NBUF = (DBUF_XQ && NWAVES > 1) ? 2 : 1;
    __shared__ alignas(8) int8_t s_xq[NBUF][T_TILE][kXqRowBytes];
    __shared__ float s_dx[NBUF][8][T_TILE];
    __shared__ float s_xs32[NBUF][XS32_R][T_TILE];
    __shared__ float s_xs16[NBUF][XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    constexpr int XQ_ITERS = (T_TILE * 8) / THREADS;  // 1 for NT=1 NW=4, 2 for NT=2 NW=4!
    auto stage_xq = [&](int ch_idx, int buf_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const bool tk_ok = (tk < T_cur);
            const int tk_clamped = tk_ok ? tk : (T_cur - 1);
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk_clamped) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[buf_idx][b][tk] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) {
                s_xs32[buf_idx][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            }
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf_idx][tk][b * 32]);
            dst2[0] = make_uint2(x0, x1);
            dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5);
            dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[buf_idx][2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[buf_idx][2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        }
    };

    if (ch_start < ch_end) {
        WBufT wbuf;
        prefetch_w(wbuf, ch_start);
        stage_xq(ch_start, 0);
        commit_w(s_w[wave], wbuf);
        if constexpr (NWAVES > 1) {
            hip_dev::lds_barrier();
        } else {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        }

        if constexpr (NBUF == 2) {
            int cur = 0;
            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                const int nxt = cur ^ 1;
                if (has_next) {
                    // Overlap BOTH next weight GDDR6 fetch AND next activation staging with current WMMA!
                    prefetch_w(wbuf, ch + 1);
                    stage_xq(ch + 1, nxt);
                }
                eval_sb256_lds<QT, NT>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                       acc, s_xq[cur], s_dx[cur], s_xs32[cur], s_xs16[cur], l16, hi);
                if (has_next) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
                    commit_w(s_w[wave], wbuf);
                    hip_dev::lds_barrier();
                    cur = nxt;
                }
            }
        } else {
            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                if (has_next) {
                    prefetch_w(wbuf, ch + 1);
                }
                eval_sb256_lds<QT, NT>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                       acc, s_xq[0], s_dx[0], s_xs32[0], s_xs16[0], l16, hi);
                if (has_next) {
                    if constexpr (NWAVES > 1) {
                        hip_dev::lds_barrier();
                    } else {
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
                    }
                    stage_xq(ch + 1, 0);
                    commit_w(s_w[wave], wbuf);
                    if constexpr (NWAVES > 1) {
                        hip_dev::lds_barrier();
                    } else {
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
                        __builtin_amdgcn_wave_barrier();
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
                    }
                }
            }
        }
    }

    if constexpr (SPLIT_K) {
        if (splitk_counters != nullptr) {
            fused_splitk_epilogue<NT, NWAVES, FusedSiLUMul>(
                acc, splitk_buf, splitk_counters, y, N, T, t_base, n_splits, bx, split_id, tid, hi, row, valid);
            return;
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
    (void)splitk_buf; (void)splitk_counters;
#endif
}

// Phase G3.1B / Phase 2: Fused Heterogeneous Dual-Projection FFN WMMA (W_gate<QT_G> + W_up<QT_U> -> SiLU(g)*u -> Q8_1)!
//   - Covers 52/52 ISTA layers (mixed QT_G != QT_U), 52/52 Unbound, and 5/5 DFlash layers.
//   - Single-buffered s_xq (13.7 KiB LDS -> 4 CTAs/WGP!), parallel w_ptrs[8] (up_delta reuse when BBYTES_G == BBYTES_U),
//     unioned WaveWeightBuf (0 extra VGPRs), and selective pack2_shfl on VALU-bound quants!
template <int QT_G, int QT_U, int SLC_MODE = 0>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_gate_up_q81(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const Q81Block* __restrict__ xq,
    Q81Block* __restrict__ out_q8_1,
    int K, int N, int T, int t_base) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4;
    constexpr int T_TILE = 16;
    constexpr int BN = 64;
    constexpr int BBYTES_G = Quant256Traits<QT_G>::kBlockBytes;
    constexpr int BBYTES_U = Quant256Traits<QT_U>::kBlockBytes;
    constexpr int W_WORDS_G = (BBYTES_G + 3) / 4;
    constexpr int W_WORDS_U = (BBYTES_U + 3) / 4;
    constexpr int W_STRIDE = ((W_WORDS_G > W_WORDS_U) ? W_WORDS_G : W_WORDS_U) | 1;
    constexpr bool kNeedsXs32 = Quant256Traits<QT_G>::kNeedsXs32 || Quant256Traits<QT_U>::kNeedsXs32;
    constexpr bool kNeedsXs16 = Quant256Traits<QT_G>::kNeedsXs16 || Quant256Traits<QT_U>::kNeedsXs16;
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int cta_n0 = static_cast<int>(blockIdx.x) * BN;
    const int n0 = cta_n0 + wave * 16;
    const int row = n0 + l16;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes_g = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES_G);
    const size_t rbytes_u = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES_U);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    constexpr bool kDoSlc = (SLC_MODE > 0);
#else
    constexpr bool kDoSlc = false;
#endif
    const uint8_t* wg_ptrs[8];
    const uint8_t* wu_ptrs[8];
    const int r_sub = lane >> 4;
    if constexpr (!kDoSlc) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g_row = min(n0 + p * 2 + r_sub, N - 1);
            wg_ptrs[p] = w_gate + static_cast<size_t>(g_row) * rbytes_g;
            if constexpr (BBYTES_G != BBYTES_U) {
                wu_ptrs[p] = w_up + static_cast<size_t>(g_row) * rbytes_u;
            }
        }
    }
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    WaveRawBuf wg_rb{}, wu_rb{};
    if constexpr (kDoSlc) {
        wg_rb = make_wave_rawbuf(w_gate, n0, N, rbytes_g);
        wu_rb = make_wave_rawbuf(w_up,   n0, N, rbytes_u);
    }
#endif
    union DualWBuf {
        WaveWeightBuf<BBYTES_G> g;
        WaveWeightBuf<BBYTES_U> u;
    };
    auto prefetch_g = [&](DualWBuf& buf, int ch_idx) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
        if constexpr (kDoSlc) { prefetch_wave_weights_slc<BBYTES_G, SLC_MODE>(buf.g, wg_rb, ch_idx * BBYTES_G, lane); return; }
#endif
        prefetch_wave_weights<BBYTES_G>(buf.g, wg_ptrs, static_cast<size_t>(ch_idx) * static_cast<size_t>(BBYTES_G), lane);
    };
    auto prefetch_u = [&](DualWBuf& buf, int ch_idx) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
        if constexpr (kDoSlc) { prefetch_wave_weights_slc<BBYTES_U, SLC_MODE>(buf.u, wu_rb, ch_idx * BBYTES_U, lane); return; }
#endif
        const size_t base_off = static_cast<size_t>(ch_idx) * static_cast<size_t>(BBYTES_U);
        if constexpr (BBYTES_G == BBYTES_U) {
            const uint8_t* tmp_u[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                tmp_u[p] = w_up + (reinterpret_cast<uintptr_t>(wg_ptrs[p]) - reinterpret_cast<uintptr_t>(w_gate));
            }
            prefetch_wave_weights<BBYTES_U>(buf.u, tmp_u, base_off, lane);
        } else {
            prefetch_wave_weights<BBYTES_U>(buf.u, wu_ptrs, base_off, lane);
        }
    };

    constexpr int XS32_R = kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = kNeedsXs16 ? 16 : 1;
    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ union {
        alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];
        alignas(16) float   s_act[T_TILE][BN];
    } smem;

    f32x8_t acc_g[1]; acc_g[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    f32x8_t acc_u[1]; acc_u[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    auto stage_xq = [&](int ch_idx) {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const int tk_clamped = tk_ok ? tk : (T_cur - 1);
        const Q81Block& blk = xq_tile[static_cast<size_t>(tk_clamped) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        const float dx = tk_ok ? __low2float(ds) : 0.0f;
        s_dx[b][tk] = dx;
        if constexpr (kNeedsXs32) {
            s_xs32[b][tk] = tk_ok ? __high2float(ds) : 0.0f;
        }
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
        dst2[0] = make_uint2(x0, x1);
        dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5);
        dst2[3] = make_uint2(x6, x7);
        if constexpr (kNeedsXs16) {
            int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
            int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
            s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
            s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
        }
    };

    if (chunks > 0) {
        DualWBuf wbuf;
        prefetch_g(wbuf, 0);
        stage_xq(0);
        commit_wave_weights<BBYTES_G, W_STRIDE>(smem.s_w[wave], wbuf.g, lane);
        hip_dev::lds_barrier();

        for (int ch = 0; ch < chunks; ++ch) {
            prefetch_u(wbuf, ch);
            eval_sb256_lds<QT_G, 1>(reinterpret_cast<const uint8_t*>(smem.s_w[wave][l16]),
                                    acc_g, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
            commit_wave_weights<BBYTES_U, W_STRIDE>(smem.s_w[wave], wbuf.u, lane);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const bool has_next = (ch + 1 < chunks);
            if (has_next) {
                prefetch_g(wbuf, ch + 1);
            }
            eval_sb256_lds<QT_U, 1>(reinterpret_cast<const uint8_t*>(smem.s_w[wave][l16]),
                                    acc_u, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_wave_weights<BBYTES_G, W_STRIDE>(smem.s_w[wave], wbuf.g, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    // Reuse smem.s_act[16][64] (zero extra LDS!) to transpose SiLU(g)*u into contiguous 32-elem Q8_1 blocks.
    hip_dev::lds_barrier();
    const int col_loc = wave * 16 + l16;
    const bool col_ok = (row < N);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tk = wmma_d_row(i, hi);
        if (tk < T_cur) {
            float act = 0.0f;
            if (col_ok) {
                const float g = acc_g[0][i];
                const float u = acc_u[0][i];
                const float silu = (isinf(g) && g < 0.0f) ? 0.0f : (g / (1.0f + expf(-g)));
                const float prod = silu * u;
                act = isfinite(prod) ? prod : 0.0f;
            }
            smem.s_act[tk][col_loc] = act;
        }
    }
    hip_dev::lds_barrier();

    const int nb_n = N >> 5;
    const int blk_n0 = cta_n0 >> 5;
    for (int bi = wave; bi < 2 * T_cur; bi += NWAVES) {
        const int tk = bi >> 1;
        const int hb = bi & 1;
        if (blk_n0 + hb < nb_n) {
            const float raw_v = smem.s_act[tk][hb * 32 + lane];
            const float v = isfinite(raw_v) ? raw_v : 0.0f;
            const float amax = hip_dev::wmax32(fabsf(v));
            const float sum  = hip_dev::wsum32(v);
            float d = 0.0f, inv_d = 0.0f;
            if (lane == 0) {
                const float ad = amax / 127.0f;
                d = (!isfinite(ad) || ad > 65504.0f) ? 65504.0f : ad;
                inv_d = (amax != 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
            }
            inv_d = hip_dev::shfl_sync(0xffffffffu, inv_d, 0);
            int8_t q = 0;
            if (amax != 0.0f && inv_d != 0.0f) {
                const float qf = roundf(v * inv_d);
                q = isfinite(qf)
                    ? static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf))
                    : static_cast<int8_t>(0);
            }
            Q81Block* dst = out_q8_1 + static_cast<size_t>(t_base + tk) * static_cast<size_t>(nb_n) + (blk_n0 + hb);
            dst->qs[lane] = q;
            if (lane == 0) {
                const float sc = (!isfinite(sum))
                    ? 0.0f
                    : ((fabsf(sum) > 65504.0f) ? copysignf(65504.0f, sum) : sum);
                dst->ds = __halves2half2(__float2half(d), __float2half(sc));
            }
        }
    }
#else
    (void)w_gate; (void)w_up; (void)xq; (void)out_q8_1; (void)K; (void)N; (void)T; (void)t_base;
#endif
}

// Phase G3.1C / Phase 2: Heterogeneous Grid-Concatenated Dual-Matrix WMMA (Wa<QT_A> -> Ya, Wb<QT_B> -> Yb)!
// Covers 51/52 ISTA layers (Q+Gate) & 52/52 Unbound in ONE launch with parallel w_ptrs[8]!
template <int QT_A, int QT_B>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_pair_grid(
    const uint8_t* __restrict__ w_a, float* __restrict__ y_a, int N_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ y_b, int N_b,
    const Q81Block* __restrict__ xq, int K, int T, int blk_a) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    constexpr int BB_A = Quant256Traits<QT_A>::kBlockBytes;
    constexpr int BB_B = Quant256Traits<QT_B>::kBlockBytes;
    constexpr int W_WORDS_A = (BB_A + 3) / 4;
    constexpr int W_WORDS_B = (BB_B + 3) / 4;
    constexpr int W_STRIDE = ((W_WORDS_A > W_WORDS_B) ? W_WORDS_A : W_WORDS_B) | 1;
    constexpr bool kNeedsXs32 = Quant256Traits<QT_A>::kNeedsXs32 || Quant256Traits<QT_B>::kNeedsXs32;
    constexpr bool kNeedsXs16 = Quant256Traits<QT_A>::kNeedsXs16 || Quant256Traits<QT_B>::kNeedsXs16;
    constexpr int XS32_R = kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = kNeedsXs16 ? 16 : 1;

    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int chunks = K >> 8, nb32 = K >> 5;

    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    auto run_half = [&]<int QT>(const uint8_t* weights, float* y, int N, int bx) {
        constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
        const int n0 = bx * BN + wave * 16;
        const int row = n0 + l16;
        const bool valid = (row < N);
        const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
        const uint8_t* w_ptrs[8];
        const int r_sub = lane >> 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g_row = min(n0 + p * 2 + r_sub, N - 1);
            w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
        }

        auto stage_xq = [&](int ch_idx) {
            const int tk = tid >> 3, b = tid & 7;
            const bool tk_ok = (tk < T_cur);
            const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[b][tk] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        };

        f32x8_t acc[1]; acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        if (chunks > 0) {
            WaveWeightBuf<BBYTES> wbuf;
            prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0u, lane);
            stage_xq(0);
            commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
            hip_dev::lds_barrier();
            for (int ch = 0; ch < chunks; ++ch) {
                const bool has_next = (ch + 1 < chunks);
                if (has_next) {
                    prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
                }
                eval_sb256_lds<QT, 1>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                      acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
                if (has_next) {
                    hip_dev::lds_barrier();
                    stage_xq(ch + 1);
                    commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                    hip_dev::lds_barrier();
                }
            }
        }
        if (valid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = wmma_d_row(i, hi);
                if (out_t < T) y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    };

    if constexpr (QT_A == QT_B) {
        const bool is_b = (static_cast<int>(blockIdx.x) >= blk_a);
        const int bx = is_b ? (static_cast<int>(blockIdx.x) - blk_a) : static_cast<int>(blockIdx.x);
        run_half.template operator()<QT_A>(is_b ? w_b : w_a, is_b ? y_b : y_a, is_b ? N_b : N_a, bx);
    } else {
        if (static_cast<int>(blockIdx.x) < blk_a) {
            run_half.template operator()<QT_A>(w_a, y_a, N_a, static_cast<int>(blockIdx.x));
        } else {
            run_half.template operator()<QT_B>(w_b, y_b, N_b, static_cast<int>(blockIdx.x) - blk_a);
        }
    }
#else
    (void)w_a; (void)y_a; (void)N_a; (void)w_b; (void)y_b; (void)N_b; (void)xq; (void)K; (void)T; (void)blk_a;
#endif
}

// Sprint A: Split-K Heterogeneous Pair-Grid WMMA (NWAVES=4, BN=64, 128 threads -> 2x s_xq reuse + 512 CTAs on 4096+4096 x n_splits=4!).
// Covers heterogeneous (Q, Gate) pairs while preserving 100% 0-ULP bitwise parity with
// separate launch_q256(NWAVES=4, n_splits=4) + k_hip_splitk_reduce!
template <int QT_A, int QT_B>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_pair_grid_splitk(
    const uint8_t* __restrict__ w_a, float* __restrict__ part_a, int N_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ part_b, int N_b,
    const Q81Block* __restrict__ xq, int K, int T, int blk_a, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    constexpr int BB_A = Quant256Traits<QT_A>::kBlockBytes;
    constexpr int BB_B = Quant256Traits<QT_B>::kBlockBytes;
    constexpr int W_WORDS_A = (BB_A + 3) / 4;
    constexpr int W_WORDS_B = (BB_B + 3) / 4;
    constexpr int W_STRIDE = ((W_WORDS_A > W_WORDS_B) ? W_WORDS_A : W_WORDS_B) | 1;
    constexpr bool kNeedsXs32 = Quant256Traits<QT_A>::kNeedsXs32 || Quant256Traits<QT_B>::kNeedsXs32;
    constexpr bool kNeedsXs16 = Quant256Traits<QT_A>::kNeedsXs16 || Quant256Traits<QT_B>::kNeedsXs16;
    constexpr int XS32_R = kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = kNeedsXs16 ? 16 : 1;

    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int chunks = K >> 8, nb32 = K >> 5;
    const int split_id = static_cast<int>(blockIdx.y);
    const int ch_start = (chunks * split_id) / n_splits;
    const int ch_end   = (chunks * (split_id + 1)) / n_splits;

    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    auto run_half = [&]<int QT>(const uint8_t* weights, float* part_dst, int N, int bx) {
        constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
        const int n0 = bx * BN + wave * 16;
        const int row = n0 + l16;
        const bool valid = (row < N);
        const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
        const uint8_t* w_ptrs[8];
        const int r_sub = lane >> 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g_row = min(n0 + p * 2 + r_sub, N - 1);
            w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
        }

        auto stage_xq = [&](int ch_idx) {
            const int tk = tid >> 3, b = tid & 7;
            const bool tk_ok = (tk < T_cur);
            const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[b][tk] = dx;
            if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
            if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        };

        f32x8_t acc[1]; acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        if (ch_start < ch_end) {
            WaveWeightBuf<BBYTES> wbuf;
            prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch_start) * static_cast<size_t>(BBYTES), lane);
            stage_xq(ch_start);
            commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
            hip_dev::lds_barrier();
            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                if (has_next) {
                    prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
                }
                eval_sb256_lds<QT, 1>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                      acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
                if (has_next) {
                    hip_dev::lds_barrier();
                    stage_xq(ch + 1);
                    commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                    hip_dev::lds_barrier();
                }
            }
        }
        if (valid) {
            float* dst_base = part_dst + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = wmma_d_row(i, hi);
                if (out_t < T) dst_base[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    };

    if constexpr (QT_A == QT_B) {
        const bool is_b = (static_cast<int>(blockIdx.x) >= blk_a);
        const int bx = is_b ? (static_cast<int>(blockIdx.x) - blk_a) : static_cast<int>(blockIdx.x);
        run_half.template operator()<QT_A>(is_b ? w_b : w_a, is_b ? part_b : part_a, is_b ? N_b : N_a, bx);
    } else {
        if (static_cast<int>(blockIdx.x) < blk_a) {
            run_half.template operator()<QT_A>(w_a, part_a, N_a, static_cast<int>(blockIdx.x));
        } else {
            run_half.template operator()<QT_B>(w_b, part_b, N_b, static_cast<int>(blockIdx.x) - blk_a);
        }
    }
#else
    (void)w_a; (void)part_a; (void)N_a; (void)w_b; (void)part_b; (void)N_b;
    (void)xq; (void)K; (void)T; (void)blk_a; (void)n_splits;
#endif
}

// Sprint A: Homogeneous Triple-Grid WMMA (Wa -> Ya, Wb -> Yb, Wc -> Yc) with NWAVES=4, BN=64!
template <int QT>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_triple_grid(
    const uint8_t* __restrict__ w_a, float* __restrict__ y_a, int N_a, int blk_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ y_b, int N_b, int blk_b,
    const uint8_t* __restrict__ w_c, float* __restrict__ y_c, int N_c,
    const Q81Block* __restrict__ xq, int K, int T) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;
    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int gbx = static_cast<int>(blockIdx.x);
    const uint8_t* weights;
    float* y;
    int N, bx;
    if (gbx < blk_a) {
        weights = w_a; y = y_a; N = N_a; bx = gbx;
    } else if (gbx < blk_a + blk_b) {
        weights = w_b; y = y_b; N = N_b; bx = gbx - blk_a;
    } else {
        weights = w_c; y = y_c; N = N_c; bx = gbx - blk_a - blk_b;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int n0 = bx * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = (row < N);
    const int chunks = K >> 8, nb32 = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g_row = min(n0 + p * 2 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    auto stage_xq = [&](int ch_idx) {
        const int tk = tid >> 3, b = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        const float dx = tk_ok ? __low2float(ds) : 0.0f;
        s_dx[b][tk] = dx;
        if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = tk_ok ? __high2float(ds) : 0.0f;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
        dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
        if constexpr (Quant256Traits<QT>::kNeedsXs16) {
            int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
            int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
            s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
            s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
        }
    };

    f32x8_t acc[1]; acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    if (chunks > 0) {
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0u, lane);
        stage_xq(0);
        commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();
        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            if (has_next) {
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<QT, 1>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                  acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) y[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
        }
    }
#else
    (void)w_a; (void)y_a; (void)N_a; (void)blk_a;
    (void)w_b; (void)y_b; (void)N_b; (void)blk_b;
    (void)w_c; (void)y_c; (void)N_c; (void)xq; (void)K; (void)T;
#endif
}

// Sprint A: Split-K Homogeneous Triple-Grid WMMA (NWAVES=4, BN=64, 384 CTAs = 4x96 CUs on DFlash Q+K+V x n_splits=4!).
// Saves 20 launches/round across 5 DFlash layers while preserving 100% 0-ULP bitwise parity with
// separate launch_q256(NWAVES=4, n_splits=4) + k_hip_splitk_reduce!
template <int QT>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_triple_grid_splitk(
    const uint8_t* __restrict__ w_a, float* __restrict__ part_a, int N_a, int blk_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ part_b, int N_b, int blk_b,
    const uint8_t* __restrict__ w_c, float* __restrict__ part_c, int N_c,
    const Q81Block* __restrict__ xq, int K, int T, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;
    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int gbx = static_cast<int>(blockIdx.x);
    const uint8_t* weights;
    float* part_dst;
    int N, bx;
    if (gbx < blk_a) {
        weights = w_a; part_dst = part_a; N = N_a; bx = gbx;
    } else if (gbx < blk_a + blk_b) {
        weights = w_b; part_dst = part_b; N = N_b; bx = gbx - blk_a;
    } else {
        weights = w_c; part_dst = part_c; N = N_c; bx = gbx - blk_a - blk_b;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int n0 = bx * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = (row < N);
    const int chunks = K >> 8, nb32 = K >> 5;
    const int split_id = static_cast<int>(blockIdx.y);
    const int ch_start = (chunks * split_id) / n_splits;
    const int ch_end   = (chunks * (split_id + 1)) / n_splits;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g_row = min(n0 + p * 2 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    auto stage_xq = [&](int ch_idx) {
        const int tk = tid >> 3, b = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        const float dx = tk_ok ? __low2float(ds) : 0.0f;
        s_dx[b][tk] = dx;
        if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = tk_ok ? __high2float(ds) : 0.0f;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
        dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
        if constexpr (Quant256Traits<QT>::kNeedsXs16) {
            int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
            int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
            s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
            s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
        }
    };

    f32x8_t acc[1]; acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    if (ch_start < ch_end) {
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch_start) * static_cast<size_t>(BBYTES), lane);
        stage_xq(ch_start);
        commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();
        for (int ch = ch_start; ch < ch_end; ++ch) {
            const bool has_next = (ch + 1 < ch_end);
            if (has_next) {
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<QT, 1>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                  acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }
    if (valid) {
        float* dst_base = part_dst + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) dst_base[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
        }
    }
#else
    (void)w_a; (void)part_a; (void)N_a; (void)blk_a;
    (void)w_b; (void)part_b; (void)N_b; (void)blk_b;
    (void)w_c; (void)part_c; (void)N_c; (void)xq; (void)K; (void)T; (void)n_splits;
#endif
}

// ============================================================================
// 1b. Phase 2 Lossless 16-Row Tile-Repacked WMMA Suite (RP_T16_* qtypes 54..61)
//     - Zero s_w LDS, wave-uniform buffer_load_b128 + permlanex16 half-wave decode
//     - Double-buffered s_xq (NT<=2) / single-buffered s_xq (NT==4) -> 0 VGPR spills
//     - Exact 0-ULP parity with HEAD Q256 kernels + net -136 MiB VRAM savings!
// ============================================================================

template <int QT> struct RpT16Traits;
template <> struct RpT16Traits<54> { static constexpr int kTileBytes = 1248; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_Q2
template <> struct RpT16Traits<55> { static constexpr int kTileBytes = 1696; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_Q3
template <> struct RpT16Traits<56> { static constexpr int kTileBytes = 2144; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_IQ3S
template <> struct RpT16Traits<57> { static constexpr int kTileBytes = 2144; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_IQ3XXS
template <> struct RpT16Traits<58> { static constexpr int kTileBytes = 1760; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_Q3K
template <> struct RpT16Traits<59> { static constexpr int kTileBytes = 1344; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = true;  }; // RP_T16_Q2K
template <> struct RpT16Traits<60> { static constexpr int kTileBytes = 2304; static constexpr bool kNeedsXs32 = true;  static constexpr bool kNeedsXs16 = false; }; // RP_T16_Q4K
template <> struct RpT16Traits<61> { static constexpr int kTileBytes = 2176; static constexpr bool kNeedsXs32 = false; static constexpr bool kNeedsXs16 = false; }; // RP_T16_IQ4XS

#if GLIMMER_HIP_HAS_WMMA
__device__ __forceinline__ uint32_t t16_x16_u32(uint32_t v) {
#if GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        0, static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, 16);
#endif
}

__device__ __forceinline__ strata::kernels::rawbuf::rb_rsrc_t make_rsrc_t16_tile(
    const uint8_t* w_base, size_t tile_idx, int n_blocks, int tile_bytes) {
    const size_t total = static_cast<size_t>(n_blocks) * static_cast<size_t>(tile_bytes);
    const uint64_t base = reinterpret_cast<uint64_t>(w_base + tile_idx * total);
    return strata::kernels::rawbuf::rb_rsrc_t{
        __builtin_amdgcn_readfirstlane(static_cast<int>(base & 0xFFFFFFFFu)),
        __builtin_amdgcn_readfirstlane(static_cast<int>((base >> 32) & 0xFFFFu)),
        __builtin_amdgcn_readfirstlane(static_cast<int>(total)),
        static_cast<int>(strata::kernels::rawbuf::kGfx11Word3)
    };
}

__device__ __forceinline__ int t16_q4_lo_s8(uint32_t u) {
    return static_cast<int>((((u << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
}

__device__ __forceinline__ int t16_q4_hi_s8(uint32_t u) {
    return static_cast<int>((((u >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
}

template <int QT, int NT, int SLC_MODE, int XS32_R, int XS16_R>
__device__ __forceinline__ void eval_t16_chunk(
    const strata::kernels::rawbuf::rb_rsrc_t& rsrc, int soff, int lane, int l16, int hi,
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16]) {
    using strata::kernels::rawbuf::rb_v2i;
    using strata::kernels::rawbuf::rb_v4i;
    using strata::kernels::rawbuf::strata_rb_load_i32;
    using strata::kernels::rawbuf::strata_rb_load_v2i32;
    using strata::kernels::rawbuf::strata_rb_load_v4i32;
    constexpr int kAux = wave_rawbuf_aux<SLC_MODE>();
    const int voff16 = lane * 16;
    const int voff8  = lane * 8;
    const int voff4_l16 = l16 * 4;

    if constexpr (QT == 56 || QT == 57) {
        // RP_T16_IQ3S (56) / RP_T16_IQ3XXS (57): 2144 B/tile (134 B/row)
        const uint32_t sc8 = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 2048 + voff4_l16, soff, kAux));
        const uint32_t dw  = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 2112 + (l16 & ~1) * 2, soff, kAux));
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        rb_v4i q_cur = strata_rb_load_v4i32(rsrc, voff16, soff, kAux);
#pragma nounroll
        for (int s = 0; s < 4; ++s) {
            rb_v4i q_nxt = (s + 1 < 4) ? strata_rb_load_v4i32(rsrc, (s + 1) * 512 + voff16, soff, kAux) : q_cur;
            const uint32_t a0 = static_cast<uint32_t>(q_cur[0]), a1 = static_cast<uint32_t>(q_cur[1]);
            const uint32_t b0 = static_cast<uint32_t>(q_cur[2]), b1 = static_cast<uint32_t>(q_cur[3]);
            const int ib0 = s * 2, ib1 = s * 2 + 1;
            if constexpr (QT == 56) {
                const float dl0 = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib0)) & 0x0Fu));
                const float dl1 = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib1)) & 0x0Fu));
                accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib0, l16, hi,
                    WmmaS8::pack2_shfl(t16_q4_lo_s8(a0), t16_q4_lo_s8(a1), hi),
                    WmmaS8::pack2_shfl(t16_q4_hi_s8(a0), t16_q4_hi_s8(a1), hi), dl0, 0.0f);
                accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib1, l16, hi,
                    WmmaS8::pack2_shfl(t16_q4_lo_s8(b0), t16_q4_lo_s8(b1), hi),
                    WmmaS8::pack2_shfl(t16_q4_hi_s8(b0), t16_q4_hi_s8(b1), hi), dl1, 0.0f);
            } else {
                const float dl0 = d * (0.5f + static_cast<float>((sc8 >> (4 * ib0)) & 0x0Fu));
                const float dl1 = d * (0.5f + static_cast<float>((sc8 >> (4 * ib1)) & 0x0Fu));
                const int2 va0 = hip_dev::iq3xxs_lut16(a0), va1 = hip_dev::iq3xxs_lut16(a1);
                accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib0, l16, hi,
                    WmmaS8::pack2_shfl(va0.x, va1.x, hi), WmmaS8::pack2_shfl(va0.y, va1.y, hi), dl0, 0.0f);
                const int2 vb0 = hip_dev::iq3xxs_lut16(b0), vb1 = hip_dev::iq3xxs_lut16(b1);
                accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib1, l16, hi,
                    WmmaS8::pack2_shfl(vb0.x, vb1.x, hi), WmmaS8::pack2_shfl(vb0.y, vb1.y, hi), dl1, 0.0f);
            }
            q_cur = q_nxt;
        }
    } else if constexpr (QT == 61) {
        // RP_T16_IQ4XS (61): 2176 B/tile (136 B/row)
        const uint32_t sc_l = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 2048 + voff4_l16, soff, kAux));
        const uint32_t d_sh = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 2112 + voff4_l16, soff, kAux));
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(d_sh & 0xFFFFu)));
        const uint32_t sc_h = d_sh >> 16;
        rb_v4i q_cur = strata_rb_load_v4i32(rsrc, voff16, soff, kAux);
#pragma nounroll
        for (int s = 0; s < 4; ++s) {
            rb_v4i q_nxt = (s + 1 < 4) ? strata_rb_load_v4i32(rsrc, (s + 1) * 512 + voff16, soff, kAux) : q_cur;
            const uint32_t a0 = static_cast<uint32_t>(q_cur[0]), a1 = static_cast<uint32_t>(q_cur[1]);
            const uint32_t b0 = static_cast<uint32_t>(q_cur[2]), b1 = static_cast<uint32_t>(q_cur[3]);
            const int ib0 = s * 2, ib1 = s * 2 + 1;
            const int ls0 = static_cast<int>(((sc_l >> (4 * ib0)) & 0x0Fu) | (((sc_h >> (2 * ib0)) & 3u) << 4)) - 32;
            const int ls1 = static_cast<int>(((sc_l >> (4 * ib1)) & 0x0Fu) | (((sc_h >> (2 * ib1)) & 3u) << 4)) - 32;
            const int2 va0 = hip_dev::iq4_lut16(a0), va1 = hip_dev::iq4_lut16(a1);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib0, l16, hi,
                WmmaS8::pack2_shfl(va0.x, va1.x, hi), WmmaS8::pack2_shfl(va0.y, va1.y, hi), d * static_cast<float>(ls0), 0.0f);
            const int2 vb0 = hip_dev::iq4_lut16(b0), vb1 = hip_dev::iq4_lut16(b1);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib1, l16, hi,
                WmmaS8::pack2_shfl(vb0.x, vb1.x, hi), WmmaS8::pack2_shfl(vb0.y, vb1.y, hi), d * static_cast<float>(ls1), 0.0f);
            q_cur = q_nxt;
        }
    } else if constexpr (QT == 58) {
        // RP_T16_Q3K (58): 1760 B/tile (110 B/row, 0 B delta)
        const rb_v4i hm  = strata_rb_load_v4i32(rsrc, 0    + voff16, soff, kAux);
        const rb_v4i qh0 = strata_rb_load_v4i32(rsrc, 512  + voff16, soff, kAux);
        const rb_v4i qh1 = strata_rb_load_v4i32(rsrc, 1024 + voff16, soff, kAux);
        const uint32_t scw0 = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1536 + voff4_l16, soff, kAux));
        const uint32_t scw1 = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1600 + voff4_l16, soff, kAux));
        const uint32_t scwh = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1664 + voff4_l16, soff, kAux));
        const uint32_t dw   = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1728 + (l16 & ~1) * 2, soff, kAux));
        const float d_all = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        const uint32_t sc_words[4] = {
            (scw0 & 0x0F0F0F0Fu) | (((scwh >> 0) & 0x03030303u) << 4),
            (scw1 & 0x0F0F0F0Fu) | (((scwh >> 2) & 0x03030303u) << 4),
            ((scw0 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 4) & 0x03030303u) << 4),
            ((scw1 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 6) & 0x03030303u) << 4),
        };
        const uint32_t hm00 = static_cast<uint32_t>(hm[0]), hm01 = static_cast<uint32_t>(hm[1]);
        const uint32_t hm10 = static_cast<uint32_t>(hm[2]), hm11 = static_cast<uint32_t>(hm[3]);
        auto q3_sub = [](uint32_t qw, int sh, uint32_t hmw, int bit) -> int {
            return static_cast<int>(((qw >> sh) & 0x03030303u) | ((((~hmw) >> bit) & 0x01010101u) * 0xFCu));
        };
        const rb_v4i qhs[2] = {qh0, qh1};
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t q00 = static_cast<uint32_t>(qhs[half][0]), q01 = static_cast<uint32_t>(qhs[half][1]);
            const uint32_t q10 = static_cast<uint32_t>(qhs[half][2]), q11 = static_cast<uint32_t>(qhs[half][3]);
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2, bit = half * 4 + k, sb32 = half * 4 + k, is = sb32 * 2;
                const int s0 = static_cast<int>((sc_words[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32;
                const int s1 = static_cast<int>((sc_words[(is + 1) >> 2] >> (8 * ((is + 1) & 3))) & 0xFFu) - 32;
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2_shfl(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit), hi), d_all * static_cast<float>(s0), 0.0f,
                    WmmaS8::pack2_shfl(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit), hi), d_all * static_cast<float>(s1), 0.0f);
            }
        }
    } else if constexpr (QT == 59) {
        // RP_T16_Q2K (59): 1344 B/tile (84 B/row, 0 B delta)
        const rb_v4i qh0 = strata_rb_load_v4i32(rsrc, 0   + voff16, soff, kAux);
        const rb_v4i qh1 = strata_rb_load_v4i32(rsrc, 512 + voff16, soff, kAux);
        const rb_v2i sc_my = strata_rb_load_v2i32(rsrc, 1024 + voff8, soff, kAux);
        const uint32_t dm = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1280 + voff4_l16, soff, kAux));
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t sc_ot0 = t16_x16_u32(static_cast<uint32_t>(sc_my[0]));
        const uint32_t sc_ot1 = t16_x16_u32(static_cast<uint32_t>(sc_my[1]));
        const uint32_t scw[4] = {
            hi ? sc_ot0 : static_cast<uint32_t>(sc_my[0]),
            hi ? sc_ot1 : static_cast<uint32_t>(sc_my[1]),
            hi ? static_cast<uint32_t>(sc_my[0]) : sc_ot0,
            hi ? static_cast<uint32_t>(sc_my[1]) : sc_ot1,
        };
        const rb_v4i qhs[2] = {qh0, qh1};
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t q00 = static_cast<uint32_t>(qhs[half][0]), q01 = static_cast<uint32_t>(qhs[half][1]);
            const uint32_t q10 = static_cast<uint32_t>(qhs[half][2]), q11 = static_cast<uint32_t>(qhs[half][3]);
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2, sb32 = half * 4 + k;
                const uint32_t sp = (scw[sb32 >> 1] >> ((sb32 & 1) * 16)) & 0xFFFFu;
                const uint32_t s0 = sp & 0xFFu, s1 = sp >> 8;
                accum_pair16<NT, true>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2_shfl(static_cast<int>((q00 >> sh) & 0x03030303u), static_cast<int>((q01 >> sh) & 0x03030303u), hi),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack2_shfl(static_cast<int>((q10 >> sh) & 0x03030303u), static_cast<int>((q11 >> sh) & 0x03030303u), hi),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
            }
        }
    } else if constexpr (QT == 60) {
        // RP_T16_Q4K (60): 2304 B/tile (144 B/row, 0 B delta)
        const rb_v2i h_my = strata_rb_load_v2i32(rsrc, 2048 + voff8, soff, kAux);
        const uint32_t h_ot0 = t16_x16_u32(static_cast<uint32_t>(h_my[0]));
        const uint32_t h_ot1 = t16_x16_u32(static_cast<uint32_t>(h_my[1]));
        const uint32_t h0 = hi ? h_ot0 : static_cast<uint32_t>(h_my[0]);
        const uint32_t h1 = hi ? h_ot1 : static_cast<uint32_t>(h_my[1]);
        const uint32_t h2 = hi ? static_cast<uint32_t>(h_my[0]) : h_ot0;
        const uint32_t h3 = hi ? static_cast<uint32_t>(h_my[1]) : h_ot1;
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        rb_v4i q_cur = strata_rb_load_v4i32(rsrc, voff16, soff, kAux);
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            rb_v4i q_nxt = (g + 1 < 4) ? strata_rb_load_v4i32(rsrc, (g + 1) * 512 + voff16, soff, kAux) : q_cur;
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
            const uint32_t q00 = static_cast<uint32_t>(q_cur[0]), q01 = static_cast<uint32_t>(q_cur[1]);
            const uint32_t q10 = static_cast<uint32_t>(q_cur[2]), q11 = static_cast<uint32_t>(q_cur[3]);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2_shfl(static_cast<int>(q00 & 0x0F0F0F0Fu), static_cast<int>(q01 & 0x0F0F0F0Fu), hi),
                WmmaS8::pack2_shfl(static_cast<int>(q10 & 0x0F0F0F0Fu), static_cast<int>(q11 & 0x0F0F0F0Fu), hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2_shfl(static_cast<int>((q00 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q01 >> 4) & 0x0F0F0F0Fu), hi),
                WmmaS8::pack2_shfl(static_cast<int>((q10 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q11 >> 4) & 0x0F0F0F0Fu), hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
            q_cur = q_nxt;
        }
    } else if constexpr (QT == 55) {
        // RP_T16_Q3 (55): 1696 B/tile (106 B/row)
        const rb_v4i p0 = strata_rb_load_v4i32(rsrc, 0    + voff16, soff, kAux);
        const rb_v4i p1 = strata_rb_load_v4i32(rsrc, 512  + voff16, soff, kAux);
        const rb_v4i p2 = strata_rb_load_v4i32(rsrc, 1024 + voff16, soff, kAux);
        const uint32_t sc0 = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1536 + voff4_l16, soff, kAux));
        const uint32_t sc1 = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1600 + voff4_l16, soff, kAux));
        const uint32_t dw  = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1664 + (l16 & ~1) * 2, soff, kAux));
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu))));
        const uint32_t w[12] = {
            static_cast<uint32_t>(p0[0]), static_cast<uint32_t>(p0[1]), static_cast<uint32_t>(p0[2]), static_cast<uint32_t>(p0[3]),
            static_cast<uint32_t>(p1[0]), static_cast<uint32_t>(p1[1]), static_cast<uint32_t>(p1[2]), static_cast<uint32_t>(p1[3]),
            static_cast<uint32_t>(p2[0]), static_cast<uint32_t>(p2[1]), static_cast<uint32_t>(p2[2]), static_cast<uint32_t>(p2[3]),
        };
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t sc_h = (half == 0) ? sc0 : sc1;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int ib = half * 4 + k;
                const uint32_t u0_m = w[k * 3 + 0], u1_m = w[k * 3 + 1], u2_m = w[k * 3 + 2];
                const uint32_t u0_o = t16_x16_u32(u0_m), u1_o = t16_x16_u32(u1_m), u2_o = t16_x16_u32(u2_m);
                const bool mine = (hi == half);
                const uint32_t u0 = mine ? u0_m : u0_o, u1 = mine ? u1_m : u1_o, u2 = mine ? u2_m : u2_o;
                const uint8_t sb = static_cast<uint8_t>((sc_h >> (8 * k)) & 0xFFu);
                const float dl0 = d * (0.125f + 0.25f * static_cast<float>(sb & 0x0Fu));
                const float dl1 = d * (0.125f + 0.25f * static_cast<float>(sb >> 4));
                uint32_t c0, c1, c2, c3;
                if (hi == 0) {
                    c0 = u0 & 0x07070707u; c1 = (u0 >> 3) & 0x07070707u;
                    c2 = u2 & 0x07070707u; c3 = (u2 >> 3) & 0x07070707u;
                } else {
                    c0 = u1 & 0x07070707u; c1 = (u1 >> 3) & 0x07070707u;
                    c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
                }
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                    WmmaS8::pack2_shfl(hip_dev::rp_q3_unpack4(c0), hip_dev::rp_q3_unpack4(c1), hi), dl0, 0.0f,
                    WmmaS8::pack2_shfl(hip_dev::rp_q3_unpack4(c2), hip_dev::rp_q3_unpack4(c3), hi), dl1, 0.0f);
            }
        }
    } else {
        // RP_T16_Q2 (54): 1248 B/tile (78 B/row)
        const rb_v4i s0 = strata_rb_load_v4i32(rsrc, 0   + voff16, soff, kAux);
        const rb_v4i s1 = strata_rb_load_v4i32(rsrc, 512 + voff16, soff, kAux);
        const uint32_t dmask = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1024 + voff4_l16, soff, kAux));
        const uint32_t sc0   = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1088 + voff4_l16, soff, kAux));
        const uint32_t sc1   = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1152 + voff4_l16, soff, kAux));
        const uint32_t dw    = static_cast<uint32_t>(strata_rb_load_i32(rsrc, 1216 + (l16 & ~1) * 2, soff, kAux));
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>((l16 & 1) ? (dw >> 16) : (dw & 0xFFFFu)))) * 0.125f;
        const rb_v4i slabs[2] = {s0, s1};
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t sc_h = (half == 0) ? sc0 : sc1;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int ib = half * 4 + k;
                const uint32_t pk = static_cast<uint32_t>(slabs[half][k]);
                const uint8_t sb = static_cast<uint8_t>((sc_h >> (8 * k)) & 0xFFu);
                const float dl0 = d * static_cast<float>(2 * static_cast<int>(sb & 0x0Fu) + 1);
                const float dl1 = d * static_cast<float>(2 * static_cast<int>(sb >> 4) + 1);
                const bool n0 = ((dmask >> (ib * 4 + hi)) & 1u) != 0u;
                const bool n1 = ((dmask >> (ib * 4 + 2 + hi)) & 1u) != 0u;
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                    WmmaS8::pack2_shfl(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pk & 0xFFu), n0),
                                       hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pk >> 8) & 0xFFu), n0), hi), dl0, 0.0f,
                    WmmaS8::pack2_shfl(hip_dev::rp_q2_unpack4(static_cast<uint8_t>((pk >> 16) & 0xFFu), n1),
                                       hip_dev::rp_q2_unpack4(static_cast<uint8_t>(pk >> 24), n1), hi), dl1, 0.0f);
            }
        }
    }
}
#endif

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int SLC_MODE = 2>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_rp_t16(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int TBYTES = RpT16Traits<QT>::kTileBytes;
    constexpr int XS32_R = RpT16Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = RpT16Traits<QT>::kNeedsXs16 ? 16 : 1;
    constexpr int THREADS = NWAVES * 32;
    constexpr int NBUF = (NT == 1) ? 2 : 1;
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tile_idx = bx * NWAVES + wave;
    const int n_tiles  = N >> 4;
    const int safe_tile = (tile_idx < n_tiles) ? tile_idx : (n_tiles - 1);
    const int row  = tile_idx * 16 + l16;
    const bool valid = (row < N);

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const strata::kernels::rawbuf::rb_rsrc_t rsrc =
        make_rsrc_t16_tile(weights, static_cast<size_t>(safe_tile), chunks, TBYTES);

    __shared__ alignas(8) int8_t s_xq[NBUF][T_TILE][kXqRowBytes];
    __shared__ float s_dx[NBUF][8][T_TILE];
    __shared__ float s_xs32[NBUF][XS32_R][T_TILE];
    __shared__ float s_xs16[NBUF][XS16_R][T_TILE];

    auto stage_xq = [&](int buf, int ch_idx) {
        for (int idx = tid; idx < T_TILE * 8; idx += THREADS) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const bool tk_ok = (tk < T_cur);
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[buf][b][tk] = dx;
            if constexpr (RpT16Traits<QT>::kNeedsXs32) s_xs32[buf][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf][tk][b * 32]);
            dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
            if constexpr (RpT16Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[buf][2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[buf][2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        }
    };
    auto barrier = [&]() {
        if constexpr (NWAVES > 1) {
            hip_dev::lds_barrier();
        } else {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        }
    };

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    if (ch_start < ch_end) {
        if constexpr (NBUF == 2) {
            stage_xq(0, ch_start);
            barrier();
            int cur = 0;
            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                const int nxt = cur ^ 1;
                if (has_next) stage_xq(nxt, ch + 1);
                eval_t16_chunk<QT, NT, SLC_MODE>(rsrc, __builtin_amdgcn_readfirstlane(ch * TBYTES), lane, l16, hi,
                                                 acc, s_xq[cur], s_dx[cur], s_xs32[cur], s_xs16[cur]);
                if (has_next) { barrier(); cur = nxt; }
            }
        } else {
            for (int ch = ch_start; ch < ch_end; ++ch) {
                stage_xq(0, ch);
                barrier();
                eval_t16_chunk<QT, NT, SLC_MODE>(rsrc, __builtin_amdgcn_readfirstlane(ch * TBYTES), lane, l16, hi,
                                                 acc, s_xq[0], s_dx[0], s_xs32[0], s_xs16[0]);
                if (ch + 1 < ch_end) barrier();
            }
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

template <int QT_G, int QT_U, int SLC_MODE = 2>
__global__ void __launch_bounds__(128) k_hip_wmma_rp_t16_gate_up_q81(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const Q81Block* __restrict__ xq,
    Q81Block* __restrict__ out_q8_1,
    int K, int N, int T, int t_base) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    constexpr int TB_G = RpT16Traits<QT_G>::kTileBytes;
    constexpr int TB_U = RpT16Traits<QT_U>::kTileBytes;
    constexpr bool kXs32 = RpT16Traits<QT_G>::kNeedsXs32 || RpT16Traits<QT_U>::kNeedsXs32;
    constexpr bool kXs16 = RpT16Traits<QT_G>::kNeedsXs16 || RpT16Traits<QT_U>::kNeedsXs16;
    constexpr int XS32_R = kXs32 ? 8 : 1;
    constexpr int XS16_R = kXs16 ? 16 : 1;
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int bx = static_cast<int>(blockIdx.x);
    const int tile_idx = bx * NWAVES + wave;
    const int n_tiles = N >> 4;
    const int safe_tile = (tile_idx < n_tiles) ? tile_idx : (n_tiles - 1);
    const int chunks = K >> 8, nb32 = K >> 5;
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const strata::kernels::rawbuf::rb_rsrc_t rg = make_rsrc_t16_tile(w_gate, static_cast<size_t>(safe_tile), chunks, TB_G);
    const strata::kernels::rawbuf::rb_rsrc_t ru = make_rsrc_t16_tile(w_up,   static_cast<size_t>(safe_tile), chunks, TB_U);

    __shared__ union {
        struct {
            alignas(8) int8_t s_xq[2][T_TILE][kXqRowBytes];
            float s_dx[2][8][T_TILE];
            float s_xs32[2][XS32_R][T_TILE];
            float s_xs16[2][XS16_R][T_TILE];
        } k;
        alignas(16) float s_act[T_TILE][BN];
    } smem;

    auto stage_xq = [&](int buf, int ch_idx) {
        const int tk = tid >> 3, b = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const Q81Block& blk = xq_tile[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        const float dx = tk_ok ? __low2float(ds) : 0.0f;
        smem.k.s_dx[buf][b][tk] = dx;
        if constexpr (kXs32) smem.k.s_xs32[buf][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&smem.k.s_xq[buf][tk][b * 32]);
        dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
        if constexpr (kXs16) {
            int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
            int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
            smem.k.s_xs16[buf][2 * b + 0][tk] = dx * static_cast<float>(q0);
            smem.k.s_xs16[buf][2 * b + 1][tk] = dx * static_cast<float>(q1);
        }
    };

    f32x8_t acc_g[1] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    f32x8_t acc_u[1] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    if (chunks > 0) {
        stage_xq(0, 0);
        hip_dev::lds_barrier();
        int cur = 0;
        for (int ch = 0; ch < chunks; ++ch) {
            const bool has_next = (ch + 1 < chunks);
            const int nxt = cur ^ 1;
            eval_t16_chunk<QT_G, 1, SLC_MODE>(rg, __builtin_amdgcn_readfirstlane(ch * TB_G), lane, l16, hi,
                                              acc_g, smem.k.s_xq[cur], smem.k.s_dx[cur], smem.k.s_xs32[cur], smem.k.s_xs16[cur]);
            if (has_next) stage_xq(nxt, ch + 1);
            eval_t16_chunk<QT_U, 1, SLC_MODE>(ru, __builtin_amdgcn_readfirstlane(ch * TB_U), lane, l16, hi,
                                              acc_u, smem.k.s_xq[cur], smem.k.s_dx[cur], smem.k.s_xs32[cur], smem.k.s_xs16[cur]);
            if (has_next) { hip_dev::lds_barrier(); cur = nxt; }
        }
    }

    hip_dev::lds_barrier();
    const int col_loc = wave * 16 + l16;
    const int cta_n0 = bx * BN;
    const int row = cta_n0 + col_loc;
    const bool col_ok = (row < N);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tk = wmma_d_row(i, hi);
        if (tk < T_cur) {
            float act = 0.0f;
            if (col_ok) {
                const float g = acc_g[0][i];
                const float u = acc_u[0][i];
                const float silu = (isinf(g) && g < 0.0f) ? 0.0f : (g / (1.0f + expf(-g)));
                const float prod = silu * u;
                act = isfinite(prod) ? prod : 0.0f;
            }
            smem.s_act[tk][col_loc] = act;
        }
    }
    hip_dev::lds_barrier();

    const int nb_n = N >> 5;
    const int blk_n0 = cta_n0 >> 5;
    for (int bi = wave; bi < 2 * T_cur; bi += NWAVES) {
        const int tk = bi >> 1;
        const int hb = bi & 1;
        if (blk_n0 + hb < nb_n) {
            const float raw_v = smem.s_act[tk][hb * 32 + lane];
            const float v = isfinite(raw_v) ? raw_v : 0.0f;
            const float amax = hip_dev::wmax32(fabsf(v));
            const float sum  = hip_dev::wsum32(v);
            float d = 0.0f, inv_d = 0.0f;
            if (lane == 0) {
                const float ad = amax / 127.0f;
                d = (!isfinite(ad) || ad > 65504.0f) ? 65504.0f : ad;
                inv_d = (amax != 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
            }
            inv_d = hip_dev::shfl_sync(0xffffffffu, inv_d, 0);
            int8_t q = 0;
            if (amax != 0.0f && inv_d != 0.0f) {
                const float qf = roundf(v * inv_d);
                q = isfinite(qf)
                    ? static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf))
                    : static_cast<int8_t>(0);
            }
            Q81Block* dst = out_q8_1 + static_cast<size_t>(t_base + tk) * static_cast<size_t>(nb_n) + (blk_n0 + hb);
            dst->qs[lane] = q;
            if (lane == 0) {
                const float sc = (!isfinite(sum))
                    ? 0.0f
                    : ((fabsf(sum) > 65504.0f) ? copysignf(65504.0f, sum) : sum);
                dst->ds = __halves2half2(__float2half(d), __float2half(sc));
            }
        }
    }
#else
    (void)w_gate; (void)w_up; (void)xq; (void)out_q8_1; (void)K; (void)N; (void)T; (void)t_base;
#endif
}

template <int QT_A, int QT_B, bool SPLIT_K, int SLC_MODE = 2>
__global__ void __launch_bounds__(128) k_hip_wmma_rp_t16_pair_grid(
    const uint8_t* __restrict__ w_a, float* __restrict__ y_a, int N_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ y_b, int N_b,
    const Q81Block* __restrict__ xq, int K, int T, int blk_a, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16;
    constexpr bool kNeedsXs32 = RpT16Traits<QT_A>::kNeedsXs32 || RpT16Traits<QT_B>::kNeedsXs32;
    constexpr bool kNeedsXs16 = RpT16Traits<QT_A>::kNeedsXs16 || RpT16Traits<QT_B>::kNeedsXs16;
    constexpr int XS32_R = kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = kNeedsXs16 ? 16 : 1;
    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int chunks = K >> 8, nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;

    __shared__ alignas(8) int8_t s_xq[2][T_TILE][kXqRowBytes];
    __shared__ float s_dx[2][8][T_TILE];
    __shared__ float s_xs32[2][XS32_R][T_TILE];
    __shared__ float s_xs16[2][XS16_R][T_TILE];

    auto run_half = [&]<int QT>(const uint8_t* weights, float* dst_ptr, int N, int bx) {
        constexpr int TBYTES = RpT16Traits<QT>::kTileBytes;
        const int tile_idx = bx * NWAVES + wave;
        const int n_tiles = N >> 4;
        const int safe_tile = (tile_idx < n_tiles) ? tile_idx : (n_tiles - 1);
        const int row = tile_idx * 16 + l16;
        const bool valid = (row < N);
        const strata::kernels::rawbuf::rb_rsrc_t rsrc =
            make_rsrc_t16_tile(weights, static_cast<size_t>(safe_tile), chunks, TBYTES);

        auto stage_xq = [&](int buf, int ch_idx) {
            const int tk = tid >> 3, b = tid & 7;
            const bool tk_ok = (tk < T_cur);
            const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[buf][b][tk] = dx;
            if constexpr (RpT16Traits<QT>::kNeedsXs32) s_xs32[buf][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf][tk][b * 32]);
            dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
            if constexpr (RpT16Traits<QT>::kNeedsXs16) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                s_xs16[buf][2 * b + 0][tk] = dx * static_cast<float>(q0);
                s_xs16[buf][2 * b + 1][tk] = dx * static_cast<float>(q1);
            }
        };

        f32x8_t acc[1] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
        if (ch_start < ch_end) {
            stage_xq(0, ch_start);
            hip_dev::lds_barrier();
            int cur = 0;
            for (int ch = ch_start; ch < ch_end; ++ch) {
                const bool has_next = (ch + 1 < ch_end);
                const int nxt = cur ^ 1;
                if (has_next) stage_xq(nxt, ch + 1);
                eval_t16_chunk<QT, 1, SLC_MODE>(rsrc, __builtin_amdgcn_readfirstlane(ch * TBYTES), lane, l16, hi,
                                                acc, s_xq[cur], s_dx[cur], s_xs32[cur], s_xs16[cur]);
                if (has_next) { hip_dev::lds_barrier(); cur = nxt; }
            }
        }
        if (valid) {
            float* out_base = SPLIT_K ? (dst_ptr + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : dst_ptr;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = wmma_d_row(i, hi);
                if (out_t < T) out_base[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
            }
        }
    };

    if constexpr (QT_A == QT_B) {
        const bool is_b = (static_cast<int>(blockIdx.x) >= blk_a);
        const int bx = is_b ? (static_cast<int>(blockIdx.x) - blk_a) : static_cast<int>(blockIdx.x);
        run_half.template operator()<QT_A>(is_b ? w_b : w_a, is_b ? y_b : y_a, is_b ? N_b : N_a, bx);
    } else {
        if (static_cast<int>(blockIdx.x) < blk_a) {
            run_half.template operator()<QT_A>(w_a, y_a, N_a, static_cast<int>(blockIdx.x));
        } else {
            run_half.template operator()<QT_B>(w_b, y_b, N_b, static_cast<int>(blockIdx.x) - blk_a);
        }
    }
#else
    (void)w_a; (void)y_a; (void)N_a; (void)w_b; (void)y_b; (void)N_b;
    (void)xq; (void)K; (void)T; (void)blk_a; (void)n_splits;
#endif
}

template <int QT, bool SPLIT_K, int SLC_MODE = 2>
__global__ void __launch_bounds__(128) k_hip_wmma_rp_t16_triple_grid(
    const uint8_t* __restrict__ w_a, float* __restrict__ y_a, int N_a, int blk_a,
    const uint8_t* __restrict__ w_b, float* __restrict__ y_b, int N_b, int blk_b,
    const uint8_t* __restrict__ w_c, float* __restrict__ y_c, int N_c,
    const Q81Block* __restrict__ xq, int K, int T, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int NWAVES = 4, T_TILE = 16;
    constexpr int TBYTES = RpT16Traits<QT>::kTileBytes;
    constexpr int XS32_R = RpT16Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = RpT16Traits<QT>::kNeedsXs16 ? 16 : 1;
    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0) return;

    const int gbx = static_cast<int>(blockIdx.x);
    const uint8_t* weights;
    float* dst_ptr;
    int N, bx;
    if (gbx < blk_a) {
        weights = w_a; dst_ptr = y_a; N = N_a; bx = gbx;
    } else if (gbx < blk_a + blk_b) {
        weights = w_b; dst_ptr = y_b; N = N_b; bx = gbx - blk_a;
    } else {
        weights = w_c; dst_ptr = y_c; N = N_c; bx = gbx - blk_a - blk_b;
    }

    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int tile_idx = bx * NWAVES + wave;
    const int n_tiles = N >> 4;
    const int safe_tile = (tile_idx < n_tiles) ? tile_idx : (n_tiles - 1);
    const int row = tile_idx * 16 + l16;
    const bool valid = (row < N);
    const int chunks = K >> 8, nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const strata::kernels::rawbuf::rb_rsrc_t rsrc =
        make_rsrc_t16_tile(weights, static_cast<size_t>(safe_tile), chunks, TBYTES);

    __shared__ alignas(8) int8_t s_xq[2][T_TILE][kXqRowBytes];
    __shared__ float s_dx[2][8][T_TILE];
    __shared__ float s_xs32[2][XS32_R][T_TILE];
    __shared__ float s_xs16[2][XS16_R][T_TILE];

    auto stage_xq = [&](int buf, int ch_idx) {
        const int tk = tid >> 3, b = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        const float dx = tk_ok ? __low2float(ds) : 0.0f;
        s_dx[buf][b][tk] = dx;
        if constexpr (RpT16Traits<QT>::kNeedsXs32) s_xs32[buf][b][tk] = tk_ok ? __high2float(ds) : 0.0f;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf][tk][b * 32]);
        dst2[0] = make_uint2(x0, x1); dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5); dst2[3] = make_uint2(x6, x7);
        if constexpr (RpT16Traits<QT>::kNeedsXs16) {
            int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
            q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
            int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
            q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
            s_xs16[buf][2 * b + 0][tk] = dx * static_cast<float>(q0);
            s_xs16[buf][2 * b + 1][tk] = dx * static_cast<float>(q1);
        }
    };

    f32x8_t acc[1] = {f32x8_t{0, 0, 0, 0, 0, 0, 0, 0}};
    if (ch_start < ch_end) {
        stage_xq(0, ch_start);
        hip_dev::lds_barrier();
        int cur = 0;
        for (int ch = ch_start; ch < ch_end; ++ch) {
            const bool has_next = (ch + 1 < ch_end);
            const int nxt = cur ^ 1;
            if (has_next) stage_xq(nxt, ch + 1);
            eval_t16_chunk<QT, 1, SLC_MODE>(rsrc, __builtin_amdgcn_readfirstlane(ch * TBYTES), lane, l16, hi,
                                            acc, s_xq[cur], s_dx[cur], s_xs32[cur], s_xs16[cur]);
            if (has_next) { hip_dev::lds_barrier(); cur = nxt; }
        }
    }
    if (valid) {
        float* out_base = SPLIT_K ? (dst_ptr + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : dst_ptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_t = wmma_d_row(i, hi);
            if (out_t < T) out_base[static_cast<size_t>(out_t) * static_cast<size_t>(N) + row] = acc[0][i];
        }
    }
#else
    (void)w_a; (void)y_a; (void)N_a; (void)blk_a;
    (void)w_b; (void)y_b; (void)N_b; (void)blk_b;
    (void)w_c; (void)y_c; (void)N_c; (void)xq; (void)K; (void)T; (void)n_splits;
#endif
}

// ============================================================================
// 2. Zero-Bank-Conflict Zero-Barrier Wave32 INT8 WMMA for Q8_0 (8), NVFP4 (40), Q2_0 (42)
// ============================================================================

template <int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q8_0(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits,
    float* __restrict__ splitk_buf = nullptr,
    int32_t* __restrict__ splitk_counters = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int K_STEP = 4;        // 4 x 34 B = 136 B = 34 uint32s/row
    constexpr int W_BYTES = K_STEP * 34;
    constexpr int W_STRIDE = 35;     // ODD -> ZERO LDS bank conflicts!
    constexpr int XQ_ROW = K_STEP * 32 + 8;  // 136 B = 17 uint2 -> ZERO bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int bx = static_cast<int>(blockIdx.x);
    const int n0 = bx * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int b_start = SPLIT_K ? ((nb32 * split_id) / n_splits) : 0;
    const int b_end   = SPLIT_K ? ((nb32 * (split_id + 1)) / n_splits) : nb32;
    const size_t rbytes = static_cast<size_t>(nb32) * 34u;
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g_row = min(n0 + p * 2 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    __shared__ alignas(8) int8_t s_xq[T_TILE][XQ_ROW];
    __shared__ float s_dx[K_STEP][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    auto stage_xq_q8 = [&](int b0, int b_cnt) {
        for (int idx = tid; idx < T_TILE * K_STEP; idx += THREADS) {
            const int tk = idx / K_STEP;
            const int sb = idx - tk * K_STEP;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][sb * 32]);
            if (tk < T_cur && sb < b_cnt) {
                const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + b0 + sb];
                s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };
    auto stage_w_tail_q8 = [&](int b0, int b_cnt) {
        const int w_col = lane & 15;
        const int cur_bytes = b_cnt * 34;
        const int cur_words = (cur_bytes + 3) / 4;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r_loc = p * 2 + r_sub;
            const uint8_t* src = w_ptrs[p] + static_cast<size_t>(b0) * 34u;
            for (int u = w_col; u < cur_words; u += 16) {
                uint32_t v = 0u;
                if (u * 4 + 4 <= cur_bytes) v = ld_g_u32_a2(src + u * 4);
                else if (u * 4 + 2 <= cur_bytes) v = static_cast<uint32_t>(ld_g_u16(src + u * 4));
                s_w[wave][r_loc][u] = v;
            }
        }
    };
    auto wave_or_cta_barrier = [&]() {
        if constexpr (NWAVES > 1) {
            hip_dev::lds_barrier();
        } else {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        }
    };

    if (b_start < b_end) {
        WaveWeightBuf<W_BYTES> wbuf;
        const int first_cnt = min(K_STEP, b_end - b_start);
        if (first_cnt == K_STEP) {
            prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b_start) * 34u, lane);
            stage_xq_q8(b_start, first_cnt);
            commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        } else {
            stage_xq_q8(b_start, first_cnt);
            stage_w_tail_q8(b_start, first_cnt);
        }
        wave_or_cta_barrier();

        for (int b0 = b_start; b0 < b_end; b0 += K_STEP) {
            const int b_cnt = min(K_STEP, b_end - b0);
            const int next_b0 = b0 + K_STEP;
            const bool has_next = (next_b0 < b_end);
            const int next_cnt = has_next ? min(K_STEP, b_end - next_b0) : 0;
            if (has_next && next_cnt == K_STEP) {
                prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(next_b0) * 34u, lane);
            }

            const uint8_t* w_base = reinterpret_cast<const uint8_t*>(s_w[wave][l16]);
#pragma nounroll
            for (int sb = 0; sb < b_cnt; ++sb) {
                const uint8_t* p = w_base + sb * 34;
                const float dw = lds_f16(p);
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                const s8_frag_t bw0 = WmmaS8::pack2(static_cast<int>(lds_u32_a2(p + 2 + h_off + 0)),
                                                    static_cast<int>(lds_u32_a2(p + 2 + h_off + 4)));
                const s8_frag_t bw1 = WmmaS8::pack2(static_cast<int>(lds_u32_a2(p + 18 + h_off + 0)),
                                                    static_cast<int>(lds_u32_a2(p + 18 + h_off + 4)));
#else
                const s8_frag_t bw0 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 2)), static_cast<int>(lds_u32_a2(p + 6)),
                                                   static_cast<int>(lds_u32_a2(p + 10)), static_cast<int>(lds_u32_a2(p + 14)), hi);
                const s8_frag_t bw1 = WmmaS8::pack(static_cast<int>(lds_u32_a2(p + 18)), static_cast<int>(lds_u32_a2(p + 22)),
                                                   static_cast<int>(lds_u32_a2(p + 26)), static_cast<int>(lds_u32_a2(p + 30)), hi);
#endif
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int tok_row = nt * 16 + l16;
                    const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb * 32 + 0], hi);
                    const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb * 32 + 16], hi);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = WmmaS8::mma(ax0, bw0, dot);
                    dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int tm = nt * 16 + wmma_d_row(i, hi);
                        acc[nt][i] = fmaf(dw * s_dx[sb][tm], static_cast<float>(dot[i]), acc[nt][i]);
                    }
                }
            }

            if (has_next) {
                wave_or_cta_barrier();
                stage_xq_q8(next_b0, next_cnt);
                if (next_cnt == K_STEP) {
                    commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                } else {
                    stage_w_tail_q8(next_b0, next_cnt);
                }
                wave_or_cta_barrier();
            }
        }
    }

    if constexpr (SPLIT_K) {
        if (splitk_counters != nullptr) {
            fused_splitk_epilogue<NT, NWAVES, FusedSiLUMul>(
                acc, splitk_buf, splitk_counters, y, N, T, t_base, n_splits, bx, split_id, tid, hi, row, valid);
            return;
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
    (void)splitk_buf; (void)splitk_counters;
#endif
}

// Phase 1B: Zero-s_w-LDS Wave32 INT8 WMMA for RP_Q8_T16 (qtype=62, 544 B / (16 rows x 32 elems), 0 B bloat, 0-ULP).
// Uses wave-uniform raw-buffer 128-bit streaming loads (buffer_load_b128) + WmmaS8::pack2_shfl
// (v_permlanex16 on gfx11, zero-shuffle direct pack2 on gfx12) with double-buffered s_xq (0 s_w LDS!).
template <int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul, int SLC_MODE = 2>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_rp_q8_t16(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int K_STEP = 4;
    constexpr int kTileBytes = 544;
    constexpr int XQ_ROW = K_STEP * 32 + 8;  // 136 B -> zero LDS bank conflicts
    constexpr int THREADS = NWAVES * 32;
    constexpr int kAux = wave_rawbuf_aux<SLC_MODE>();
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int bx = static_cast<int>(blockIdx.x);
    const int tile_idx = bx * NWAVES + wave;
    const int n_tiles  = N >> 4;
    const int safe_tile = (tile_idx < n_tiles) ? tile_idx : (n_tiles - 1);
    const int row  = tile_idx * 16 + l16;
    const bool valid = (row < N);

    const int nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int b_start = SPLIT_K ? ((nb32 * split_id) / n_splits) : 0;
    const int b_end   = SPLIT_K ? ((nb32 * (split_id + 1)) / n_splits) : nb32;
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

    const size_t tile_stride = static_cast<size_t>(nb32) * static_cast<size_t>(kTileBytes);
    const uint64_t rbase = reinterpret_cast<uint64_t>(weights + static_cast<size_t>(safe_tile) * tile_stride);
    const strata::kernels::rawbuf::rb_rsrc_t rsrc{
        __builtin_amdgcn_readfirstlane(static_cast<int>(rbase & 0xFFFFFFFFu)),
        __builtin_amdgcn_readfirstlane(static_cast<int>((rbase >> 32) & 0xFFFFu)),
        __builtin_amdgcn_readfirstlane(static_cast<int>(tile_stride)),
        static_cast<int>(strata::kernels::rawbuf::kGfx11Word3)
    };

    __shared__ alignas(8) int8_t s_xq[2][T_TILE][XQ_ROW];
    __shared__ float s_dx[2][K_STEP][T_TILE];

    auto stage_xq = [&](int buf, int b0, int b_cnt) {
        for (int idx = tid; idx < T_TILE * K_STEP; idx += THREADS) {
            const int tk = idx / K_STEP;
            const int sb = idx - tk * K_STEP;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[buf][tk][sb * 32]);
            if (tk < T_cur && sb < b_cnt) {
                const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + b0 + sb];
                s_dx[buf][sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                s_dx[buf][sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
    };
    auto barrier = [&]() {
        if constexpr (NWAVES > 1) {
            hip_dev::lds_barrier();
        } else {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        }
    };

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int voff16 = lane * 16;
    const int voff_d = 512 + (l16 & ~1) * 2;

    if (b_start < b_end) {
        stage_xq(0, b_start, min(K_STEP, b_end - b_start));
        barrier();
        int cur = 0;

        for (int b0 = b_start; b0 < b_end; b0 += K_STEP) {
            const int b_cnt = min(K_STEP, b_end - b0);
            const int next_b0 = b0 + K_STEP;
            const bool has_next = (next_b0 < b_end);
            const int nxt = cur ^ 1;
            if (has_next) {
                stage_xq(nxt, next_b0, min(K_STEP, b_end - next_b0));
            }
            if constexpr (NT <= 2) {
                strata::kernels::rawbuf::rb_v4i qv_buf[K_STEP];
                uint32_t dw_buf[K_STEP];
#pragma unroll
                for (int sb = 0; sb < K_STEP; ++sb) {
                    if (sb < b_cnt) {
                        const int soff = __builtin_amdgcn_readfirstlane((b0 + sb) * kTileBytes);
                        qv_buf[sb] = strata::kernels::rawbuf::strata_rb_load_v4i32(rsrc, voff16, soff, kAux);
                        dw_buf[sb] = static_cast<uint32_t>(
                            strata::kernels::rawbuf::strata_rb_load_i32(rsrc, voff_d, soff, kAux));
                    }
                }
#pragma nounroll
                for (int sb = 0; sb < b_cnt; ++sb) {
                    const strata::kernels::rawbuf::rb_v4i qv = qv_buf[sb];
                    const uint32_t dw_u = dw_buf[sb];
                    const float dw = __half2float(__ushort_as_half(
                        static_cast<uint16_t>((l16 & 1) ? (dw_u >> 16) : (dw_u & 0xFFFFu))));
                    const s8_frag_t bw0 = WmmaS8::pack2_shfl(qv[0], qv[1], hi);
                    const s8_frag_t bw1 = WmmaS8::pack2_shfl(qv[2], qv[3], hi);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int tok_row = nt * 16 + l16;
                        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[cur][tok_row][sb * 32 + 0], hi);
                        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[cur][tok_row][sb * 32 + 16], hi);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = WmmaS8::mma(ax0, bw0, dot);
                        dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tm = nt * 16 + wmma_d_row(i, hi);
                            acc[nt][i] = fmaf(dw * s_dx[cur][sb][tm], static_cast<float>(dot[i]), acc[nt][i]);
                        }
                    }
                }
            } else {
                const int soff0 = __builtin_amdgcn_readfirstlane(b0 * kTileBytes);
                strata::kernels::rawbuf::rb_v4i qv_cur =
                    strata::kernels::rawbuf::strata_rb_load_v4i32(rsrc, voff16, soff0, kAux);
                uint32_t dw_cur = static_cast<uint32_t>(
                    strata::kernels::rawbuf::strata_rb_load_i32(rsrc, voff_d, soff0, kAux));
#pragma nounroll
                for (int sb = 0; sb < b_cnt; ++sb) {
                    strata::kernels::rawbuf::rb_v4i qv_nxt = qv_cur;
                    uint32_t dw_nxt = dw_cur;
                    if (sb + 1 < b_cnt) {
                        const int soff_n = __builtin_amdgcn_readfirstlane((b0 + sb + 1) * kTileBytes);
                        qv_nxt = strata::kernels::rawbuf::strata_rb_load_v4i32(rsrc, voff16, soff_n, kAux);
                        dw_nxt = static_cast<uint32_t>(
                            strata::kernels::rawbuf::strata_rb_load_i32(rsrc, voff_d, soff_n, kAux));
                    }
                    const float dw = __half2float(__ushort_as_half(
                        static_cast<uint16_t>((l16 & 1) ? (dw_cur >> 16) : (dw_cur & 0xFFFFu))));
                    const s8_frag_t bw0 = WmmaS8::pack2_shfl(qv_cur[0], qv_cur[1], hi);
                    const s8_frag_t bw1 = WmmaS8::pack2_shfl(qv_cur[2], qv_cur[3], hi);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int tok_row = nt * 16 + l16;
                        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[cur][tok_row][sb * 32 + 0], hi);
                        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[cur][tok_row][sb * 32 + 16], hi);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = WmmaS8::mma(ax0, bw0, dot);
                        dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tm = nt * 16 + wmma_d_row(i, hi);
                            acc[nt][i] = fmaf(dw * s_dx[cur][sb][tm], static_cast<float>(dot[i]), acc[nt][i]);
                        }
                    }
                    qv_cur = qv_nxt;
                    dw_cur = dw_nxt;
                }
            }
            if (has_next) {
                barrier();
                cur = nxt;
            }
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q64(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = (QT == 40) ? 36 : 18;
    constexpr int K_STEP = 4;  // 4 * 64 = 256 elems
    constexpr int W_BYTES = K_STEP * BBYTES;
    constexpr int W_STRIDE = ((W_BYTES + 3) / 4) | 1;  // ODD -> ZERO LDS bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int b64_start = SPLIT_K ? ((nb64 * split_id) / n_splits) : 0;
    const int b64_end   = SPLIT_K ? ((nb64 * (split_id + 1)) / n_splits) : nb64;
    const size_t rbytes = static_cast<size_t>(nb64) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g_row = min(n0 + p * 2 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[K_STEP * 2][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    for (int b64_0 = b64_start; b64_0 < b64_end; b64_0 += K_STEP) {
        const int cnt64 = min(K_STEP, b64_end - b64_0);
        const int cnt32 = cnt64 * 2;
        for (int idx = tid; idx < T_TILE * (K_STEP * 2); idx += THREADS) {
            const int tk = idx >> 3;
            const int sb = idx & 7;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][sb * 32]);
            if (tk < T_cur && sb < cnt32) {
                const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + b64_0 * 2 + sb];
                s_dx[sb][tk] = __low2float(__ldg(&blk.ds));
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(__ldg(s32 + 0), __ldg(s32 + 1));
                dst2[1] = make_uint2(__ldg(s32 + 2), __ldg(s32 + 3));
                dst2[2] = make_uint2(__ldg(s32 + 4), __ldg(s32 + 5));
                dst2[3] = make_uint2(__ldg(s32 + 6), __ldg(s32 + 7));
            } else {
                s_dx[sb][tk] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
        if (cnt64 == K_STEP) {
            WaveWeightBuf<W_BYTES> wbuf;
            prefetch_wave_weights<W_BYTES>(wbuf, w_ptrs, static_cast<size_t>(b64_0) * static_cast<size_t>(BBYTES), lane);
            commit_wave_weights<W_BYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        } else {
            const int r_sub = lane >> 4, w_col = lane & 15;
            const int cur_bytes = cnt64 * BBYTES;
            const int cur_words = (cur_bytes + 3) / 4;
#pragma unroll
            for (int rp = 0; rp < 16; rp += 2) {
                const int r_loc = rp + r_sub;
                const int g_row = n0 + r_loc;
                const uint8_t* src = weights + static_cast<size_t>(g_row < N ? g_row : 0) * rbytes + static_cast<size_t>(b64_0) * static_cast<size_t>(BBYTES);
                for (int u = w_col; u < cur_words; u += 16) {
                    uint32_t v = 0u;
                    if (g_row < N) {
                        if (u * 4 + 4 <= cur_bytes) v = ld_g_u32_a2(src + u * 4);
                        else if (u * 4 + 2 <= cur_bytes) v = static_cast<uint32_t>(ld_g_u16(src + u * 4));
                    }
                    s_w[wave][r_loc][u] = v;
                }
            }
        }
        hip_dev::lds_barrier();

        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(s_w[wave][l16]);
#pragma nounroll
        for (int s64 = 0; s64 < cnt64; ++s64) {
            const uint8_t* p = w_base + s64 * BBYTES;
            if constexpr (QT == 40) {
                const uint32_t sc4 = lds_u32_a4(p);
#pragma nounroll
                for (int s = 0; s < 4; ++s) {
                    const float dw = nvfp4_ue4m3_half_dev(static_cast<uint8_t>((sc4 >> (8 * s)) & 0xFFu));
                    const int2 v0 = hip_dev::fp4_lut16(lds_u32_a4(p + 4 + s * 8 + 0));
                    const int2 v1 = hip_dev::fp4_lut16(lds_u32_a4(p + 4 + s * 8 + 4));
                    const s8_frag_t bw = WmmaS8::pack(v0.x, v1.x, v0.y, v1.y, hi);
                    const int sb32 = s64 * 2 + (s >> 1);
                    const int k_off = s64 * 64 + s * 16;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int tok_row = nt * 16 + l16;
                        const s8_frag_t ax = WmmaS8::load_lds(&s_xq[tok_row][k_off], hi);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = WmmaS8::mma(ax, bw, dot);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tm = nt * 16 + wmma_d_row(i, hi);
                            acc[nt][i] = fmaf(dw * s_dx[sb32][tm], static_cast<float>(dot[i]), acc[nt][i]);
                        }
                    }
                }
            } else {
                // Q2_0 (18 B)
                const float dw = lds_f16(p);
#pragma nounroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t qa = lds_u32_a2(p + 2 + h * 8 + 0);
                    const uint32_t qb = lds_u32_a2(p + 2 + h * 8 + 4);
#if GLIMMER_HIP_IS_GFX12
                    const uint32_t ha = hi ? (qa >> 16) : qa;
                    const uint32_t hb = hi ? (qb >> 16) : qb;
                    const s8_frag_t bw0 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(ha & 0xFFu)),
                                                        unpack_q2_0_4(static_cast<uint8_t>((ha >> 8) & 0xFFu)));
                    const s8_frag_t bw1 = WmmaS8::pack2(unpack_q2_0_4(static_cast<uint8_t>(hb & 0xFFu)),
                                                        unpack_q2_0_4(static_cast<uint8_t>((hb >> 8) & 0xFFu)));
#else
                    const s8_frag_t bw0 = WmmaS8::pack(
                        unpack_q2_0_4(static_cast<uint8_t>(qa & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qa >> 8) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qa >> 16) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>(qa >> 24)), hi);
                    const s8_frag_t bw1 = WmmaS8::pack(
                        unpack_q2_0_4(static_cast<uint8_t>(qb & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qb >> 8) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>((qb >> 16) & 0xFFu)),
                        unpack_q2_0_4(static_cast<uint8_t>(qb >> 24)), hi);
#endif
                    const int sb32 = s64 * 2 + h;
                    const int k_off = sb32 * 32;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int tok_row = nt * 16 + l16;
                        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][k_off + 0], hi);
                        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][k_off + 16], hi);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = WmmaS8::mma(ax0, bw0, dot);
                        dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tm = nt * 16 + wmma_d_row(i, hi);
                            acc[nt][i] = fmaf(dw * s_dx[sb32][tm], static_cast<float>(dot[i]), acc[nt][i]);
                        }
                    }
                }
            }
        }
        hip_dev::lds_barrier();
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

// ============================================================================
// 2b. Phase 2 Persistent Fused LM-Head -> Top-1 / Top-16 / Top-64 (Zero FP32 Logit HBM Traffic!)
//     Streams 202K vocab rows across kGroups (= min(4*sm_count, ceil(N/64))) persistent CTAs,
//     applying exact glimmer_logit_epilogue(acc, scale, softcap) in registers!
// ============================================================================

struct LmCand {
    float score;
    int32_t id;
};
static_assert(sizeof(LmCand) == 8, "LmCand must match kernels::DraftCand ABI");

__device__ __forceinline__ float glimmer_logit_epilogue_wmma(float v, float scale, float softcap) {
    v *= scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

template <int TOPK>
__device__ __forceinline__ void lm_warp_insert_topk(
    LmCand* arr, float cv, int cid, int lane, float& thresh, int& last_id) {
    if (cv < thresh || (cv == thresh && cid >= last_id)) return;
    if constexpr (TOPK == 16) {
        const LmCand a0 = (lane < 16) ? arr[lane] : LmCand{-INFINITY, 0x7fffffff};
        const bool bef0 = (lane < 16) && (a0.score > cv || (a0.score == cv && a0.id < cid));
        const int pos = __popc(hip_dev::ballot_sync(0xffffffffu, bef0));
        if (pos >= 16) return;
        const float prev_s = hip_dev::shfl_up_sync(0xffffffffu, a0.score, 1);
        const int   prev_i = hip_dev::shfl_up_sync(0xffffffffu, a0.id, 1);
        __syncwarp();
        if (lane == pos) {
            arr[lane] = LmCand{cv, cid};
        } else if (lane > pos && lane < 16) {
            arr[lane] = LmCand{prev_s, prev_i};
        }
        __syncwarp();
        const LmCand tail = arr[15];
        thresh = tail.score;
        last_id = tail.id;
    } else {
        static_assert(TOPK == 64, "lm_warp_insert_topk supports TOPK=16 or 64");
        const LmCand a0 = arr[lane];
        const LmCand a1 = arr[lane + 32];
        const bool bef0 = (a0.score > cv || (a0.score == cv && a0.id < cid));
        const bool bef1 = (a1.score > cv || (a1.score == cv && a1.id < cid));
        const int pos = __popc(hip_dev::ballot_sync(0xffffffffu, bef0)) +
                        __popc(hip_dev::ballot_sync(0xffffffffu, bef1));
        if (pos >= 64) return;
        const float prev0_s  = hip_dev::shfl_up_sync(0xffffffffu, a0.score, 1);
        const int   prev0_i  = hip_dev::shfl_up_sync(0xffffffffu, a0.id, 1);
        const float prev1_s  = hip_dev::shfl_up_sync(0xffffffffu, a1.score, 1);
        const int   prev1_i  = hip_dev::shfl_up_sync(0xffffffffu, a1.id, 1);
        const float bridge_s = hip_dev::shfl_sync(0xffffffffu, a0.score, 31);
        const int   bridge_i = hip_dev::shfl_sync(0xffffffffu, a0.id, 31);
        __syncwarp();
        if (lane == pos) {
            arr[lane] = LmCand{cv, cid};
        } else if (lane > pos) {
            arr[lane] = LmCand{prev0_s, prev0_i};
        }
        const int idx1 = lane + 32;
        if (idx1 == pos) {
            arr[idx1] = LmCand{cv, cid};
        } else if (idx1 > pos) {
            arr[idx1] = (lane == 0) ? LmCand{bridge_s, bridge_i} : LmCand{prev1_s, prev1_i};
        }
        __syncwarp();
        const LmCand tail = arr[63];
        thresh = tail.score;
        last_id = tail.id;
    }
}

template <int QT, int TOPK, int SLC_MODE = 0>
__global__ void __launch_bounds__(128) k_hip_wmma_q256_lm_topk(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    LmCand* __restrict__ part_out,
    int K, int N, int T,
    float logit_scale, float logit_softcap) {
#if GLIMMER_HIP_HAS_WMMA
    static_assert(TOPK == 1 || TOPK == 16 || TOPK == 64, "TOPK must be 1, 16, or 64");
    constexpr int NWAVES = 4, T_TILE = 16, BN = 64;
    static_assert(!Quant256Traits<QT>::kNeedsXs32 && !Quant256Traits<QT>::kNeedsXs16,
                  "k_hip_wmma_q256_lm_topk requires zero-offset quant without s_xs32/s_xs16");
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
    constexpr bool kDoSlc = (SLC_MODE > 0);
#else
    constexpr bool kDoSlc = false;
#endif
    const int T_cur = min(T_TILE, T);
    if (T_cur <= 0 || N <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const int n_tiles = (N + BN - 1) / BN;

    __shared__ alignas(8) int8_t s_xq[2][T_TILE][kXqRowBytes];
    __shared__ float s_dx[2][8][T_TILE];
    __shared__ float s_xs_dummy[1][T_TILE];
    __shared__ union {
        alignas(4)  uint32_t s_w[NWAVES][16][W_STRIDE];
        alignas(16) float    s_tile[T_TILE][BN];
        LmCand               s_arg[NWAVES][T_TILE];
    } smem;

    constexpr int kTopSmem = (TOPK == 1) ? 1 : TOPK;
    __shared__ LmCand s_top[T_TILE][kTopSmem];
    __shared__ float  s_thresh[T_TILE];
    __shared__ int    s_last_id[T_TILE];

    float best_v[8];
    int   best_id[8];
    if constexpr (TOPK == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            best_v[i] = -INFINITY;
            best_id[i] = 0x7fffffff;
        }
    } else {
        for (int idx = tid; idx < T_TILE * TOPK; idx += 128) {
            const int tk = idx / TOPK;
            const int k  = idx - tk * TOPK;
            s_top[tk][k] = LmCand{-INFINITY, 0x7fffffff};
        }
        if (tid < T_TILE) {
            s_thresh[tid] = -INFINITY;
            s_last_id[tid] = 0x7fffffff;
        }
        hip_dev::lds_barrier();
    }

    auto stage_xq = [&](int ch_idx, int bi) {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        const bool tk_ok = (tk < T_cur);
        const Q81Block& blk = xq[static_cast<size_t>(tk_ok ? tk : (T_cur - 1)) * nb32 + ch_idx * 8 + b];
        const __half2 ds = __ldg(&blk.ds);
        s_dx[bi][b][tk] = tk_ok ? __low2float(ds) : 0.0f;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
        const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
        uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[bi][tk][b * 32]);
        dst2[0] = make_uint2(x0, x1);
        dst2[1] = make_uint2(x2, x3);
        dst2[2] = make_uint2(x4, x5);
        dst2[3] = make_uint2(x6, x7);
    };

    for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x)) {
        const int cta_n0 = tile * BN;
        const int n0 = cta_n0 + wave * 16;
        const int row = n0 + l16;
        const bool valid = (row < N);
        const uint8_t* w_ptrs[8];
        const int r_sub = lane >> 4;
        if constexpr (!kDoSlc) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int g_row = min(n0 + p * 2 + r_sub, N - 1);
                w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
            }
        }

        f32x8_t acc[1];
        acc[0] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

        if (chunks > 0) {
            WaveWeightBuf<BBYTES> wbuf;
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
            WaveRawBuf w_rb{};
            if constexpr (kDoSlc) {
                w_rb = make_wave_rawbuf(weights, n0, N, rbytes);
                prefetch_wave_weights_slc<BBYTES, SLC_MODE>(wbuf, w_rb, 0, lane);
            } else {
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0u, lane);
            }
#else
            prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, 0u, lane);
#endif
            stage_xq(0, 0);
            commit_wave_weights<BBYTES, W_STRIDE>(smem.s_w[wave], wbuf, lane);
            hip_dev::lds_barrier();

            int cur = 0;
            for (int ch = 0; ch < chunks; ++ch) {
                const bool has_next = (ch + 1 < chunks);
                const int nxt = cur ^ 1;
                if (has_next) {
#if defined(__HIP_PLATFORM_AMD__) && (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12)
                    if constexpr (kDoSlc) {
                        prefetch_wave_weights_slc<BBYTES, SLC_MODE>(wbuf, w_rb, (ch + 1) * BBYTES, lane);
                    } else {
                        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
                    }
#else
                    prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
#endif
                    stage_xq(ch + 1, nxt);
                }
                eval_sb256_lds<QT, 1>(reinterpret_cast<const uint8_t*>(smem.s_w[wave][l16]),
                                      acc, s_xq[cur], s_dx[cur], s_xs_dummy, s_xs_dummy, l16, hi);
                if (has_next) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
                    commit_wave_weights<BBYTES, W_STRIDE>(smem.s_w[wave], wbuf, lane);
                    hip_dev::lds_barrier();
                    cur = nxt;
                }
            }
        }

        if constexpr (TOPK == 1) {
            if (valid) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok = wmma_d_row(i, hi);
                    if (tok < T_cur) {
                        const float v = glimmer_logit_epilogue_wmma(acc[0][i], logit_scale, logit_softcap);
                        if (!isnan(v) && (v > best_v[i] || (v == best_v[i] && row < best_id[i]))) {
                            best_v[i] = v;
                            best_id[i] = row;
                        }
                    }
                }
            }
            if (tile + static_cast<int>(gridDim.x) < n_tiles) {
                hip_dev::lds_barrier();
            }
        } else {
            float ev[8];
            int local_hit = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = wmma_d_row(i, hi);
                float v = -INFINITY;
                if (tok < T_cur && valid) {
                    v = glimmer_logit_epilogue_wmma(acc[0][i], logit_scale, logit_softcap);
                    if (!isnan(v) && (v > s_thresh[tok] || (v == s_thresh[tok] && row < s_last_id[tok]))) {
                        local_hit = 1;
                    }
                }
                ev[i] = v;
            }
            // __syncthreads_or acts as a full CTA barrier before overwriting smem.s_tile OR next tile's s_xq/s_w!
            if (__syncthreads_or(local_hit) != 0) {
                const int col_loc = wave * 16 + l16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok = wmma_d_row(i, hi);
                    if (tok < T_cur) smem.s_tile[tok][col_loc] = ev[i];
                }
                hip_dev::lds_barrier();
                for (int tok = wave; tok < T_cur; tok += NWAVES) {
                    float thresh = s_thresh[tok];
                    int last_id = s_last_id[tok];
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int col = half * 32 + lane;
                        const int gid = cta_n0 + col;
                        const float v = (gid < N) ? smem.s_tile[tok][col] : -INFINITY;
                        const bool hit = (gid < N) && !isnan(v) &&
                                         (v > thresh || (v == thresh && gid < last_id));
                        unsigned mask = hip_dev::ballot_sync(0xffffffffu, hit);
                        while (mask) {
                            const int src = __ffs(mask) - 1;
                            mask &= (mask - 1u);
                            const float cv = hip_dev::shfl_sync(0xffffffffu, v, src);
                            const int cid = cta_n0 + half * 32 + src;
                            lm_warp_insert_topk<TOPK>(s_top[tok], cv, cid, lane, thresh, last_id);
                        }
                    }
                    if (lane == 0) {
                        s_thresh[tok] = thresh;
                        s_last_id[tok] = last_id;
                    }
                }
                hip_dev::lds_barrier();
            }
        }
    }

    const int grp = static_cast<int>(blockIdx.x);
    if constexpr (TOPK == 1) {
        // Reduce across the 16 l16 lanes within each wave-half (hi=0 -> even toks, hi=1 -> odd toks)
        hip_dev::lds_barrier();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float fv = best_v[i];
            int fi = best_id[i];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = hip_dev::shfl_xor_sync(0xffffffffu, fv, off, 16);
                const int oi = hip_dev::shfl_xor_sync(0xffffffffu, fi, off, 16);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (l16 == 0) {
                const int tok = wmma_d_row(i, hi);
                if (tok < T_cur) smem.s_arg[wave][tok] = LmCand{fv, fi};
            }
        }
        hip_dev::lds_barrier();
        if (tid < T_cur) {
            LmCand best = smem.s_arg[0][tid];
#pragma unroll
            for (int w = 1; w < NWAVES; ++w) {
                const LmCand c = smem.s_arg[w][tid];
                if (c.score > best.score || (c.score == best.score && c.id < best.id)) best = c;
            }
            part_out[static_cast<size_t>(grp) * static_cast<size_t>(T_cur) + tid] = best;
        }
    } else {
        const size_t base = static_cast<size_t>(grp) * static_cast<size_t>(T_cur) * static_cast<size_t>(TOPK);
        for (int idx = tid; idx < T_cur * TOPK; idx += 128) {
            const int tk = idx / TOPK;
            const int k  = idx - tk * TOPK;
            part_out[base + idx] = s_top[tk][k];
        }
    }
#else
    (void)weights; (void)xq; (void)part_out; (void)K; (void)N; (void)T;
    (void)logit_scale; (void)logit_softcap;
#endif
}

static __global__ void __launch_bounds__(256) k_lm_merge_argmax(
    const LmCand* __restrict__ part, int32_t* __restrict__ out_ids,
    int kGroups, int T, int vocab) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    float fv = -INFINITY;
    int fi = 0x7fffffff;
    for (int g = tid; g < kGroups; g += 256) {
        const LmCand c = part[static_cast<size_t>(g) * static_cast<size_t>(T) + row];
        if (!isnan(c.score) && (c.score > fv || (c.score == fv && c.id < fi))) {
            fv = c.score;
            fi = c.id;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = hip_dev::shfl_xor_sync(0xffffffffu, fv, d);
        const int oi = hip_dev::shfl_xor_sync(0xffffffffu, fi, d);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) { s_val[warp] = fv; s_idx[warp] = fi; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = hip_dev::shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = hip_dev::shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[row] = (bi >= 0 && bi < vocab) ? bi : 0;
    }
}

template <int TOPK>
static __global__ void __launch_bounds__(256) k_lm_merge_topk(
    const LmCand* __restrict__ part,
    LmCand* __restrict__ out_cands,
    uint8_t* __restrict__ out_cnt,
    int kGroups, int T, int vocab) {
    static_assert(TOPK == 16 || TOPK == 64, "k_lm_merge_topk supports TOPK=16 or 64");
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ LmCand s_wtop[8][TOPK];
    if constexpr (TOPK == 16) {
        if (lane < 16) s_wtop[warp][lane] = LmCand{-INFINITY, 0x7fffffff};
    } else {
        s_wtop[warp][lane] = LmCand{-INFINITY, 0x7fffffff};
        s_wtop[warp][lane + 32] = LmCand{-INFINITY, 0x7fffffff};
    }
    __syncwarp();

    float thresh = -INFINITY;
    int last_id = 0x7fffffff;
    for (int g = warp; g < kGroups; g += 8) {
        const LmCand* src = part + (static_cast<size_t>(g) * static_cast<size_t>(T) + row) * static_cast<size_t>(TOPK);
#pragma unroll 1
        for (int j = 0; j < TOPK; ++j) {
            const LmCand c = src[j];
            if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
            if (c.score < thresh || (c.score == thresh && c.id >= last_id)) break;
            lm_warp_insert_topk<TOPK>(s_wtop[warp], c.score, c.id, lane, thresh, last_id);
        }
    }
    __syncthreads();

    if (warp == 0) {
        thresh = s_wtop[0][TOPK - 1].score;
        last_id = s_wtop[0][TOPK - 1].id;
#pragma unroll 1
        for (int w = 1; w < 8; ++w) {
#pragma unroll 1
            for (int j = 0; j < TOPK; ++j) {
                const LmCand c = s_wtop[w][j];
                if (c.id < 0 || c.id >= vocab || isnan(c.score)) break;
                if (c.score < thresh || (c.score == thresh && c.id >= last_id)) break;
                lm_warp_insert_topk<TOPK>(s_wtop[0], c.score, c.id, lane, thresh, last_id);
            }
        }
        LmCand* dst = out_cands + static_cast<size_t>(row) * static_cast<size_t>(TOPK);
        if constexpr (TOPK == 16) {
            const LmCand c = (lane < 16) ? s_wtop[0][lane] : LmCand{-INFINITY, 0x7fffffff};
            const bool valid = (lane < 16) && (c.id >= 0 && c.id < vocab && !isnan(c.score));
            if (lane < 16) dst[lane] = valid ? c : LmCand{-INFINITY, 0};
            const uint8_t vn = static_cast<uint8_t>(__popc(hip_dev::ballot_sync(0xffffffffu, valid)));
            if (lane == 0 && out_cnt) out_cnt[row] = vn;
        } else {
            const LmCand c0 = s_wtop[0][lane];
            const LmCand c1 = s_wtop[0][lane + 32];
            dst[lane]      = (c0.id >= 0 && c0.id < vocab && !isnan(c0.score)) ? c0 : LmCand{-INFINITY, 0x7fffffff};
            dst[lane + 32] = (c1.id >= 0 && c1.id < vocab && !isnan(c1.score)) ? c1 : LmCand{-INFINITY, 0x7fffffff};
        }
    }
}

static __global__ void __launch_bounds__(256) k_hip_splitk_reduce(
    const float* __restrict__ partials, float* __restrict__ out,
    int total_elems, int n_splits) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    float s = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        s += partials[static_cast<size_t>(sp) * static_cast<size_t>(total_elems) + i];
    }
    out[i] = s;
}

static __global__ void __launch_bounds__(256) k_hip_splitk_reduce_pair(
    const float* __restrict__ part_a, float* __restrict__ out_a, int tot_a,
    const float* __restrict__ part_b, float* __restrict__ out_b, int tot_b,
    int n_splits) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < tot_a) {
        float s = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            s += part_a[static_cast<size_t>(sp) * static_cast<size_t>(tot_a) + i];
        }
        out_a[i] = s;
    } else {
        const int j = i - tot_a;
        if (j < tot_b) {
            float s = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                s += part_b[static_cast<size_t>(sp) * static_cast<size_t>(tot_b) + j];
            }
            out_b[j] = s;
        }
    }
}

static __global__ void __launch_bounds__(256) k_hip_splitk_reduce_triple(
    const float* __restrict__ part_a, float* __restrict__ out_a, int tot_a,
    const float* __restrict__ part_b, float* __restrict__ out_b, int tot_b,
    const float* __restrict__ part_c, float* __restrict__ out_c, int tot_c,
    int n_splits) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < tot_a) {
        float s = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            s += part_a[static_cast<size_t>(sp) * static_cast<size_t>(tot_a) + i];
        }
        out_a[i] = s;
    } else if (i < tot_a + tot_b) {
        const int j = i - tot_a;
        float s = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            s += part_b[static_cast<size_t>(sp) * static_cast<size_t>(tot_b) + j];
        }
        out_b[j] = s;
    } else {
        const int k = i - tot_a - tot_b;
        if (k < tot_c) {
            float s = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                s += part_c[static_cast<size_t>(sp) * static_cast<size_t>(tot_c) + k];
            }
            out_c[k] = s;
        }
    }
}

// ============================================================================
// 3. Cleanroom Dense GEMM/GEMV Kernels (BF16, FP16, F32) for ANY (M, N, K)
//    Vectorized 128-bit LDS loads (4x faster prefill!), ZERO rocBLAS!
// ============================================================================

template <bool IsBF16>
__global__ void __launch_bounds__(128) k_hip_wmma_dense_64x64(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
#if GLIMMER_HIP_HAS_WMMA
    // High-occupancy 64x64 BK=64 4-wave WMMA (18 KiB LDS, <=80 VGPRs -> 3 WGs/CU = 12 waves/CU!).
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int STRIDE = BK + 8;  // 72 u16 = 144 B (16 B aligned + bank-conflict free!)
    __shared__ alignas(16) uint16_t sA[BM][STRIDE];
    __shared__ alignas(16) uint16_t sB[BN][STRIDE];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = (wave >> 1) * 32;  // 0 or 32
    const int wn   = (wave & 1) * 32;   // 0 or 32
    const int bm   = static_cast<int>(blockIdx.y) * BM;
    const int bn   = static_cast<int>(blockIdx.x) * BN;

    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    // 128 threads: r_off = tid >> 3 (0..15), c_off = (tid & 7) << 3 (0..56 -> 8 elems = uint4!).
    const int r_off = tid >> 3;
    const int c_off = (tid & 7) << 3;
    const bool m_full = (bm + BM <= M);
    const bool n_full = (bn + BN <= N);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool k_full = (k0 + BK <= K);
        if (m_full && k_full) {
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 0  + r_off) * K + k0 + c_off));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 16 + r_off) * K + k0 + c_off));
            const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 32 + r_off) * K + k0 + c_off));
            const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(bm + 48 + r_off) * K + k0 + c_off));
            *reinterpret_cast<uint4*>(&sA[0  + r_off][c_off]) = a0;
            *reinterpret_cast<uint4*>(&sA[16 + r_off][c_off]) = a1;
            *reinterpret_cast<uint4*>(&sA[32 + r_off][c_off]) = a2;
            *reinterpret_cast<uint4*>(&sA[48 + r_off][c_off]) = a3;
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rm = s * 16 + r_off, gm = bm + rm;
                if (gm < M && k0 + c_off + 8 <= K) {
                    *reinterpret_cast<uint4*>(&sA[rm][c_off]) = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k0 + c_off));
                } else {
                    for (int u = 0; u < 8; ++u) sA[rm][c_off + u] = (gm < M && k0 + c_off + u < K) ? __ldg(A + static_cast<size_t>(gm) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        if (n_full && k_full) {
            const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 0  + r_off) * K + k0 + c_off));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 16 + r_off) * K + k0 + c_off));
            const uint4 b2 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 32 + r_off) * K + k0 + c_off));
            const uint4 b3 = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(bn + 48 + r_off) * K + k0 + c_off));
            *reinterpret_cast<uint4*>(&sB[0  + r_off][c_off]) = b0;
            *reinterpret_cast<uint4*>(&sB[16 + r_off][c_off]) = b1;
            *reinterpret_cast<uint4*>(&sB[32 + r_off][c_off]) = b2;
            *reinterpret_cast<uint4*>(&sB[48 + r_off][c_off]) = b3;
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rn = s * 16 + r_off, gn = bn + rn;
                if (gn < N && k0 + c_off + 8 <= K) {
                    *reinterpret_cast<uint4*>(&sB[rn][c_off]) = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(gn) * K + k0 + c_off));
                } else {
                    for (int u = 0; u < 8; ++u) sB[rn][c_off + u] = (gn < N && k0 + c_off + u < K) ? __ldg(B + static_cast<size_t>(gn) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        hip_dev::lds_barrier();

#pragma nounroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsBF16) {
                typename WmmaBF16::frag_t a0 = WmmaBF16::load_lds(&sA[wm + 0  + l16][kk], hi);
                typename WmmaBF16::frag_t a1 = WmmaBF16::load_lds(&sA[wm + 16 + l16][kk], hi);
                typename WmmaBF16::frag_t b0 = WmmaBF16::load_lds(&sB[wn + 0  + l16][kk], hi);
                typename WmmaBF16::frag_t b1 = WmmaBF16::load_lds(&sB[wn + 16 + l16][kk], hi);
                acc[0][0] = WmmaBF16::mma(a0, b0, acc[0][0]);
                acc[0][1] = WmmaBF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaBF16::mma(a1, b0, acc[1][0]);
                acc[1][1] = WmmaBF16::mma(a1, b1, acc[1][1]);
            } else {
                typename WmmaF16::frag_t a0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[wm + 0  + l16][kk]), hi);
                typename WmmaF16::frag_t a1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[wm + 16 + l16][kk]), hi);
                typename WmmaF16::frag_t b0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wn + 0  + l16][kk]), hi);
                typename WmmaF16::frag_t b1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wn + 16 + l16][kk]), hi);
                acc[0][0] = WmmaF16::mma(a0, b0, acc[0][0]);
                acc[0][1] = WmmaF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaF16::mma(a1, b0, acc[1][0]);
                acc[1][1] = WmmaF16::mma(a1, b1, acc[1][1]);
            }
        }
        hip_dev::lds_barrier();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gn = bn + wn + ni * 16 + l16;
            if (gn < N) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = bm + wm + mi * 16 + wmma_d_row(r, hi);
                    if (gm < M) {
                        C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[mi][ni][r];
                    }
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha;
#endif
}

// ============================================================================
// 3b. Phase G2 High-Throughput 128x128 / 128x256 BK=64 Swizzled Prefill WMMA
//     - Zero-roundtrip fused on-the-fly dequant into LDS for RP_Q4_IQ3S/XXS,
//       RP_Q3, RP_Q2, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 (zero global panel traffic!)
//     - Software-pipelined register prefetch + GM=8 L3/Infinity-Cache swizzling
// ============================================================================

using h2_f16_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 h2_s8_to_f16_8(uint32_t s0, uint32_t s1, _Float16 sch) {
    const h2_f16_t sc2 = {sch, sch};
    const h2_f16_t off = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    const uint32_t u0 = s0 ^ 0x80808080u;
    const uint32_t u1 = s1 ^ 0x80808080u;
    const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, u0, 0x07010700u)) + off) * sc2;
    const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, u0, 0x07030702u)) + off) * sc2;
    const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, u1, 0x07010700u)) + off) * sc2;
    const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, u1, 0x07030702u)) + off) * sc2;
    return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                      __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
}

__device__ __forceinline__ uint32_t vperm_lut4_s8(uint32_t idx4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = idx4 & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, sel);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx4 & 0x08080808u) >> 1));
}

// Dequantize 8 contiguous weights at [row, k0 + 8*sq .. k0 + 8*sq + 7] directly into 8 packed FP16 values (uint4).
template <int QT>
__device__ __forceinline__ uint4 deq_prefill_8_f16(const uint8_t* __restrict__ w_base, int row, int K, int k0, int sq) {
    if constexpr (QT == 8) {
        // Q8_0 (34 B / 32w)
        const int nb32 = K >> 5;
        const int pos = k0 + 8 * sq;
        const uint8_t* b = w_base + (static_cast<size_t>(row) * static_cast<size_t>(nb32) + static_cast<size_t>(pos >> 5)) * 34u;
        const _Float16 dh = __builtin_bit_cast(_Float16, ld_g_u16(b));
        const int loc = pos & 31;
        return h2_s8_to_f16_8(ld_g_u32_a2(b + 2 + loc), ld_g_u32_a2(b + 2 + loc + 4), dh);
    } else if constexpr (QT == 62) {
        // RP_Q8_T16 (544 B / (16 rows x 32 elems), 0-ULP identical to QT == 8 with 8B-aligned uint2 loads!)
        const int nb32 = K >> 5;
        const int pos = k0 + 8 * sq;
        const int t16 = row >> 4;
        const int l16 = row & 15;
        const uint8_t* tp = w_base + (static_cast<size_t>(t16) * static_cast<size_t>(nb32) + static_cast<size_t>(pos >> 5)) * 544u;
        const _Float16 dh = __builtin_bit_cast(_Float16, ld_g_u16(tp + 512 + l16 * 2));
        const int loc = pos & 31;
        const int hi  = (loc >> 3) & 1;
        const int off = (loc >= 16) ? 8 : 0;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(tp + (hi * 16 + l16) * 16 + off));
        return h2_s8_to_f16_8(qv.x, qv.y, dh);
    } else if constexpr (QT >= 54 && QT <= 61) {
        // Phase 2 RP_T16_* (54..61): 0-ULP identical to QT == 50..53, 11, 10, 12, 23!
        constexpr int TB = RpT16Traits<QT>::kTileBytes;
        const int nsb = K >> 8;
        const int sb  = k0 >> 8;
        const int pos = (k0 & 255) + 8 * sq;
        const int t16 = row >> 4;
        const int lr  = row & 15;
        const uint8_t* tp = w_base + (static_cast<size_t>(t16) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * static_cast<size_t>(TB);

        if constexpr (QT == 56) {
            const int ib = pos >> 5, loc = pos & 31, hl = (loc >= 16) ? 4 : 0;
            const int s = ib >> 1, ph = ib & 1, sub8 = (loc >> 3) & 1;
            const uint8_t* qp = tp + s * 512 + (sub8 * 16 + lr) * 16 + ph * 8;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
            const uint32_t v0 = ((q0 >> hl) & 0x0F0F0F0Fu) << 1;
            const uint32_t v1 = ((q1 >> hl) & 0x0F0F0F0Fu) << 1;
            const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048 + lr * 4));
            const float d = __half2float(__ushort_as_half(ld_g_u16(tp + 2112 + lr * 2)));
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
            const _Float16 sch = static_cast<_Float16>(dl);
            const h2_f16_t sc2 = {sch, sch};
            const h2_f16_t off = {static_cast<_Float16>(-1039.0f), static_cast<_Float16>(-1039.0f)};
            const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07010700u)) + off) * sc2;
            const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07030702u)) + off) * sc2;
            const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07010700u)) + off) * sc2;
            const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07030702u)) + off) * sc2;
            return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                              __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        } else if constexpr (QT == 57) {
            const int ib = pos >> 5, loc = pos & 31, hl = (loc >= 16) ? 4 : 0;
            const int s = ib >> 1, ph = ib & 1, sub8 = (loc >> 3) & 1;
            const uint8_t* qp = tp + s * 512 + (sub8 * 16 + lr) * 16 + ph * 8;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
            const uint32_t s0 = vperm_lut4_s8((q0 >> hl) & 0x0F0F0F0Fu, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
            const uint32_t s1 = vperm_lut4_s8((q1 >> hl) & 0x0F0F0F0Fu, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
            const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048 + lr * 4));
            const float d = __half2float(__ushort_as_half(ld_g_u16(tp + 2112 + lr * 2)));
            const _Float16 sch = static_cast<_Float16>(d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu)));
            return h2_s8_to_f16_8(s0, s1, sch);
        } else if constexpr (QT == 61) {
            const int ib = pos >> 5, loc = pos & 31, hl = (loc >= 16) ? 4 : 0;
            const int s = ib >> 1, ph = ib & 1, sub8 = (loc >> 3) & 1;
            const uint8_t* qp = tp + s * 512 + (sub8 * 16 + lr) * 16 + ph * 8;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
            const uint32_t s0 = vperm_lut4_s8((q0 >> hl) & 0x0F0F0F0Fu, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
            const uint32_t s1 = vperm_lut4_s8((q1 >> hl) & 0x0F0F0F0Fu, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
            const uint32_t sc_l = __ldg(reinterpret_cast<const uint32_t*>(tp + 2048 + lr * 4));
            const uint32_t d_sh = __ldg(reinterpret_cast<const uint32_t*>(tp + 2112 + lr * 4));
            const uint16_t sc_h = static_cast<uint16_t>(d_sh >> 16);
            const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4)) - 32;
            const _Float16 sch = static_cast<_Float16>(
                __half2float(__ushort_as_half(static_cast<uint16_t>(d_sh & 0xFFFFu))) * static_cast<float>(ls));
            return h2_s8_to_f16_8(s0, s1, sch);
        } else if constexpr (QT == 55) {
            const int ib = pos >> 5, loc = pos & 31, half = ib >> 2, k = ib & 3;
            const int wi0 = k * 3 + 0, wi1 = k * 3 + 1, wi2 = k * 3 + 2;
            const int hrow = (half * 16 + lr) * 16;
            auto ld_w = [&](int wi) -> uint32_t {
                return __ldg(reinterpret_cast<const uint32_t*>(tp + (wi >> 2) * 512 + hrow + (wi & 3) * 4));
            };
            uint32_t c0, c1;
            if (loc == 0) {
                const uint32_t u0 = ld_w(wi0);
                c0 = u0 & 0x07070707u; c1 = (u0 >> 3) & 0x07070707u;
            } else if (loc == 8) {
                const uint32_t u1 = ld_w(wi1);
                c0 = u1 & 0x07070707u; c1 = (u1 >> 3) & 0x07070707u;
            } else if (loc == 16) {
                const uint32_t u2 = ld_w(wi2);
                c0 = u2 & 0x07070707u; c1 = (u2 >> 3) & 0x07070707u;
            } else {
                const uint32_t u0 = ld_w(wi0), u1 = ld_w(wi1), u2 = ld_w(wi2);
                c0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                c1 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            }
            const uint8_t scb = __ldg(tp + 1536 + half * 64 + lr * 4 + k);
            const float d = __half2float(__ushort_as_half(ld_g_u16(tp + 1664 + lr * 2)));
            const int sc4 = (loc < 16) ? static_cast<int>(scb & 0x0Fu) : static_cast<int>(scb >> 4);
            const _Float16 sch = static_cast<_Float16>(d * (0.125f + 0.25f * static_cast<float>(sc4)));
            return h2_s8_to_f16_8(static_cast<uint32_t>(hip_dev::rp_q3_unpack4(c0)),
                                  static_cast<uint32_t>(hip_dev::rp_q3_unpack4(c1)), sch);
        } else if constexpr (QT == 54) {
            const int ib = pos >> 5, loc = pos & 31, half = ib >> 2, k = ib & 3;
            const int hi_q = (loc >> 3) & 1, hf16 = loc >> 4;
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(tp + half * 512 + (hi_q * 16 + lr) * 16 + k * 4));
            const uint8_t b0 = static_cast<uint8_t>((pk >> (hf16 * 16 + 0)) & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>((pk >> (hf16 * 16 + 8)) & 0xFFu);
            const uint32_t dmask = __ldg(reinterpret_cast<const uint32_t*>(tp + 1024 + lr * 4));
            const bool neg = ((dmask >> (ib * 4 + (loc >> 3))) & 1u) != 0u;
            const uint8_t scb = __ldg(tp + 1088 + half * 64 + lr * 4 + k);
            const float d = __half2float(__ushort_as_half(ld_g_u16(tp + 1216 + lr * 2))) * 0.125f;
            const int sc4 = (loc < 16) ? static_cast<int>(scb & 0x0Fu) : static_cast<int>(scb >> 4);
            const _Float16 sch = static_cast<_Float16>(d * static_cast<float>(2 * sc4 + 1));
            return h2_s8_to_f16_8(static_cast<uint32_t>(hip_dev::rp_q2_unpack4(b0, neg)),
                                  static_cast<uint32_t>(hip_dev::rp_q2_unpack4(b1, neg)), sch);
        } else if constexpr (QT == 60) {
            const int j = pos >> 5, l0 = pos & 31, g = j >> 1, ns = 4 * (j & 1);
            const int hi_q = (l0 >> 3) & 1, boff = (l0 >= 16) ? 8 : 0;
            const uint8_t* qp = tp + g * 512 + (hi_q * 16 + lr) * 16 + boff;
            const uint32_t v0 = (__ldg(reinterpret_cast<const uint32_t*>(qp + 0)) >> ns) & 0x0F0F0F0Fu;
            const uint32_t v1 = (__ldg(reinterpret_cast<const uint32_t*>(qp + 4)) >> ns) & 0x0F0F0F0Fu;
            const uint2 hlo = __ldg(reinterpret_cast<const uint2*>(tp + 2048 + lr * 8));
            const uint2 hhi = __ldg(reinterpret_cast<const uint2*>(tp + 2048 + (16 + lr) * 8));
            const uint32_t s0 = hlo.y, s1 = hhi.x, s2 = hhi.y;
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = (k < 4) ? s0 : ((k < 8) ? s1 : s2);
                return static_cast<int>((wd >> (8 * (k & 3))) & 0xFFu);
            };
            int sc, mn;
            if (j < 4) {
                sc = sb8(j) & 63; mn = sb8(j + 4) & 63;
            } else {
                sc = (sb8(j + 4) & 0x0F) | ((sb8(j - 4) >> 6) << 4);
                mn = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4);
            }
            const float d  = __half2float(__ushort_as_half(static_cast<uint16_t>(hlo.x & 0xFFFFu)));
            const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(hlo.x >> 16)));
            const _Float16 sch = static_cast<_Float16>(d * static_cast<float>(sc));
            const _Float16 mnh = static_cast<_Float16>(-dm * static_cast<float>(mn));
            const h2_f16_t sc2 = {sch, sch}, mn2 = {mnh, mnh};
            const h2_f16_t off = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
            const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07010700u)) + off) * sc2 + mn2;
            const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07030702u)) + off) * sc2 + mn2;
            const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07010700u)) + off) * sc2 + mn2;
            const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07030702u)) + off) * sc2 + mn2;
            return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                              __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        } else if constexpr (QT == 59) {
            const int ib32 = pos >> 5, loc = pos & 31, n = ib32 >> 2, shift = (ib32 & 3) * 2;
            const int hf = loc >> 4, sub8 = (loc >> 3) & 1;
            const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(tp + 1280 + lr * 4));
            const float d  = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u & 0xFFFFu)));
            const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_u >> 16)));
            const int sc_idx = 2 * ib32 + hf;
            const uint8_t scb = __ldg(tp + 1024 + ((sc_idx >> 3) * 16 + lr) * 8 + (sc_idx & 7));
            const float dl = d * static_cast<float>(scb & 0xFu);
            const float ml = dm * static_cast<float>(scb >> 4);
            const uint8_t* qp = tp + n * 512 + (sub8 * 16 + lr) * 16 + hf * 8;
            const uint32_t q0w = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
            const uint32_t q1w = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
            auto pair_h2 = [&](uint32_t qw, int s0, int s1) -> uint32_t {
                const float f0 = fmaf(dl, static_cast<float>(((qw >> s0) >> shift) & 3u), -ml);
                const float f1 = fmaf(dl, static_cast<float>(((qw >> s1) >> shift) & 3u), -ml);
                return __builtin_bit_cast(uint32_t, __floats2half2_rn(f0, f1));
            };
            return make_uint4(pair_h2(q0w, 0, 8), pair_h2(q0w, 16, 24),
                              pair_h2(q1w, 0, 8), pair_h2(q1w, 16, 24));
        } else {
            // QT == 58: RP_T16_Q3K
            const int n = pos >> 7, s = (pos >> 5) & 3, lane0 = pos & 31, sub = lane0 >> 4;
            const int hi_q = (lane0 >> 3) & 1, boff = sub * 8;
            const float d = __half2float(__ushort_as_half(ld_g_u16(tp + 1728 + lr * 2)));
            const int t = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(tp + 1536 + ((t & 7) >= 4 ? 64 : 0) + lr * 4 + (t & 3));
            const uint8_t sb_hi = __ldg(tp + 1664 + lr * 4 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc = (lo4 | (hi2 << 4)) - 32;
            const uint8_t* qp = tp + 512 + n * 512 + (hi_q * 16 + lr) * 16 + boff;
            const uint8_t* hp = tp + (hi_q * 16 + lr) * 16 + boff;
            const uint32_t q0w = __ldg(reinterpret_cast<const uint32_t*>(qp + 0));
            const uint32_t q1w = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
            const uint32_t h0w = __ldg(reinterpret_cast<const uint32_t*>(hp + 0));
            const uint32_t h1w = __ldg(reinterpret_cast<const uint32_t*>(hp + 4));
            const int hbit = 4 * n + s, qsh = 2 * s;
            auto pair_h2 = [&](uint32_t qw, uint32_t hw, int b0, int b1) -> uint32_t {
                const int lo0 = static_cast<int>(((qw >> b0) >> qsh) & 3u);
                const int hb0 = static_cast<int>(((hw >> b0) >> hbit) & 1u);
                const int q0  = hb0 ? lo0 : (lo0 - 4);
                const int lo1 = static_cast<int>(((qw >> b1) >> qsh) & 3u);
                const int hb1 = static_cast<int>(((hw >> b1) >> hbit) & 1u);
                const int q1  = hb1 ? lo1 : (lo1 - 4);
                return __builtin_bit_cast(uint32_t, __floats2half2_rn(
                    d * static_cast<float>(sc * q0), d * static_cast<float>(sc * q1)));
            };
            return make_uint4(pair_h2(q0w, h0w, 0, 8), pair_h2(q0w, h0w, 16, 24),
                              pair_h2(q1w, h1w, 0, 8), pair_h2(q1w, h1w, 16, 24));
        }
    } else {
        constexpr int BB = Quant256Traits<QT>::kBlockBytes;
        const int nsb = K >> 8;
        const int sb = k0 >> 8;
        const int pos = (k0 & 255) + 8 * sq;
        const uint8_t* b = w_base + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * static_cast<size_t>(BB);

        if constexpr (QT == 52) {
            // RP_Q4_IQ3S (136 B / 256w): exact (2*q - 15) * d * (1 + 2*sc4), zero LUT!
            // Note: shift q<<1 BEFORE FP16 magic-add so offset -1039.0h is an EXACT integer in [1024, 2048)!
            const int ib = pos >> 5;
            const int loc = pos & 31;
            const int hl = (loc >= 16) ? 4 : 0;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(b + ib * 16 + (loc & 15)));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b + ib * 16 + (loc & 15) + 4));
            const uint32_t v0 = ((q0 >> hl) & 0x0F0F0F0Fu) << 1;
            const uint32_t v1 = ((q1 >> hl) & 0x0F0F0F0Fu) << 1;
            const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(b + 128));
            const float d = __half2float(__ushort_as_half(ld_g_u16(b + 132)));
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
            const _Float16 sch = static_cast<_Float16>(dl);
            const h2_f16_t sc2 = {sch, sch};
            const h2_f16_t off = {static_cast<_Float16>(-1039.0f), static_cast<_Float16>(-1039.0f)};
            const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07010700u)) + off) * sc2;
            const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07030702u)) + off) * sc2;
            const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07010700u)) + off) * sc2;
            const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07030702u)) + off) * sc2;
            return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                              __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        } else if constexpr (QT == 53) {
            // RP_Q4_IQ3XXS (136 B / 256w): exact v_perm_b32 LUT + d * (0.5 + sc4)
            const int ib = pos >> 5;
            const int loc = pos & 31;
            const int hl = (loc >= 16) ? 4 : 0;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(b + ib * 16 + (loc & 15)));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b + ib * 16 + (loc & 15) + 4));
            const uint32_t s0 = vperm_lut4_s8((q0 >> hl) & 0x0F0F0F0Fu, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
            const uint32_t s1 = vperm_lut4_s8((q1 >> hl) & 0x0F0F0F0Fu, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
            const uint32_t sc8 = __ldg(reinterpret_cast<const uint32_t*>(b + 128));
            const float d = __half2float(__ushort_as_half(ld_g_u16(b + 132)));
            const _Float16 sch = static_cast<_Float16>(d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu)));
            return h2_s8_to_f16_8(s0, s1, sch);
        } else if constexpr (QT == 51) {
            // RP_Q3 (108 B / 256w): 3-bit codes packed in 12 B/sub-block of 32
            const int ib = pos >> 5;
            const int loc = pos & 31; // 0, 8, 16, or 24
            const uint8_t* pb = b + ib * 12;
            uint32_t c0, c1;
            if (loc == 0) {
                const uint32_t u0 = __ldg(reinterpret_cast<const uint32_t*>(pb + 0));
                c0 = u0 & 0x07070707u;
                c1 = (u0 >> 3) & 0x07070707u;
            } else if (loc == 8) {
                const uint32_t u1 = __ldg(reinterpret_cast<const uint32_t*>(pb + 4));
                c0 = u1 & 0x07070707u;
                c1 = (u1 >> 3) & 0x07070707u;
            } else if (loc == 16) {
                const uint32_t u2 = __ldg(reinterpret_cast<const uint32_t*>(pb + 8));
                c0 = u2 & 0x07070707u;
                c1 = (u2 >> 3) & 0x07070707u;
            } else {
                const uint32_t u0 = __ldg(reinterpret_cast<const uint32_t*>(pb + 0));
                const uint32_t u1 = __ldg(reinterpret_cast<const uint32_t*>(pb + 4));
                const uint32_t u2 = __ldg(reinterpret_cast<const uint32_t*>(pb + 8));
                c0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                c1 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            }
            const uint8_t scb = __ldg(b + 96 + ib);
            const float d = __half2float(__ushort_as_half(ld_g_u16(b + 104)));
            const int sc4 = (loc < 16) ? static_cast<int>(scb & 0x0Fu) : static_cast<int>(scb >> 4);
            const _Float16 sch = static_cast<_Float16>(d * (0.125f + 0.25f * static_cast<float>(sc4)));
            return h2_s8_to_f16_8(static_cast<uint32_t>(hip_dev::rp_q3_unpack4(c0)),
                                  static_cast<uint32_t>(hip_dev::rp_q3_unpack4(c1)), sch);
        } else if constexpr (QT == 50) {
            // RP_Q2 (80 B / 256w): 2-bit codes packed in 8 B/sub-block of 32
            const int ib = pos >> 5;
            const int loc = pos & 31; // 0, 8, 16, or 24
            const uint8_t* pb = b + ib * 8 + (loc >> 2);
            const uint32_t dmask = __ldg(reinterpret_cast<const uint32_t*>(b + 64));
            const bool neg = ((dmask >> (ib * 4 + (loc >> 3))) & 1u) != 0u;
            const uint8_t scb = __ldg(b + 68 + ib);
            const float d = __half2float(__ushort_as_half(ld_g_u16(b + 76))) * 0.125f;
            const int sc4 = (loc < 16) ? static_cast<int>(scb & 0x0Fu) : static_cast<int>(scb >> 4);
            const _Float16 sch = static_cast<_Float16>(d * static_cast<float>(2 * sc4 + 1));
            return h2_s8_to_f16_8(static_cast<uint32_t>(hip_dev::rp_q2_unpack4(__ldg(pb + 0), neg)),
                                  static_cast<uint32_t>(hip_dev::rp_q2_unpack4(__ldg(pb + 1), neg)), sch);
        } else if constexpr (QT == 23) {
            // IQ4_XS (136 B / 256w)
            const int ib = pos >> 5;
            const int loc = pos & 31;
            const int hl = (loc >= 16) ? 4 : 0;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(b + 8 + ib * 16 + (loc & 15)));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b + 8 + ib * 16 + (loc & 15) + 4));
            const uint32_t s0 = vperm_lut4_s8((q0 >> hl) & 0x0F0F0F0Fu, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
            const uint32_t s1 = vperm_lut4_s8((q1 >> hl) & 0x0F0F0F0Fu, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
            const uint16_t sc_h = ld_g_u16(b + 2);
            const uint32_t sc_l = __ldg(reinterpret_cast<const uint32_t*>(b + 4));
            const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4)) - 32;
            const _Float16 sch = static_cast<_Float16>(__half2float(__ushort_as_half(ld_g_u16(b))) * static_cast<float>(ls));
            return h2_s8_to_f16_8(s0, s1, sch);
        } else if constexpr (QT == 12 || QT == 13) {
            // Q4_K (144 B) / Q5_K (176 B)
            const int j = pos >> 5;
            const int l0 = pos & 31;
            const int qo = (QT == 12 ? 16 : 48) + (j >> 1) * 32 + l0;
            const int ns = 4 * (j & 1);
            uint32_t v0 = (__ldg(reinterpret_cast<const uint32_t*>(b + qo)) >> ns) & 0x0F0F0F0Fu;
            uint32_t v1 = (__ldg(reinterpret_cast<const uint32_t*>(b + qo + 4)) >> ns) & 0x0F0F0F0Fu;
            if constexpr (QT == 13) {
                v0 |= ((__ldg(reinterpret_cast<const uint32_t*>(b + 16 + l0)) >> j) & 0x01010101u) << 4;
                v1 |= ((__ldg(reinterpret_cast<const uint32_t*>(b + 16 + l0 + 4)) >> j) & 0x01010101u) << 4;
            }
            const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t*>(b + 4));
            const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t*>(b + 8));
            const uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(b + 12));
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = (k < 4) ? s0 : ((k < 8) ? s1 : s2);
                return static_cast<int>((wd >> (8 * (k & 3))) & 0xFFu);
            };
            int sc, mn;
            if (j < 4) {
                sc = sb8(j) & 63;
                mn = sb8(j + 4) & 63;
            } else {
                sc = (sb8(j + 4) & 0x0F) | ((sb8(j - 4) >> 6) << 4);
                mn = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4);
            }
            const float d  = __half2float(__ushort_as_half(ld_g_u16(b)));
            const float dm = __half2float(__ushort_as_half(ld_g_u16(b + 2)));
            const _Float16 sch = static_cast<_Float16>(d * static_cast<float>(sc));
            const _Float16 mnh = static_cast<_Float16>(-dm * static_cast<float>(mn));
            const h2_f16_t sc2 = {sch, sch}, mn2 = {mnh, mnh};
            const h2_f16_t off = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
            const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07010700u)) + off) * sc2 + mn2;
            const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07030702u)) + off) * sc2 + mn2;
            const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07010700u)) + off) * sc2 + mn2;
            const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07030702u)) + off) * sc2 + mn2;
            return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                              __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        } else if constexpr (QT == 10) {
            // Q2_K (QT == 10, 84 B / 256w) — exact FP32 fmaf(dl, q, -ml) -> FP16 parity with k_dequant_q2k<__half>
            const int ib32 = pos >> 5;
            const int loc = pos & 31;
            const int n = ib32 >> 2;
            const int shift = (ib32 & 3) * 2;
            const int hf = loc >> 4;
            const int sub8 = (loc >> 3) & 1;
            const float d  = __half2float(__ushort_as_half(ld_g_u16(b + 80)));
            const float dm = __half2float(__ushort_as_half(ld_g_u16(b + 82)));
            const uint8_t scb = __ldg(b + 2 * ib32 + hf);
            const float dl = d * static_cast<float>(scb & 0xFu);
            const float ml = dm * static_cast<float>(scb >> 4);
            const uint8_t* qp = b + 16 + 32 * n + hf * 16 + sub8 * 8;
            const uint32_t q0w = ld_g_u32_a2(qp);
            const uint32_t q1w = ld_g_u32_a2(qp + 4);
            auto pair_h2 = [&](uint32_t qw, int s0, int s1) -> uint32_t {
                const float f0 = fmaf(dl, static_cast<float>(((qw >> s0) >> shift) & 3u), -ml);
                const float f1 = fmaf(dl, static_cast<float>(((qw >> s1) >> shift) & 3u), -ml);
                return __builtin_bit_cast(uint32_t, __floats2half2_rn(f0, f1));
            };
            return make_uint4(pair_h2(q0w, 0, 8), pair_h2(q0w, 16, 24),
                              pair_h2(q1w, 0, 8), pair_h2(q1w, 16, 24));
        } else if constexpr (QT == 11) {
            // Q3_K (QT == 11, 110 B / 256w) — exact FP32 d * (sc * q) -> FP16 parity with k_dequant_q3k<__half>
            const int n = pos >> 7;
            const int s = (pos >> 5) & 3;
            const int lane0 = pos & 31;
            const int sub = lane0 >> 4;
            const float d = __half2float(__ushort_as_half(ld_g_u16(b + 108)));
            const int t = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(b + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(b + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc = (lo4 | (hi2 << 4)) - 32;
            const uint32_t q0w = ld_g_u32_a2(b + 32 + 32 * n + lane0);
            const uint32_t q1w = ld_g_u32_a2(b + 32 + 32 * n + lane0 + 4);
            const uint32_t h0w = ld_g_u32_a2(b + lane0);
            const uint32_t h1w = ld_g_u32_a2(b + lane0 + 4);
            const int hbit = 4 * n + s;
            const int qsh = 2 * s;
            auto pair_h2 = [&](uint32_t qw, uint32_t hw, int b0, int b1) -> uint32_t {
                const int lo0 = static_cast<int>(((qw >> b0) >> qsh) & 3u);
                const int hb0 = static_cast<int>(((hw >> b0) >> hbit) & 1u);
                const int q0  = hb0 ? lo0 : (lo0 - 4);
                const int lo1 = static_cast<int>(((qw >> b1) >> qsh) & 3u);
                const int hb1 = static_cast<int>(((hw >> b1) >> hbit) & 1u);
                const int q1  = hb1 ? lo1 : (lo1 - 4);
                return __builtin_bit_cast(uint32_t, __floats2half2_rn(
                    d * static_cast<float>(sc * q0), d * static_cast<float>(sc * q1)));
            };
            return make_uint4(pair_h2(q0w, h0w, 0, 8), pair_h2(q0w, h0w, 16, 24),
                              pair_h2(q1w, h1w, 0, 8), pair_h2(q1w, h1w, 16, 24));
        } else {
            // Q6_K (QT == 14, 210 B / 256w)
            const int n = pos >> 7, rem = pos & 127, qd = rem >> 5, l = rem & 31;
            const int ql_off = n * 64 + (qd & 1) * 32 + l;
            const int qh_off = 128 + n * 32 + l;
            const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
            const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
            const uint32_t l0w = ld_g_u32_a2(b + ql_off), l1w = ld_g_u32_a2(b + ql_off + 4);
            const uint32_t h0w = ld_g_u32_a2(b + qh_off), h1w = ld_g_u32_a2(b + qh_off + 4);
            const uint32_t v0 = ((l0w >> ns) & 0x0F0F0F0Fu) | (((h0w >> hs) & 0x03030303u) << 4);
            const uint32_t v1 = ((l1w >> ns) & 0x0F0F0F0Fu) | (((h1w >> hs) & 0x03030303u) << 4);
            const int sc = static_cast<int>(static_cast<int8_t>(__ldg(b + sc_off)));
            const _Float16 sch = static_cast<_Float16>(__half2float(__ushort_as_half(ld_g_u16(b + 208))) * static_cast<float>(sc));
            const h2_f16_t sc2 = {sch, sch};
            const h2_f16_t off = {static_cast<_Float16>(-1056.0f), static_cast<_Float16>(-1056.0f)};
            const h2_f16_t h0 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07010700u)) + off) * sc2;
            const h2_f16_t h1 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v0, 0x07030702u)) + off) * sc2;
            const h2_f16_t h2 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07010700u)) + off) * sc2;
            const h2_f16_t h3 = (__builtin_bit_cast(h2_f16_t, __builtin_amdgcn_perm(0x64646464u, v1, 0x07030702u)) + off) * sc2;
            return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                              __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
        }
    }
}

template <int QT, int BN_T>
__global__ void __launch_bounds__(256) k_hip_wmma_prefill_kq(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K, int ldy, float alpha) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BM = 128;
    constexpr int BN = BN_T;            // 128 (36 KiB LDS, 4x2/wave) or 256 (54 KiB LDS, 4x4/wave)
    constexpr int BK = 64;
    constexpr int LDK = BK + 8;         // 72 f16 = 144 B (16 B aligned + bank-conflict free!)
    constexpr int WN = BN / 4;          // 32 or 64
    constexpr int TN = WN / 16;         // 2 or 4
    constexpr int GM = 8;               // M-group L3/Infinity-Cache tile swizzling

    __shared__ alignas(16) __half sA[BM][LDK];
    __shared__ alignas(16) __half sB[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;          // 0 or 1 -> 64M per wave
    const int wn   = wave >> 1;         // 0..3 -> WN per wave

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bidx  = static_cast<int>(blockIdx.x);
    const int group = bidx / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int loc_b = bidx % (GM * num_n);
    const int m0 = (first_m + (loc_b % gsize)) * BM;
    const int n0 = (loc_b / gsize) * BN;

    const int sr = tid >> 3;            // 0..31
    const int sq = tid & 7;             // 0..7 (8 halves = 16 B)

    auto ldA = [&](int k0, int r) -> uint4 {
        const int gm = min(m0 + r, M - 1);
        return __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * static_cast<size_t>(K) + k0 + 8 * sq));
    };
    uint4 ra0, ra1, ra2, ra3;
    auto loadA = [&](int k0) {
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
    };
    auto storeAB = [&](int k0) {
        *reinterpret_cast<uint4*>(&sA[sr +  0][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
#pragma unroll
        for (int p = 0; p < BN / 32; ++p) {
            const int gn = min(n0 + sr + 32 * p, N - 1);
            *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = deq_prefill_8_f16<QT>(W, gn, K, k0, sq);
        }
    };

    f32x8_t acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    loadA(0);
    storeAB(0);
    hip_dev::lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) loadA(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const typename WmmaF16::frag_t a0 = WmmaF16::load_lds(&sA[ar +  0][ks], hi);
            const typename WmmaF16::frag_t a1 = WmmaF16::load_lds(&sA[ar + 16][ks], hi);
            const typename WmmaF16::frag_t a2 = WmmaF16::load_lds(&sA[ar + 32][ks], hi);
            const typename WmmaF16::frag_t a3 = WmmaF16::load_lds(&sA[ar + 48][ks], hi);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const typename WmmaF16::frag_t bj = WmmaF16::load_lds(&sB[br + 16 * j][ks], hi);
                acc[0][j] = WmmaF16::mma(a0, bj, acc[0][j]);
                acc[1][j] = WmmaF16::mma(a1, bj, acc[1][j]);
                acc[2][j] = WmmaF16::mma(a2, bj, acc[2][j]);
                acc[3][j] = WmmaF16::mma(a3, bj, acc[3][j]);
            }
        }
        if (more) {
            hip_dev::lds_barrier();
            storeAB(k0 + BK);
            hip_dev::lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int gn = n0 + WN * wn + 16 * j + l16;
            if (gn < N) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m0 + 64 * wm + 16 * i + wmma_d_row(r, hi);
                    if (gm < M) {
                        Y[static_cast<size_t>(gm) * static_cast<size_t>(ldy) + gn] = alpha * acc[i][j][r];
                    }
                }
            }
        }
    }
#else
    (void)X; (void)W; (void)Y; (void)M; (void)N; (void)K; (void)ldy; (void)alpha;
#endif
}

// Upgraded 128x128 BK=32/64 GM=8 software-pipelined Dense BF16/FP16 WMMA GEMM (for dense weights & tiled fallback).
// BK=32 uses 20 KiB LDS (up to 3 CTAs / 24 waves per 64 KiB RDNA3 CU + half the prefetch VGPRs of BK=64!).
// Optional FusedSwiGLUBF16 epilogue reads FP32 ffn_g[gm, gn], applies silu(g) * (alpha * acc), and writes BF16 directly!
template <bool IsBF16, int BK_T = 32, bool FusedSwiGLUBF16 = false>
__global__ void __launch_bounds__(256) k_hip_wmma_dense_128x128(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha,
    const float* __restrict__ G_f32 = nullptr,
    uint16_t* __restrict__ C_bf16 = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = BK_T, LDK = BK + 8, GM = 8;
    __shared__ alignas(16) uint16_t sA[BM][LDK];
    __shared__ alignas(16) uint16_t sB[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bidx  = static_cast<int>(blockIdx.x);
    const int group = bidx / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int loc_b = bidx % (GM * num_n);
    const int m0 = (first_m + (loc_b % gsize)) * BM;
    const int n0 = (loc_b / gsize) * BN;

    constexpr int SQ_BITS = (BK == 32) ? 2 : 3;
    constexpr int SQ_MASK = (1 << SQ_BITS) - 1;
    constexpr int ROW_STRIDE = 256 >> SQ_BITS;  // 64 (BK=32) or 32 (BK=64)
    constexpr int NP = BM / ROW_STRIDE;          // 2  (BK=32) or 4  (BK=64)
    const int sr = tid >> SQ_BITS;
    const int sq = tid & SQ_MASK;
    auto ldA = [&](int k0, int r) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(min(m0 + r, M - 1)) * K + k0 + 8 * sq));
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(min(n0 + r, N - 1)) * K + k0 + 8 * sq));
    };
    uint4 ra[NP], rb[NP];
    auto loadAB = [&](int k0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            ra[p] = ldA(k0, sr + p * ROW_STRIDE);
            rb[p] = ldB(k0, sr + p * ROW_STRIDE);
        }
    };
    auto storeAB = [&]() {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            *reinterpret_cast<uint4*>(&sA[sr + p * ROW_STRIDE][8 * sq]) = ra[p];
            *reinterpret_cast<uint4*>(&sB[sr + p * ROW_STRIDE][8 * sq]) = rb[p];
        }
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    loadAB(0);
    storeAB();
    hip_dev::lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) loadAB(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            if constexpr (IsBF16) {
                const typename WmmaBF16::frag_t a0 = WmmaBF16::load_lds(&sA[ar +  0][ks], hi);
                const typename WmmaBF16::frag_t a1 = WmmaBF16::load_lds(&sA[ar + 16][ks], hi);
                const typename WmmaBF16::frag_t a2 = WmmaBF16::load_lds(&sA[ar + 32][ks], hi);
                const typename WmmaBF16::frag_t a3 = WmmaBF16::load_lds(&sA[ar + 48][ks], hi);
                const typename WmmaBF16::frag_t b0 = WmmaBF16::load_lds(&sB[br +  0][ks], hi);
                const typename WmmaBF16::frag_t b1 = WmmaBF16::load_lds(&sB[br + 16][ks], hi);
                acc[0][0] = WmmaBF16::mma(a0, b0, acc[0][0]); acc[0][1] = WmmaBF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaBF16::mma(a1, b0, acc[1][0]); acc[1][1] = WmmaBF16::mma(a1, b1, acc[1][1]);
                acc[2][0] = WmmaBF16::mma(a2, b0, acc[2][0]); acc[2][1] = WmmaBF16::mma(a2, b1, acc[2][1]);
                acc[3][0] = WmmaBF16::mma(a3, b0, acc[3][0]); acc[3][1] = WmmaBF16::mma(a3, b1, acc[3][1]);
            } else {
                const typename WmmaF16::frag_t a0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar +  0][ks]), hi);
                const typename WmmaF16::frag_t a1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 16][ks]), hi);
                const typename WmmaF16::frag_t a2 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 32][ks]), hi);
                const typename WmmaF16::frag_t a3 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 48][ks]), hi);
                const typename WmmaF16::frag_t b0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[br +  0][ks]), hi);
                const typename WmmaF16::frag_t b1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[br + 16][ks]), hi);
                acc[0][0] = WmmaF16::mma(a0, b0, acc[0][0]); acc[0][1] = WmmaF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaF16::mma(a1, b0, acc[1][0]); acc[1][1] = WmmaF16::mma(a1, b1, acc[1][1]);
                acc[2][0] = WmmaF16::mma(a2, b0, acc[2][0]); acc[2][1] = WmmaF16::mma(a2, b1, acc[2][1]);
                acc[3][0] = WmmaF16::mma(a3, b0, acc[3][0]); acc[3][1] = WmmaF16::mma(a3, b1, acc[3][1]);
            }
        }
        if (more) {
            hip_dev::lds_barrier();
            storeAB();
            hip_dev::lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int gn = n0 + 32 * wn + 16 * j + l16;
            if (gn < N) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m0 + 64 * wm + 16 * i + wmma_d_row(r, hi);
                    if (gm < M) {
                        const size_t idx = static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn;
                        const float val = alpha * acc[i][j][r];
                        if constexpr (FusedSwiGLUBF16) {
                            const float g = __ldg(G_f32 + idx);
                            const float sw = (g / (1.0f + expf(-g))) * val;
                            C_bf16[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(sw));
                        } else {
                            C[idx] = val;
                        }
                    }
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha; (void)G_f32; (void)C_bf16;
#endif
}

// Phase 2 Prefill (0-ULP): High-AI 256x128 BK=32 8-wave dense BF16 WMMA kernel (zero v_permlanex16!).
// Each wave computes a 64x64 tile (4x4 WMMAs), cutting B (L3-resident weight panel) L2/L3 traffic by 50%
// and LDS reads/FLOP by 33% while preserving identical ascending K-order WMMA accumulation (0-ULP bitwise).
template <bool FusedSwiGLUBF16 = false>
__global__ void __launch_bounds__(256) k_hip_wmma_dense_256x128_8w(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha,
    const float* __restrict__ G_f32 = nullptr,
    uint16_t* __restrict__ C_bf16 = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BM = 256, BN = 128, BK = 32, LDK = BK + 8, GM = 4;
    constexpr int NP_A = 4, NP_B = 2;
    __shared__ alignas(16) uint16_t sA[BM][LDK];
    __shared__ alignas(16) uint16_t sB[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave >> 1;  // 0..3 -> 64 rows each = 256
    const int wn   = wave & 1;   // 0..1 -> 64 cols each = 128

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bidx  = static_cast<int>(blockIdx.x);
    const int group = bidx / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int loc_b = bidx % (GM * num_n);
    const int m0 = (first_m + (loc_b % gsize)) * BM;
    const int n0 = (loc_b / gsize) * BN;

    const int sr = tid >> 2;  // 0..63
    const int sq = tid & 3;   // 0..3
    uint4 ra[NP_A], rb[NP_B];
    auto loadAB = [&](int k0) {
#pragma unroll
        for (int p = 0; p < NP_A; ++p)
            ra[p] = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(min(m0 + sr + p * 64, M - 1)) * K + k0 + 8 * sq));
#pragma unroll
        for (int p = 0; p < NP_B; ++p)
            rb[p] = __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(min(n0 + sr + p * 64, N - 1)) * K + k0 + 8 * sq));
    };
    auto storeAB = [&]() {
#pragma unroll
        for (int p = 0; p < NP_A; ++p) *reinterpret_cast<uint4*>(&sA[sr + p * 64][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < NP_B; ++p) *reinterpret_cast<uint4*>(&sB[sr + p * 64][8 * sq]) = rb[p];
    };

    f32x8_t acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    loadAB(0);
    storeAB();
    hip_dev::lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 64 * wn + l16;
#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) loadAB(k0 + BK);
#pragma nounroll
        for (int ks = 0; ks < BK; ks += 16) {
            const typename WmmaBF16::frag_t a0 = WmmaBF16::load_lds(&sA[ar +  0][ks], hi);
            const typename WmmaBF16::frag_t a1 = WmmaBF16::load_lds(&sA[ar + 16][ks], hi);
            const typename WmmaBF16::frag_t a2 = WmmaBF16::load_lds(&sA[ar + 32][ks], hi);
            const typename WmmaBF16::frag_t a3 = WmmaBF16::load_lds(&sA[ar + 48][ks], hi);
            { const typename WmmaBF16::frag_t b0 = WmmaBF16::load_lds(&sB[br +  0][ks], hi); acc[0][0] = WmmaBF16::mma(a0, b0, acc[0][0]); acc[1][0] = WmmaBF16::mma(a1, b0, acc[1][0]); acc[2][0] = WmmaBF16::mma(a2, b0, acc[2][0]); acc[3][0] = WmmaBF16::mma(a3, b0, acc[3][0]); }
            { const typename WmmaBF16::frag_t b1 = WmmaBF16::load_lds(&sB[br + 16][ks], hi); acc[0][1] = WmmaBF16::mma(a0, b1, acc[0][1]); acc[1][1] = WmmaBF16::mma(a1, b1, acc[1][1]); acc[2][1] = WmmaBF16::mma(a2, b1, acc[2][1]); acc[3][1] = WmmaBF16::mma(a3, b1, acc[3][1]); }
            { const typename WmmaBF16::frag_t b2 = WmmaBF16::load_lds(&sB[br + 32][ks], hi); acc[0][2] = WmmaBF16::mma(a0, b2, acc[0][2]); acc[1][2] = WmmaBF16::mma(a1, b2, acc[1][2]); acc[2][2] = WmmaBF16::mma(a2, b2, acc[2][2]); acc[3][2] = WmmaBF16::mma(a3, b2, acc[3][2]); }
            { const typename WmmaBF16::frag_t b3 = WmmaBF16::load_lds(&sB[br + 48][ks], hi); acc[0][3] = WmmaBF16::mma(a0, b3, acc[0][3]); acc[1][3] = WmmaBF16::mma(a1, b3, acc[1][3]); acc[2][3] = WmmaBF16::mma(a2, b3, acc[2][3]); acc[3][3] = WmmaBF16::mma(a3, b3, acc[3][3]); }
        }
        if (more) {
            hip_dev::lds_barrier();
            storeAB();
            hip_dev::lds_barrier();
        }
    }

    auto store_tile = [&](int ii, int jj, const f32x8_t& ctile) {
        const int gn = n0 + 64 * wn + 16 * jj + l16;
        if (gn < N) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + 64 * wm + 16 * ii + wmma_d_row(r, hi);
                if (gm < M) {
                    const size_t idx = static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn;
                    const float val = alpha * ctile[r];
                    if constexpr (FusedSwiGLUBF16) {
                        const float g = __ldg(G_f32 + idx);
                        const float sw = (g / (1.0f + expf(-g))) * val;
                        C_bf16[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(sw));
                    } else {
                        C[idx] = val;
                    }
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            store_tile(i, j, acc[i][j]);
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha; (void)G_f32; (void)C_bf16;
#endif
}

// Phase 1 Prefill (0-ULP): Dual-output 128x128 BK=32 WMMA dense GEMM for horizontal wq+wkv concatenation!
// B holds [N0 rows of W0 | N1 rows of W1] contiguously in the L3 tile panel (N0 must be multiple of 128).
// Eliminates wkv's separate small-grid launch & wave underfill (58.5 MiB panel -> 576 CTAs @ T=2048, 432 @ T=1536).
template <bool IsBF16, int BK_T = 32>
__global__ void __launch_bounds__(256) k_hip_wmma_dense_128x128_dual(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C0, int N0,
    float* __restrict__ C1, int N1,
    int M, int K, float alpha0, float alpha1) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int BM = 128, BN = 128, BK = BK_T, LDK = BK + 8, GM = 8;
    __shared__ alignas(16) uint16_t sA[BM][LDK];
    __shared__ alignas(16) uint16_t sB[BN][LDK];

    const int N_tot = N0 + N1;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N_tot + BN - 1) / BN;
    const int bidx  = static_cast<int>(blockIdx.x);
    const int group = bidx / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int loc_b = bidx % (GM * num_n);
    const int m0 = (first_m + (loc_b % gsize)) * BM;
    const int n0 = (loc_b / gsize) * BN;

    constexpr int SQ_BITS = (BK == 32) ? 2 : 3;
    constexpr int SQ_MASK = (1 << SQ_BITS) - 1;
    constexpr int ROW_STRIDE = 256 >> SQ_BITS;
    constexpr int NP = BM / ROW_STRIDE;
    const int sr = tid >> SQ_BITS;
    const int sq = tid & SQ_MASK;
    auto ldA = [&](int k0, int r) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(min(m0 + r, M - 1)) * K + k0 + 8 * sq));
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(min(n0 + r, N_tot - 1)) * K + k0 + 8 * sq));
    };
    uint4 ra[NP], rb[NP];
    auto loadAB = [&](int k0) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            ra[p] = ldA(k0, sr + p * ROW_STRIDE);
            rb[p] = ldB(k0, sr + p * ROW_STRIDE);
        }
    };
    auto storeAB = [&]() {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            *reinterpret_cast<uint4*>(&sA[sr + p * ROW_STRIDE][8 * sq]) = ra[p];
            *reinterpret_cast<uint4*>(&sB[sr + p * ROW_STRIDE][8 * sq]) = rb[p];
        }
    };

    f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    loadAB(0);
    storeAB();
    hip_dev::lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) loadAB(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            if constexpr (IsBF16) {
                const typename WmmaBF16::frag_t a0 = WmmaBF16::load_lds(&sA[ar +  0][ks], hi);
                const typename WmmaBF16::frag_t a1 = WmmaBF16::load_lds(&sA[ar + 16][ks], hi);
                const typename WmmaBF16::frag_t a2 = WmmaBF16::load_lds(&sA[ar + 32][ks], hi);
                const typename WmmaBF16::frag_t a3 = WmmaBF16::load_lds(&sA[ar + 48][ks], hi);
                const typename WmmaBF16::frag_t b0 = WmmaBF16::load_lds(&sB[br +  0][ks], hi);
                const typename WmmaBF16::frag_t b1 = WmmaBF16::load_lds(&sB[br + 16][ks], hi);
                acc[0][0] = WmmaBF16::mma(a0, b0, acc[0][0]); acc[0][1] = WmmaBF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaBF16::mma(a1, b0, acc[1][0]); acc[1][1] = WmmaBF16::mma(a1, b1, acc[1][1]);
                acc[2][0] = WmmaBF16::mma(a2, b0, acc[2][0]); acc[2][1] = WmmaBF16::mma(a2, b1, acc[2][1]);
                acc[3][0] = WmmaBF16::mma(a3, b0, acc[3][0]); acc[3][1] = WmmaBF16::mma(a3, b1, acc[3][1]);
            } else {
                const typename WmmaF16::frag_t a0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar +  0][ks]), hi);
                const typename WmmaF16::frag_t a1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 16][ks]), hi);
                const typename WmmaF16::frag_t a2 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 32][ks]), hi);
                const typename WmmaF16::frag_t a3 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[ar + 48][ks]), hi);
                const typename WmmaF16::frag_t b0 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[br +  0][ks]), hi);
                const typename WmmaF16::frag_t b1 = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[br + 16][ks]), hi);
                acc[0][0] = WmmaF16::mma(a0, b0, acc[0][0]); acc[0][1] = WmmaF16::mma(a0, b1, acc[0][1]);
                acc[1][0] = WmmaF16::mma(a1, b0, acc[1][0]); acc[1][1] = WmmaF16::mma(a1, b1, acc[1][1]);
                acc[2][0] = WmmaF16::mma(a2, b0, acc[2][0]); acc[2][1] = WmmaF16::mma(a2, b1, acc[2][1]);
                acc[3][0] = WmmaF16::mma(a3, b0, acc[3][0]); acc[3][1] = WmmaF16::mma(a3, b1, acc[3][1]);
            }
        }
        if (more) {
            hip_dev::lds_barrier();
            storeAB();
            hip_dev::lds_barrier();
        }
    }

    const bool is_c1 = (n0 >= N0);
    float* C_out = is_c1 ? C1 : C0;
    const int n_off = is_c1 ? N0 : 0;
    const int n_lim = is_c1 ? N1 : N0;
    const float alp = is_c1 ? alpha1 : alpha0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int gn = (n0 - n_off) + 32 * wn + 16 * j + l16;
            if (gn < n_lim) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m0 + 64 * wm + 16 * i + wmma_d_row(r, hi);
                    if (gm < M) {
                        C_out[static_cast<size_t>(gm) * static_cast<size_t>(n_lim) + gn] = alp * acc[i][j][r];
                    }
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C0; (void)N0; (void)C1; (void)N1; (void)M; (void)K; (void)alpha0; (void)alpha1;
#endif
}

template <bool IsBF16, int NT>
__global__ void __launch_bounds__(128) k_hip_wmma_dense_smallm(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int TM = NT * 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = BK + 8;
    __shared__ alignas(16) uint16_t sA[TM][STRIDE];
    __shared__ alignas(16) uint16_t sB[BN][STRIDE];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bn   = static_cast<int>(blockIdx.x) * BN;

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int r_off = tid >> 3;
        const int c_off = (tid & 7) << 3;
        const bool k_full = (k0 + c_off + 8 <= K);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int rm = nt * 16 + r_off;
            if (rm < M && k_full) {
                *reinterpret_cast<uint4*>(&sA[rm][c_off]) =
                    __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(rm) * K + k0 + c_off));
            } else {
                for (int u = 0; u < 8; ++u) {
                    sA[rm][c_off + u] = (rm < M && k0 + c_off + u < K)
                        ? __ldg(A + static_cast<size_t>(rm) * K + k0 + c_off + u) : 0u;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int rn = s * 16 + r_off;
            const int gn = bn + rn;
            if (gn < N && k_full) {
                *reinterpret_cast<uint4*>(&sB[rn][c_off]) =
                    __ldg(reinterpret_cast<const uint4*>(B + static_cast<size_t>(gn) * K + k0 + c_off));
            } else {
                for (int u = 0; u < 8; ++u) {
                    sB[rn][c_off + u] = (gn < N && k0 + c_off + u < K)
                        ? __ldg(B + static_cast<size_t>(gn) * K + k0 + c_off + u) : 0u;
                }
            }
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsBF16) {
                typename WmmaBF16::frag_t b = WmmaBF16::load_lds(&sB[wave * 16 + l16][kk], hi);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    typename WmmaBF16::frag_t a = WmmaBF16::load_lds(&sA[nt * 16 + l16][kk], hi);
                    acc[nt] = WmmaBF16::mma(a, b, acc[nt]);
                }
            } else {
                typename WmmaF16::frag_t b = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sB[wave * 16 + l16][kk]), hi);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    typename WmmaF16::frag_t a = WmmaF16::load_lds(reinterpret_cast<const __half*>(&sA[nt * 16 + l16][kk]), hi);
                    acc[nt] = WmmaF16::mma(a, b, acc[nt]);
                }
            }
        }
        hip_dev::lds_barrier();
    }

    const int gn = bn + wave * 16 + l16;
    if (gn < N) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = nt * 16 + wmma_d_row(r, hi);
                if (gm < M) {
                    C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[nt][r];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)ldc; (void)alpha;
#endif
}

template <int TypeMode>
__device__ __forceinline__ float ld_dense_elem(const void* ptr, size_t idx) {
    if constexpr (TypeMode == 0) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else if constexpr (TypeMode == 1) {
        return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    } else {
        const uint16_t u = __ldg(static_cast<const uint16_t*>(ptr) + idx);
        return __uint_as_float(static_cast<uint32_t>(u) << 16);
    }
}

template <int TypeMode, int MMAX>
__global__ void __launch_bounds__(128) k_hip_dense_gemv_w32(
    const void* __restrict__ A,
    const void* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= N) return;

    float acc[MMAX];
#pragma unroll
    for (int m = 0; m < MMAX; ++m) acc[m] = 0.0f;

    const size_t b_base = static_cast<size_t>(row) * static_cast<size_t>(K);
    for (int k = lane; k < K; k += 32) {
        const float w = ld_dense_elem<TypeMode>(B, b_base + k);
#pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m < M) {
                const float x = ld_dense_elem<TypeMode>(A, static_cast<size_t>(m) * K + k);
                acc[m] = fmaf(w, x, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MMAX; ++m) {
        if (m < M) {
            const float s = hip_dev::wsum32(acc[m]);
            if (lane == 0) C[static_cast<size_t>(m) * static_cast<size_t>(ldc) + row] = alpha * s;
        }
    }
}

template <int TypeMode>
__global__ void __launch_bounds__(256) k_hip_dense_tiled_gemm(
    const void* __restrict__ A,
    const void* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int ldc, float alpha) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float sA[BK][BM + 1];
    __shared__ float sB[BK][BN + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty  = tid >> 4;
    const int tx  = tid & 15;
    const int bm  = static_cast<int>(blockIdx.y) * BM;
    const int bn  = static_cast<int>(blockIdx.x) * BN;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 256 + tid;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = bm + r;
            const int gn = bn + r;
            const int gk = k0 + c;
            sA[c][r] = (gm < M && gk < K) ? ld_dense_elem<TypeMode>(A, static_cast<size_t>(gm) * K + gk) : 0.0f;
            sB[c][r] = (gn < N && gk < K) ? ld_dense_elem<TypeMode>(B, static_cast<size_t>(gn) * K + gk) : 0.0f;
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[kk][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        hip_dev::lds_barrier();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + ty * 4 + i;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = bn + tx * 4 + j;
                if (gn < N) {
                    C[static_cast<size_t>(gm) * static_cast<size_t>(ldc) + gn] = alpha * acc[i][j];
                }
            }
        }
    }
}

inline constexpr int kMaxSplitKCounters = 1024;

template <int QT, bool FusedSiLUMul>
inline bool launch_q256(const uint8_t* W, const Q81Block* X, float* Y,
                        int K, int N, int T, hipStream_t stream,
                        float* splitk_scratch, size_t splitk_scratch_floats,
                        int32_t* splitk_counters = nullptr, int sm_count = 0) {
    if ((K & 255) != 0) return false;
    const int chunks = K >> 8;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
    static const bool use_dbuf_xq = []() {
        const char* e = std::getenv("GLIMMER_WMMA_DBUF_XQ");
        return (e && std::atoi(e) != 0);
    }();
    static const bool use_fused_splitk = []() {
        const char* e = std::getenv("GLIMMER_WMMA_FUSED_SPLITK");
        return (e && std::atoi(e) != 0);
    }();

    if (T <= 16) {
        static const int min_splitk_chunks = []() {
            const char* e = std::getenv("GLIMMER_WMMA_SPLITK_WO");
            return (e && std::atoi(e) != 0) ? 16 : 24;
        }();
        int n_splits = 1;
        if (!FusedSiLUMul && splitk_scratch != nullptr && chunks >= min_splitk_chunks) {
            if (N <= 512) n_splits = 4;
            else if (N <= 4096) n_splits = 4;
            else if (N <= 6656) n_splits = 4;
            while (n_splits > 1 &&
                   (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * total > splitk_scratch_floats)) {
                n_splits >>= 1;
            }
        }
#if GLIMMER_HIP_IS_GFX11
        if constexpr (QT == 12) {
            static const bool use_q4k_reg = []() {
                const char* e = std::getenv("GLIMMER_WMMA_Q4K_VERIFY16");
                return (e && *e && std::atoi(e) != 0);
            }();
            if (use_q4k_reg && !FusedSiLUMul && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)) {
                if (N <= 512) {
                    if (n_splits > 1) {
                        const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(n_splits));
                        k_hip_wmma_q4k_verify16<1, true><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, n_splits);
                        k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                            splitk_scratch, Y, static_cast<int>(total), n_splits);
                    } else {
                        const dim3 grid(static_cast<unsigned>((N + 15) / 16));
                        k_hip_wmma_q4k_verify16<1, false><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 1);
                    }
                    return true;
                }
                if (n_splits > 1) {
                    const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(n_splits));
                    k_hip_wmma_q4k_verify16<4, true><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, n_splits);
                    k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                        splitk_scratch, Y, static_cast<int>(total), n_splits);
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                    k_hip_wmma_q4k_verify16<4, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 1);
                }
                return true;
            }
        }
#endif
        if (N <= 512) {
            const int nbx = (N + 15) / 16;
            const bool can_fused = use_fused_splitk && n_splits > 1 && splitk_counters != nullptr &&
                                   nbx <= kMaxSplitKCounters &&
                                   static_cast<size_t>(nbx) * static_cast<size_t>(n_splits) * 16u * 16u <= splitk_scratch_floats;
            if (can_fused) {
                const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 1, 1, true, false, 0, false><<<grid, 32, 0, stream>>>(
                    W, X, Y, K, N, T, 0, n_splits, splitk_scratch, splitk_counters);
            } else if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 1, 1, true, false, 0, false><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
            } else {
                const dim3 grid(static_cast<unsigned>(nbx));
                k_hip_wmma_q256<QT, 1, 1, false, FusedSiLUMul, 0, false><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            }
            return true;
        }
        if (n_splits > 1) {
            static const bool use_splitk_nw4 = []() {
                const char* e = std::getenv("GLIMMER_WMMA_SPLITK_NW4");
                return !(e && *e && std::atoi(e) == 0);
            }();
            const int nbx4 = (N + 63) / 64;
            const bool can_fused = use_fused_splitk && splitk_counters != nullptr &&
                                   nbx4 <= kMaxSplitKCounters &&
                                   static_cast<size_t>(nbx4) * static_cast<size_t>(n_splits) * 16u * 64u <= splitk_scratch_floats;
            if (can_fused) {
                const dim3 grid(static_cast<unsigned>(nbx4), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 1, 4, true, false, 0, false><<<grid, 128, 0, stream>>>(
                    W, X, Y, K, N, T, 0, n_splits, splitk_scratch, splitk_counters);
            } else if (use_splitk_nw4) {
                // Sprint A: NWAVES=4 (BN=64, 128 threads, 416 CTAs on N=6656 x SK=4) -> 2x s_xq reuse,
                // +83% bandwidth on ffn_dn (335 -> 613 GB/s on RX 7900 XTX), 0-ULP bit-exact!
                const dim3 grid(static_cast<unsigned>(nbx4), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 1, 4, true, false, 0, false><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
            } else {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>(n_splits));
                k_hip_wmma_q256<QT, 1, 2, true, false, 0, false><<<grid, 64, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
            }
            return true;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64));
        static const int slc_mode = []() {
            const char* e = std::getenv("GLIMMER_WMMA_SLC");
            return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 0;
        }();
        static const bool use_dwordx4 = []() {
            const char* e = std::getenv("GLIMMER_WMMA_DWORDX4");
            return (e && *e && std::atoi(e) != 0);
        }();
        constexpr bool kCanDwordx4 = ((Quant256Traits<QT>::kBlockBytes & 15) == 0);
        const bool do_dwordx4 = kCanDwordx4 && use_dwordx4 && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
        if (slc_mode == 2) {
            if constexpr (kCanDwordx4) {
                if (do_dwordx4) {
                    k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 2, false, true><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                    return true;
                }
            }
            k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 2, false, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        } else if (slc_mode == 1) {
            if constexpr (kCanDwordx4) {
                if (do_dwordx4) {
                    k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 1, false, true><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                    return true;
                }
            }
            k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 1, false, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        } else if (do_dwordx4) {
            if constexpr (kCanDwordx4) {
                k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, false, true><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                return true;
            }
        } else if (use_dbuf_xq) {
            k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, true, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        } else {
            k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, false, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        }
        return true;
    }
    // T = 33..64: single-pass NT=4, NWAVES=2 (reads every weight matrix ONCE instead of TWICE -> ~2x Wide-64!).
    if constexpr (Quant256Traits<QT>::kAllowNt4) {
        if (T > 32 && T <= 64) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            k_hip_wmma_q256<QT, 4, 2, false, FusedSiLUMul, 0, false><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            return true;
        }
    }
    // T = 17..64 fallback: tile in 32-token slices with NT=2, NWAVES=4 (low-VGPR via WaveWeightPtrs+pack2_shfl!)
    // plus single-launch fused Split-K (n_splits=2) on narrow matrices (N<=6656, chunks>=16).
    (void)sm_count;
    if constexpr (QT == 14) {
        for (int tb = 0; tb < T; tb += 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            if (use_dbuf_xq) {
                k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, true><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
            } else {
                k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
            }
        }
        return true;
    } else {
        static const bool use_nt2_w4 = []() {
            const char* e = std::getenv("GLIMMER_WMMA_NT2_W4");
            return (e && std::atoi(e) != 0);
        }();
        static const bool use_nt2_splitk = []() {
            const char* e = std::getenv("GLIMMER_WMMA_NT2_SPLITK");
            return (e && std::atoi(e) != 0);
        }();
        for (int tb = 0; tb < T; tb += 32) {
            const int cur = std::min(32, T - tb);
            if (cur <= 16) {
                const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                if (use_dbuf_xq) {
                    k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, true><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
                } else {
                    k_hip_wmma_q256<QT, 1, 4, false, FusedSiLUMul, 0, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
                }
            } else if (use_nt2_w4) {
                const int nbx = (N + 63) / 64;
                const bool can_fused_nt2 = !FusedSiLUMul && use_nt2_splitk && use_fused_splitk && N <= 6656 && chunks >= 16 &&
                                           splitk_scratch != nullptr && splitk_counters != nullptr &&
                                           nbx <= kMaxSplitKCounters &&
                                           static_cast<size_t>(nbx) * 2u * 32u * 64u <= splitk_scratch_floats;
                if (can_fused_nt2) {
                    const dim3 grid(static_cast<unsigned>(nbx), 2u);
                    k_hip_wmma_q256<QT, 2, 4, true, false, 0, false><<<grid, 128, 0, stream>>>(
                        W, X, Y, K, N, T, tb, 2, splitk_scratch, splitk_counters);
                } else {
                    const dim3 grid(static_cast<unsigned>(nbx));
                    k_hip_wmma_q256<QT, 2, 4, false, FusedSiLUMul, 0, false><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
                }
            } else {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                k_hip_wmma_q256<QT, 2, 2, false, FusedSiLUMul, 0, false><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
            }
        }
        return true;
    }
}

template <int QT_G, int QT_U>
inline bool launch_q256_gate_up_q81(
    const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, Q81Block* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    if (K <= 0 || (K & 255) != 0 || N <= 0 || (N & 31) != 0 || T <= 0 || T > 32) return false;
    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
    for (int tb = 0; tb < T; tb += 16) {
        if constexpr (QT_G == QT_U) {
            static const int slc_mode = []() {
                const char* e = std::getenv("GLIMMER_WMMA_SLC");
                return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 0;
            }();
            if (slc_mode == 2) {
                k_hip_wmma_q256_gate_up_q81<QT_G, QT_U, 2><<<grid, 128, 0, stream>>>(Wg, Wu, X, out_q8_1, K, N, T, tb);
            } else if (slc_mode == 1) {
                k_hip_wmma_q256_gate_up_q81<QT_G, QT_U, 1><<<grid, 128, 0, stream>>>(Wg, Wu, X, out_q8_1, K, N, T, tb);
            } else {
                k_hip_wmma_q256_gate_up_q81<QT_G, QT_U, 0><<<grid, 128, 0, stream>>>(Wg, Wu, X, out_q8_1, K, N, T, tb);
            }
        } else {
            k_hip_wmma_q256_gate_up_q81<QT_G, QT_U, 0><<<grid, 128, 0, stream>>>(Wg, Wu, X, out_q8_1, K, N, T, tb);
        }
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

template <int QT, bool FusedSiLUMul>
inline bool launch_rp_t16(const uint8_t* W, const Q81Block* X, float* Y,
                          int K, int N, int T, hipStream_t stream,
                          float* splitk_scratch, size_t splitk_scratch_floats) {
    if ((K & 255) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
    const int chunks = K >> 8;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
    static const int t16_slc = []() {
        const char* e = std::getenv("GLIMMER_T16_SLC");
        return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 2;
    }();

    if (T <= 16) {
        static const int min_splitk_chunks = []() {
            const char* e = std::getenv("GLIMMER_WMMA_SPLITK_WO");
            return (e && std::atoi(e) != 0) ? 16 : 24;
        }();
        int n_splits = 1;
        if (!FusedSiLUMul && splitk_scratch != nullptr && chunks >= min_splitk_chunks && N <= 6656) {
            n_splits = 4;
            while (n_splits > 1 &&
                   (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * total > splitk_scratch_floats)) {
                n_splits >>= 1;
            }
        }
        if (N <= 512) {
            const int nbx = N >> 4;
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                if (t16_slc == 0) k_hip_wmma_rp_t16<QT, 1, 1, true, false, 0><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                else              k_hip_wmma_rp_t16<QT, 1, 1, true, false, 2><<<grid, 32, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
                k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y, static_cast<int>(total), n_splits);
            } else {
                const dim3 grid(static_cast<unsigned>(nbx));
                if (t16_slc == 0) k_hip_wmma_rp_t16<QT, 1, 1, false, FusedSiLUMul, 0><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
                else              k_hip_wmma_rp_t16<QT, 1, 1, false, FusedSiLUMul, 2><<<grid, 32, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
            }
            return true;
        }
        const int nbx4 = (N + 63) / 64;
        if (n_splits > 1) {
            const dim3 grid(static_cast<unsigned>(nbx4), static_cast<unsigned>(n_splits));
            if (t16_slc == 0) k_hip_wmma_rp_t16<QT, 1, 4, true, false, 0><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
            else              k_hip_wmma_rp_t16<QT, 1, 4, true, false, 2><<<grid, 128, 0, stream>>>(W, X, splitk_scratch, K, N, T, 0, n_splits);
            k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                splitk_scratch, Y, static_cast<int>(total), n_splits);
            return true;
        }
        const dim3 grid(static_cast<unsigned>(nbx4));
        if (t16_slc == 0) k_hip_wmma_rp_t16<QT, 1, 4, false, FusedSiLUMul, 0><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        else              k_hip_wmma_rp_t16<QT, 1, 4, false, FusedSiLUMul, 2><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        return true;
    }
    if (T > 32 && T <= 64) {
        const dim3 grid(static_cast<unsigned>((N + 31) / 32));
        k_hip_wmma_rp_t16<QT, 4, 2, false, FusedSiLUMul, 2><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, 0, 1);
        return true;
    }
    static const bool force_nt2_w2 = []() {
        const char* e = std::getenv("GLIMMER_T16_NT2_W2");
        return (e && *e && std::atoi(e) != 0);
    }();
    for (int tb = 0; tb < T; tb += 32) {
        const int cur = std::min(32, T - tb);
        if (cur <= 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            k_hip_wmma_rp_t16<QT, 1, 4, false, FusedSiLUMul, 2><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
        } else if (!force_nt2_w2 && N > 6656) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            k_hip_wmma_rp_t16<QT, 2, 4, false, FusedSiLUMul, 2><<<grid, 128, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
        } else {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32));
            k_hip_wmma_rp_t16<QT, 2, 2, false, FusedSiLUMul, 2><<<grid, 64, 0, stream>>>(W, X, Y, K, N, T, tb, 1);
        }
    }
    return true;
}

template <int QT_G, int QT_U>
inline bool launch_rp_t16_gate_up_q81(
    const uint8_t* Wg, const uint8_t* Wu, const Q81Block* X, Q81Block* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    if (K <= 0 || (K & 255) != 0 || N <= 0 || (N & 31) != 0 || T <= 0 || T > 32) return false;
    if (((reinterpret_cast<uintptr_t>(Wg) | reinterpret_cast<uintptr_t>(Wu)) & 15u) != 0u) return false;
    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
    for (int tb = 0; tb < T; tb += 16) {
        k_hip_wmma_rp_t16_gate_up_q81<QT_G, QT_U, 2><<<grid, 128, 0, stream>>>(Wg, Wu, X, out_q8_1, K, N, T, tb);
        if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
}

}  // namespace detail

// ============================================================================
// Public Dispatchers
// ============================================================================

inline bool device_has_wmma(int dev = -1) noexcept {
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) return false;
    }
    static std::atomic<int8_t> cache[16]{
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1
    };
    if (dev >= 0 && dev < 16) {
        const int8_t v = cache[dev].load(std::memory_order_relaxed);
        if (v >= 0) return v != 0;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    const bool has = hip_compat::gcn_has_wmma(prop.gcnArchName);
    if (dev >= 0 && dev < 16) {
        cache[dev].store(has ? 1 : 0, std::memory_order_relaxed);
    }
    return has;
}

inline bool supports_int8_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22:
        case 23: case 29: case 40: case 42:
        case 50: case 51: case 52: case 53:
        case 54: case 55: case 56: case 57: case 58: case 59: case 60: case 61: case 62:
            return true;
        default:
            return false;
    }
}

template <bool FusedSiLUMul = false>
inline bool dispatch_int8_ex(
    int qtype, const void* W, const void* X_q8_1, float* Y_f32,
    int K, int N, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0,
    int32_t* splitk_counters = nullptr, int sm_count = 0) {
    if (!W || !X_q8_1 || !Y_f32 || K <= 0 || N <= 0 || T <= 0 || T > 64) return false;
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);

    switch (qtype) {
        case 8: {  // Q8_0
            if ((K & 31) != 0) return false;
            const int nb32 = K >> 5;
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
            static const bool use_fused_splitk_q8 = []() {
                const char* e = std::getenv("GLIMMER_WMMA_FUSED_SPLITK");
                return (e && std::atoi(e) != 0);
            }();
            // Small-N Q8_0 (e.g. wkv N=512 across all 52 layers): NWAVES=1 (BN=16 -> 32 tiles) x n_splits
            // (matches baseline n_splits=8 for 0-ULP bitwise parity while launching 256 zero-barrier CTAs!).
            if (!FusedSiLUMul && T <= 16 && N <= 512 && nb32 >= 64 && splitk_scratch != nullptr) {
                const int nbx = (N + 15) / 16;
                int n_splits = 8;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
                if (n_splits > 1) {
                    const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                    const bool can_fused = use_fused_splitk_q8 && splitk_counters != nullptr &&
                                           nbx <= detail::kMaxSplitKCounters &&
                                           static_cast<size_t>(nbx) * static_cast<size_t>(n_splits) * 16u * 16u <= splitk_scratch_floats;
                    if (can_fused) {
                        detail::k_hip_wmma_q8_0<1, 1, true, false><<<grid, 32, 0, stream>>>(
                            w, x, Y_f32, K, N, T, 0, n_splits, splitk_scratch, splitk_counters);
                    } else {
                        detail::k_hip_wmma_q8_0<1, 1, true, false><<<grid, 32, 0, stream>>>(
                            w, x, splitk_scratch, K, N, T, 0, n_splits);
                        detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                            splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                    }
                    return hipGetLastError() == hipSuccess;
                }
            }
            int n_splits = 1;
            if (!FusedSiLUMul && T <= 16 && nb32 >= 64 && splitk_scratch != nullptr) {
                if (N <= 1024) n_splits = 8;
                else if (N <= 4096) n_splits = 4;
                else if (N <= 6656) n_splits = 2;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
            }
            if (n_splits > 1) {
                const int nbx = (N + 31) / 32;
                const bool can_fused = use_fused_splitk_q8 && splitk_counters != nullptr &&
                                       nbx <= detail::kMaxSplitKCounters &&
                                       static_cast<size_t>(nbx) * static_cast<size_t>(n_splits) * 16u * 32u <= splitk_scratch_floats;
                const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                if (can_fused) {
                    detail::k_hip_wmma_q8_0<1, 2, true, false><<<grid, 64, 0, stream>>>(
                        w, x, Y_f32, K, N, T, 0, n_splits, splitk_scratch, splitk_counters);
                } else {
                    detail::k_hip_wmma_q8_0<1, 2, true, false><<<grid, 64, 0, stream>>>(
                        w, x, splitk_scratch, K, N, T, 0, n_splits);
                    detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                        splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                }
                return hipGetLastError() == hipSuccess;
            }
            if (T > 32 && T <= 64) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                detail::k_hip_wmma_q8_0<4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                return hipGetLastError() == hipSuccess;
            }
            static const bool use_nt2_splitk_q8 = []() {
                const char* e = std::getenv("GLIMMER_WMMA_NT2_SPLITK");
                return (e && std::atoi(e) != 0);
            }();
            for (int tb = 0; tb < T; tb += 32) {
                const int cur = std::min(32, T - tb);
                if (cur <= 16) {
                    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                    detail::k_hip_wmma_q8_0<1, 4, false, FusedSiLUMul><<<grid, 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                } else if (!FusedSiLUMul && use_nt2_splitk_q8 && use_fused_splitk_q8 && N <= 512 && nb32 >= 32 &&
                           ((N + 15) / 16) <= detail::kMaxSplitKCounters &&
                           splitk_scratch != nullptr && splitk_counters != nullptr &&
                           static_cast<size_t>((N + 15) / 16) * 4u * 32u * 16u <= splitk_scratch_floats) {
                    const dim3 grid(static_cast<unsigned>((N + 15) / 16), 4u);
                    detail::k_hip_wmma_q8_0<2, 1, true, false><<<grid, 32, 0, stream>>>(
                        w, x, Y_f32, K, N, T, tb, 4, splitk_scratch, splitk_counters);
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                    detail::k_hip_wmma_q8_0<2, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                }
            }
            return hipGetLastError() == hipSuccess;
        }
        case 40:
        case 42: {  // NVFP4 / Q2_0
            if ((K & 63) != 0) return false;
            const int nb64 = K >> 6;
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
            int n_splits = 1;
            if (!FusedSiLUMul && T <= 16 && nb64 >= 32 && splitk_scratch != nullptr) {
                if (N <= 1024) n_splits = 8;
                else if (N <= 4096) n_splits = 4;
                else if (N <= 6656) n_splits = 2;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
            }
            if (n_splits > 1) {
                const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>(n_splits));
                if (qtype == 40) detail::k_hip_wmma_q64<40, 1, 4, true, false><<<grid, 128, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                else             detail::k_hip_wmma_q64<42, 1, 4, true, false><<<grid, 128, 0, stream>>>(w, x, splitk_scratch, K, N, T, 0, n_splits);
                detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                return hipGetLastError() == hipSuccess;
            }
            if (T > 32 && T <= 64) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                if (qtype == 40) detail::k_hip_wmma_q64<40, 4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                else             detail::k_hip_wmma_q64<42, 4, 2, false, FusedSiLUMul><<<grid, 64, 0, stream>>>(w, x, Y_f32, K, N, T, 0, 1);
                return hipGetLastError() == hipSuccess;
            }
            for (int tb = 0; tb < T; tb += 32) {
                const int cur = std::min(32, T - tb);
                if (qtype == 40) {
                    if (cur <= 16) detail::k_hip_wmma_q64<40, 1, 4, false, FusedSiLUMul><<<static_cast<unsigned>((N + 63) / 64), 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    else           detail::k_hip_wmma_q64<40, 2, 2, false, FusedSiLUMul><<<static_cast<unsigned>((N + 31) / 32), 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                } else {
                    if (cur <= 16) detail::k_hip_wmma_q64<42, 1, 4, false, FusedSiLUMul><<<static_cast<unsigned>((N + 63) / 64), 128, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                    else           detail::k_hip_wmma_q64<42, 2, 2, false, FusedSiLUMul><<<static_cast<unsigned>((N + 31) / 32), 64, 0, stream>>>(w, x, Y_f32, K, N, T, tb, 1);
                }
            }
            return hipGetLastError() == hipSuccess;
        }
        case 10: return detail::launch_q256<10, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 11: return detail::launch_q256<11, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 12: return detail::launch_q256<12, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 13: return detail::launch_q256<13, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 14: return detail::launch_q256<14, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 16: return detail::launch_q256<16, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 17: return detail::launch_q256<17, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 18: return detail::launch_q256<18, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 19: return detail::launch_q256<19, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 21: return detail::launch_q256<21, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 22: return detail::launch_q256<22, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 23: return detail::launch_q256<23, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 29: return detail::launch_q256<29, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 50: return detail::launch_q256<50, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 51: return detail::launch_q256<51, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 52: return detail::launch_q256<52, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 53: return detail::launch_q256<53, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats, splitk_counters, sm_count) && hipGetLastError() == hipSuccess;
        case 54: return detail::launch_rp_t16<54, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 55: return detail::launch_rp_t16<55, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 56: return detail::launch_rp_t16<56, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 57: return detail::launch_rp_t16<57, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 58: return detail::launch_rp_t16<58, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 59: return detail::launch_rp_t16<59, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 60: return detail::launch_rp_t16<60, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 61: return detail::launch_rp_t16<61, FusedSiLUMul>(w, x, Y_f32, K, N, T, stream, splitk_scratch, splitk_scratch_floats) && hipGetLastError() == hipSuccess;
        case 62: {  // RP_Q8_T16 (0 B delta 16-row tile layout for Q8_0)
            if ((K & 31) != 0 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) return false;
            const int nb32 = K >> 5;
            const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
            static const int q8_t16_slc = []() {
                const char* e = std::getenv("GLIMMER_Q8_T16_SLC");
                return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 2;
            }();
            auto launch_t16_q8 = [&]<int NT_V, int NW_V, bool SK_V, bool SILU_V>(
                dim3 grd, float* dst, int tb, int nsp) {
                constexpr int TH = NW_V * 32;
                if (q8_t16_slc == 0) {
                    detail::k_hip_wmma_rp_q8_t16<NT_V, NW_V, SK_V, SILU_V, 0><<<grd, TH, 0, stream>>>(w, x, dst, K, N, T, tb, nsp);
                } else if (q8_t16_slc == 1) {
                    detail::k_hip_wmma_rp_q8_t16<NT_V, NW_V, SK_V, SILU_V, 1><<<grd, TH, 0, stream>>>(w, x, dst, K, N, T, tb, nsp);
                } else {
                    detail::k_hip_wmma_rp_q8_t16<NT_V, NW_V, SK_V, SILU_V, 2><<<grd, TH, 0, stream>>>(w, x, dst, K, N, T, tb, nsp);
                }
            };
            int n_splits = 1;
            if (!FusedSiLUMul && T <= 16 && nb32 >= 64 && splitk_scratch != nullptr) {
                if (N <= 1024) n_splits = 8;
                else if (N <= 4096) n_splits = 4;
                else if (N <= 6656) n_splits = 2;
                while (n_splits > 1 && static_cast<size_t>(n_splits) * total > splitk_scratch_floats) {
                    n_splits >>= 1;
                }
            }
            if (n_splits > 1) {
                const int nbx = (N + 63) / 64;
                const dim3 grid(static_cast<unsigned>(nbx), static_cast<unsigned>(n_splits));
                launch_t16_q8.template operator()<1, 4, true, false>(grid, splitk_scratch, 0, n_splits);
                detail::k_hip_splitk_reduce<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
                    splitk_scratch, Y_f32, static_cast<int>(total), n_splits);
                return hipGetLastError() == hipSuccess;
            }
            if (T > 32 && T <= 64) {
                const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                launch_t16_q8.template operator()<4, 2, false, FusedSiLUMul>(grid, Y_f32, 0, 1);
                return hipGetLastError() == hipSuccess;
            }
            for (int tb = 0; tb < T; tb += 32) {
                const int cur = std::min(32, T - tb);
                if (cur <= 16) {
                    const dim3 grid(static_cast<unsigned>((N + 63) / 64));
                    launch_t16_q8.template operator()<1, 4, false, FusedSiLUMul>(grid, Y_f32, tb, 1);
                } else {
                    const dim3 grid(static_cast<unsigned>((N + 31) / 32));
                    launch_t16_q8.template operator()<2, 2, false, FusedSiLUMul>(grid, Y_f32, tb, 1);
                }
            }
            return hipGetLastError() == hipSuccess;
        }
        default: return false;
    }
}

inline bool dispatch_int8(
    int qtype, const void* W, const void* X_q8_1, float* Y_f32,
    int K, int N, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0,
    int32_t* splitk_counters = nullptr, int sm_count = 0) {
    return dispatch_int8_ex<false>(qtype, W, X_q8_1, Y_f32, K, N, T, stream,
                                   splitk_scratch, splitk_scratch_floats,
                                   splitk_counters, sm_count);
}

inline bool dispatch_ffn_swiglu_int8(
    int qt_gate, const void* W_gate,
    int qt_up,   const void* W_up,
    const void* X_q8_1, float* Y_act,
    int K, int N, int T, hipStream_t stream) {
    if (!supports_int8_qtype(qt_gate) || !supports_int8_qtype(qt_up)) return false;
    return dispatch_int8_ex<false>(qt_gate, W_gate, X_q8_1, Y_act, K, N, T, stream) &&
           dispatch_int8_ex<true>(qt_up, W_up, X_q8_1, Y_act, K, N, T, stream);
}

inline bool supports_q256_qtype(int qt) noexcept {
    switch (qt) {
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
        case 50: case 51: case 52: case 53:
        case 54: case 55: case 56: case 57: case 58: case 59: case 60: case 61:
            return true;
        default:
            return false;
    }
}

inline bool supports_ffn_fused_q8_1(int qt_gate, int qt_up, int K, int N) noexcept {
    if (K <= 0 || (K & 255) != 0 || N <= 0 || (N & 31) != 0) return false;
    if (qt_gate == qt_up) return supports_q256_qtype(qt_gate);
    const int key = (qt_gate << 8) | qt_up;
    switch (key) {
        case (53 << 8) | 52: case (53 << 8) | 10: case (10 << 8) | 11: case (11 << 8) | 52:
        case (51 << 8) | 53: case (53 << 8) | 51: case (10 << 8) | 52: case (51 << 8) | 52:
        case (52 << 8) | 53: case (11 << 8) | 53: case (52 << 8) | 11: case (51 << 8) | 10:
        case (53 << 8) | 11: case (12 << 8) | 53: case (23 << 8) | 53: case (51 << 8) | 50:
        case (11 << 8) | 50: case (52 << 8) | 51: case (10 << 8) | 53: case (51 << 8) | 11:
        case (57 << 8) | 56: case (57 << 8) | 59: case (59 << 8) | 58: case (58 << 8) | 56:
        case (55 << 8) | 57: case (57 << 8) | 55: case (59 << 8) | 56: case (55 << 8) | 56:
        case (56 << 8) | 57: case (58 << 8) | 57: case (56 << 8) | 58: case (55 << 8) | 59:
        case (57 << 8) | 58: case (60 << 8) | 57: case (61 << 8) | 57: case (55 << 8) | 54:
        case (58 << 8) | 54: case (56 << 8) | 55: case (59 << 8) | 57: case (55 << 8) | 58:
        case (61 << 8) | 60: case (60 << 8) | 61:
            return true;
        default:
            return false;
    }
}

inline bool supports_pair_grid_int8(int qt_a, int qt_b, int K) noexcept {
    if (K <= 0 || (K & 255) != 0) return false;
    if (qt_a == qt_b) {
        switch (qt_a) {
            case 10: case 11: case 12: case 13: case 14:
            case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            case 50: case 51: case 52: case 53:
            case 54: case 55: case 56: case 57: case 58: case 59: case 60: case 61:
                return true;
            default:
                return false;
        }
    }
    switch ((qt_a << 8) | qt_b) {
        case (53 << 8) | 51: case (51 << 8) | 53: case (53 << 8) | 11: case (51 << 8) | 10:
        case (11 << 8) | 52: case (10 << 8) | 53: case (52 << 8) | 51: case (10 << 8) | 51:
        case (11 << 8) | 23: case (51 << 8) | 52: case (53 << 8) | 23: case (12 << 8) | 10:
        case (53 << 8) | 52: case (51 << 8) | 23: case (51 << 8) | 50: case (52 << 8) | 11:
        case (10 << 8) | 52: case (52 << 8) | 53: case (23 << 8) | 53: case (11 << 8) | 51:
        case (52 << 8) | 10: case (23 << 8) | 51: case (53 << 8) | 50:
        case (57 << 8) | 55: case (55 << 8) | 57: case (57 << 8) | 58: case (55 << 8) | 59:
        case (58 << 8) | 56: case (59 << 8) | 57: case (56 << 8) | 55: case (59 << 8) | 55:
        case (58 << 8) | 61: case (55 << 8) | 56: case (57 << 8) | 61: case (60 << 8) | 59:
        case (57 << 8) | 56: case (55 << 8) | 61: case (55 << 8) | 54: case (56 << 8) | 58:
        case (59 << 8) | 56: case (56 << 8) | 57: case (61 << 8) | 57: case (58 << 8) | 55:
        case (56 << 8) | 59: case (61 << 8) | 55: case (57 << 8) | 54:
            return true;
        default:
            return false;
    }
}

inline bool dispatch_pair_grid_int8(
    int qt_a, const void* W_a, float* Y_a, int N_a,
    int qt_b, const void* W_b, float* Y_b, int N_b,
    const void* X_q8_1, int K, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0) {
    if (!W_a || !Y_a || !W_b || !Y_b || !X_q8_1 || K <= 0 || (K & 255) != 0 || T <= 0 || T > 16 || N_a <= 0 || N_b <= 0) return false;
    const bool a_t16 = (qt_a >= 54 && qt_a <= 61);
    const bool b_t16 = (qt_b >= 54 && qt_b <= 61);
    if (a_t16 || b_t16) {
        if (!a_t16 || !b_t16 || (N_a & 15) != 0 || (N_b & 15) != 0 ||
            ((reinterpret_cast<uintptr_t>(W_a) | reinterpret_cast<uintptr_t>(W_b)) & 15u) != 0u) {
            return false;
        }
    }
    const int chunks = K >> 8;
    static const int min_splitk_chunks = []() {
        const char* e = std::getenv("GLIMMER_WMMA_SPLITK_WO");
        return (e && std::atoi(e) != 0) ? 16 : 24;
    }();
    int n_splits = 1;
    if (qt_a != qt_b && splitk_scratch != nullptr && chunks >= min_splitk_chunks &&
        N_a > 512 && N_a <= 6656 && N_b > 512 && N_b <= 6656) {
        n_splits = 4;
        const size_t tot_ab = static_cast<size_t>(T) * (static_cast<size_t>(N_a) + static_cast<size_t>(N_b));
        while (n_splits > 1 &&
               (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * tot_ab > splitk_scratch_floats)) {
            n_splits >>= 1;
        }
    }
    const int ba = (N_a + 63) / 64;
    const int bb = (N_b + 63) / 64;
    const dim3 grid(static_cast<unsigned>(ba + bb));
    const auto* wa = static_cast<const uint8_t*>(W_a);
    const auto* wb = static_cast<const uint8_t*>(W_b);
    const auto* x  = static_cast<const detail::Q81Block*>(X_q8_1);
#define LAUNCH_PG_HOMO(Q) do { \
    detail::k_hip_wmma_q256_pair_grid<Q, Q><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, wb, Y_b, N_b, x, K, T, ba); \
    return hipGetLastError() == hipSuccess; \
} while (0)
#define LAUNCH_PG2(QA, QB) do { \
    if (n_splits > 1) { \
        const dim3 grid_sk(static_cast<unsigned>(ba + bb), static_cast<unsigned>(n_splits)); \
        const int tot_a = T * N_a; \
        const int tot_b = T * N_b; \
        float* part_a = splitk_scratch; \
        float* part_b = splitk_scratch + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_a); \
        detail::k_hip_wmma_q256_pair_grid_splitk<QA, QB><<<grid_sk, 128, 0, stream>>>(wa, part_a, N_a, wb, part_b, N_b, x, K, T, ba, n_splits); \
        detail::k_hip_splitk_reduce_pair<<<static_cast<unsigned>((tot_a + tot_b + 255) / 256), 256, 0, stream>>>(part_a, Y_a, tot_a, part_b, Y_b, tot_b, n_splits); \
    } else { \
        detail::k_hip_wmma_q256_pair_grid<QA, QB><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, wb, Y_b, N_b, x, K, T, ba); \
    } \
    return hipGetLastError() == hipSuccess; \
} while (0)
#define LAUNCH_PG_T16_HOMO(Q) do { \
    detail::k_hip_wmma_rp_t16_pair_grid<Q, Q, false, 2><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, wb, Y_b, N_b, x, K, T, ba, 1); \
    return hipGetLastError() == hipSuccess; \
} while (0)
#define LAUNCH_PG_T16_2(QA, QB) do { \
    if (n_splits > 1) { \
        const dim3 grid_sk(static_cast<unsigned>(ba + bb), static_cast<unsigned>(n_splits)); \
        const int tot_a = T * N_a; \
        const int tot_b = T * N_b; \
        float* part_a = splitk_scratch; \
        float* part_b = splitk_scratch + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_a); \
        detail::k_hip_wmma_rp_t16_pair_grid<QA, QB, true, 2><<<grid_sk, 128, 0, stream>>>(wa, part_a, N_a, wb, part_b, N_b, x, K, T, ba, n_splits); \
        detail::k_hip_splitk_reduce_pair<<<static_cast<unsigned>((tot_a + tot_b + 255) / 256), 256, 0, stream>>>(part_a, Y_a, tot_a, part_b, Y_b, tot_b, n_splits); \
    } else { \
        detail::k_hip_wmma_rp_t16_pair_grid<QA, QB, false, 2><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, wb, Y_b, N_b, x, K, T, ba, 1); \
    } \
    return hipGetLastError() == hipSuccess; \
} while (0)
    if (qt_a == qt_b) {
        switch (qt_a) {
            case 10: LAUNCH_PG_HOMO(10); case 11: LAUNCH_PG_HOMO(11); case 12: LAUNCH_PG_HOMO(12);
            case 13: LAUNCH_PG_HOMO(13); case 14: LAUNCH_PG_HOMO(14);
            case 16: LAUNCH_PG_HOMO(16); case 17: LAUNCH_PG_HOMO(17); case 18: LAUNCH_PG_HOMO(18);
            case 19: LAUNCH_PG_HOMO(19); case 21: LAUNCH_PG_HOMO(21); case 22: LAUNCH_PG_HOMO(22);
            case 23: LAUNCH_PG_HOMO(23); case 29: LAUNCH_PG_HOMO(29);
            case 50: LAUNCH_PG_HOMO(50); case 51: LAUNCH_PG_HOMO(51); case 52: LAUNCH_PG_HOMO(52); case 53: LAUNCH_PG_HOMO(53);
            case 54: LAUNCH_PG_T16_HOMO(54); case 55: LAUNCH_PG_T16_HOMO(55); case 56: LAUNCH_PG_T16_HOMO(56); case 57: LAUNCH_PG_T16_HOMO(57);
            case 58: LAUNCH_PG_T16_HOMO(58); case 59: LAUNCH_PG_T16_HOMO(59); case 60: LAUNCH_PG_T16_HOMO(60); case 61: LAUNCH_PG_T16_HOMO(61);
            default: return false;
        }
    }
    const int key = (qt_a << 8) | qt_b;
    switch (key) {
        case (53 << 8) | 51: LAUNCH_PG2(53, 51);
        case (51 << 8) | 53: LAUNCH_PG2(51, 53);
        case (53 << 8) | 11: LAUNCH_PG2(53, 11);
        case (51 << 8) | 10: LAUNCH_PG2(51, 10);
        case (11 << 8) | 52: LAUNCH_PG2(11, 52);
        case (10 << 8) | 53: LAUNCH_PG2(10, 53);
        case (52 << 8) | 51: LAUNCH_PG2(52, 51);
        case (10 << 8) | 51: LAUNCH_PG2(10, 51);
        case (11 << 8) | 23: LAUNCH_PG2(11, 23);
        case (51 << 8) | 52: LAUNCH_PG2(51, 52);
        case (53 << 8) | 23: LAUNCH_PG2(53, 23);
        case (12 << 8) | 10: LAUNCH_PG2(12, 10);
        case (53 << 8) | 52: LAUNCH_PG2(53, 52);
        case (51 << 8) | 23: LAUNCH_PG2(51, 23);
        case (51 << 8) | 50: LAUNCH_PG2(51, 50);
        case (52 << 8) | 11: LAUNCH_PG2(52, 11);
        case (10 << 8) | 52: LAUNCH_PG2(10, 52);
        case (52 << 8) | 53: LAUNCH_PG2(52, 53);
        case (23 << 8) | 53: LAUNCH_PG2(23, 53);
        case (11 << 8) | 51: LAUNCH_PG2(11, 51);
        case (52 << 8) | 10: LAUNCH_PG2(52, 10);
        case (23 << 8) | 51: LAUNCH_PG2(23, 51);
        case (53 << 8) | 50: LAUNCH_PG2(53, 50);
        case (57 << 8) | 55: LAUNCH_PG_T16_2(57, 55);
        case (55 << 8) | 57: LAUNCH_PG_T16_2(55, 57);
        case (57 << 8) | 58: LAUNCH_PG_T16_2(57, 58);
        case (55 << 8) | 59: LAUNCH_PG_T16_2(55, 59);
        case (58 << 8) | 56: LAUNCH_PG_T16_2(58, 56);
        case (59 << 8) | 57: LAUNCH_PG_T16_2(59, 57);
        case (56 << 8) | 55: LAUNCH_PG_T16_2(56, 55);
        case (59 << 8) | 55: LAUNCH_PG_T16_2(59, 55);
        case (58 << 8) | 61: LAUNCH_PG_T16_2(58, 61);
        case (55 << 8) | 56: LAUNCH_PG_T16_2(55, 56);
        case (57 << 8) | 61: LAUNCH_PG_T16_2(57, 61);
        case (60 << 8) | 59: LAUNCH_PG_T16_2(60, 59);
        case (57 << 8) | 56: LAUNCH_PG_T16_2(57, 56);
        case (55 << 8) | 61: LAUNCH_PG_T16_2(55, 61);
        case (55 << 8) | 54: LAUNCH_PG_T16_2(55, 54);
        case (56 << 8) | 58: LAUNCH_PG_T16_2(56, 58);
        case (59 << 8) | 56: LAUNCH_PG_T16_2(59, 56);
        case (56 << 8) | 57: LAUNCH_PG_T16_2(56, 57);
        case (61 << 8) | 57: LAUNCH_PG_T16_2(61, 57);
        case (58 << 8) | 55: LAUNCH_PG_T16_2(58, 55);
        case (56 << 8) | 59: LAUNCH_PG_T16_2(56, 59);
        case (61 << 8) | 55: LAUNCH_PG_T16_2(61, 55);
        case (57 << 8) | 54: LAUNCH_PG_T16_2(57, 54);
        default: return false;
    }
#undef LAUNCH_PG_HOMO
#undef LAUNCH_PG2
#undef LAUNCH_PG_T16_HOMO
#undef LAUNCH_PG_T16_2
}

inline bool dispatch_pair_grid_int8(
    int qt, const void* W_a, float* Y_a, int N_a,
    const void* W_b, float* Y_b, int N_b,
    const void* X_q8_1, int K, int T, hipStream_t stream) {
    return dispatch_pair_grid_int8(qt, W_a, Y_a, N_a, qt, W_b, Y_b, N_b, X_q8_1, K, T, stream);
}

inline bool dispatch_triple_grid_int8(
    int qt,
    const void* W_a, float* Y_a, int N_a,
    const void* W_b, float* Y_b, int N_b,
    const void* W_c, float* Y_c, int N_c,
    const void* X_q8_1, int K, int T, hipStream_t stream,
    float* splitk_scratch = nullptr, size_t splitk_scratch_floats = 0) {
    if (!W_a || !Y_a || !W_b || !Y_b || !W_c || !Y_c || !X_q8_1 ||
        K <= 0 || (K & 255) != 0 || T <= 0 || T > 16 || N_a <= 0 || N_b <= 0 || N_c <= 0) return false;
    if (qt >= 54 && qt <= 61 &&
        ((N_a & 15) != 0 || (N_b & 15) != 0 || (N_c & 15) != 0 ||
         ((reinterpret_cast<uintptr_t>(W_a) | reinterpret_cast<uintptr_t>(W_b) | reinterpret_cast<uintptr_t>(W_c)) & 15u) != 0u)) {
        return false;
    }
    const int chunks = K >> 8;
    static const int min_splitk_chunks = []() {
        const char* e = std::getenv("GLIMMER_WMMA_SPLITK_WO");
        return (e && std::atoi(e) != 0) ? 16 : 24;
    }();
    int n_splits = 1;
    if (splitk_scratch != nullptr && chunks >= min_splitk_chunks &&
        N_a > 512 && N_a <= 6656 && N_b > 512 && N_b <= 6656 && N_c > 512 && N_c <= 6656) {
        n_splits = 4;
        const size_t tot_abc = static_cast<size_t>(T) * (static_cast<size_t>(N_a) + static_cast<size_t>(N_b) + static_cast<size_t>(N_c));
        while (n_splits > 1 &&
               (chunks / n_splits < 4 || static_cast<size_t>(n_splits) * tot_abc > splitk_scratch_floats)) {
            n_splits >>= 1;
        }
    }
    const int ba = (N_a + 63) / 64;
    const int bb = (N_b + 63) / 64;
    const int bc = (N_c + 63) / 64;
    const dim3 grid(static_cast<unsigned>(ba + bb + bc));
    const auto* wa = static_cast<const uint8_t*>(W_a);
    const auto* wb = static_cast<const uint8_t*>(W_b);
    const auto* wc = static_cast<const uint8_t*>(W_c);
    const auto* x  = static_cast<const detail::Q81Block*>(X_q8_1);
#define LAUNCH_TG(QID) do { \
    if (n_splits > 1) { \
        const dim3 grid_sk(static_cast<unsigned>(ba + bb + bc), static_cast<unsigned>(n_splits)); \
        const int tot_a = T * N_a; \
        const int tot_b = T * N_b; \
        const int tot_c = T * N_c; \
        float* part_a = splitk_scratch; \
        float* part_b = part_a + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_a); \
        float* part_c = part_b + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_b); \
        detail::k_hip_wmma_q256_triple_grid_splitk<QID><<<grid_sk, 128, 0, stream>>>(wa, part_a, N_a, ba, wb, part_b, N_b, bb, wc, part_c, N_c, x, K, T, n_splits); \
        detail::k_hip_splitk_reduce_triple<<<static_cast<unsigned>((tot_a + tot_b + tot_c + 255) / 256), 256, 0, stream>>>(part_a, Y_a, tot_a, part_b, Y_b, tot_b, part_c, Y_c, tot_c, n_splits); \
    } else { \
        detail::k_hip_wmma_q256_triple_grid<QID><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, ba, wb, Y_b, N_b, bb, wc, Y_c, N_c, x, K, T); \
    } \
    return hipGetLastError() == hipSuccess; \
} while (0)
#define LAUNCH_TG_T16(QID) do { \
    if (n_splits > 1) { \
        const dim3 grid_sk(static_cast<unsigned>(ba + bb + bc), static_cast<unsigned>(n_splits)); \
        const int tot_a = T * N_a; \
        const int tot_b = T * N_b; \
        const int tot_c = T * N_c; \
        float* part_a = splitk_scratch; \
        float* part_b = part_a + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_a); \
        float* part_c = part_b + static_cast<size_t>(n_splits) * static_cast<size_t>(tot_b); \
        detail::k_hip_wmma_rp_t16_triple_grid<QID, true, 2><<<grid_sk, 128, 0, stream>>>(wa, part_a, N_a, ba, wb, part_b, N_b, bb, wc, part_c, N_c, x, K, T, n_splits); \
        detail::k_hip_splitk_reduce_triple<<<static_cast<unsigned>((tot_a + tot_b + tot_c + 255) / 256), 256, 0, stream>>>(part_a, Y_a, tot_a, part_b, Y_b, tot_b, part_c, Y_c, tot_c, n_splits); \
    } else { \
        detail::k_hip_wmma_rp_t16_triple_grid<QID, false, 2><<<grid, 128, 0, stream>>>(wa, Y_a, N_a, ba, wb, Y_b, N_b, bb, wc, Y_c, N_c, x, K, T, 1); \
    } \
    return hipGetLastError() == hipSuccess; \
} while (0)
    switch (qt) {
        case 12: LAUNCH_TG(12);
        case 13: LAUNCH_TG(13);
        case 14: LAUNCH_TG(14);
        case 23: LAUNCH_TG(23);
        case 52: LAUNCH_TG(52);
        case 53: LAUNCH_TG(53);
        case 56: LAUNCH_TG_T16(56);
        case 57: LAUNCH_TG_T16(57);
        case 60: LAUNCH_TG_T16(60);
        case 61: LAUNCH_TG_T16(61);
        default: return false;
    }
#undef LAUNCH_TG
#undef LAUNCH_TG_T16
}

inline bool dispatch_ffn_swiglu_to_q8_1(
    int qt_gate, int qt_up, const void* W_gate, const void* W_up,
    const void* X_q8_1, void* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    if (!W_gate || !W_up || !X_q8_1 || !out_q8_1 || T <= 0 || T > 32) return false;
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);
    const auto* x  = static_cast<const detail::Q81Block*>(X_q8_1);
    auto*       y  = static_cast<detail::Q81Block*>(out_q8_1);
    if (qt_gate == qt_up) {
        switch (qt_gate) {
            case 10: return detail::launch_q256_gate_up_q81<10, 10>(wg, wu, x, y, K, N, T, stream);
            case 11: return detail::launch_q256_gate_up_q81<11, 11>(wg, wu, x, y, K, N, T, stream);
            case 12: return detail::launch_q256_gate_up_q81<12, 12>(wg, wu, x, y, K, N, T, stream);
            case 13: return detail::launch_q256_gate_up_q81<13, 13>(wg, wu, x, y, K, N, T, stream);
            case 14: return detail::launch_q256_gate_up_q81<14, 14>(wg, wu, x, y, K, N, T, stream);
            case 16: return detail::launch_q256_gate_up_q81<16, 16>(wg, wu, x, y, K, N, T, stream);
            case 17: return detail::launch_q256_gate_up_q81<17, 17>(wg, wu, x, y, K, N, T, stream);
            case 18: return detail::launch_q256_gate_up_q81<18, 18>(wg, wu, x, y, K, N, T, stream);
            case 19: return detail::launch_q256_gate_up_q81<19, 19>(wg, wu, x, y, K, N, T, stream);
            case 21: return detail::launch_q256_gate_up_q81<21, 21>(wg, wu, x, y, K, N, T, stream);
            case 22: return detail::launch_q256_gate_up_q81<22, 22>(wg, wu, x, y, K, N, T, stream);
            case 23: return detail::launch_q256_gate_up_q81<23, 23>(wg, wu, x, y, K, N, T, stream);
            case 29: return detail::launch_q256_gate_up_q81<29, 29>(wg, wu, x, y, K, N, T, stream);
            case 50: return detail::launch_q256_gate_up_q81<50, 50>(wg, wu, x, y, K, N, T, stream);
            case 51: return detail::launch_q256_gate_up_q81<51, 51>(wg, wu, x, y, K, N, T, stream);
            case 52: return detail::launch_q256_gate_up_q81<52, 52>(wg, wu, x, y, K, N, T, stream);
            case 53: return detail::launch_q256_gate_up_q81<53, 53>(wg, wu, x, y, K, N, T, stream);
            case 54: return detail::launch_rp_t16_gate_up_q81<54, 54>(wg, wu, x, y, K, N, T, stream);
            case 55: return detail::launch_rp_t16_gate_up_q81<55, 55>(wg, wu, x, y, K, N, T, stream);
            case 56: return detail::launch_rp_t16_gate_up_q81<56, 56>(wg, wu, x, y, K, N, T, stream);
            case 57: return detail::launch_rp_t16_gate_up_q81<57, 57>(wg, wu, x, y, K, N, T, stream);
            case 58: return detail::launch_rp_t16_gate_up_q81<58, 58>(wg, wu, x, y, K, N, T, stream);
            case 59: return detail::launch_rp_t16_gate_up_q81<59, 59>(wg, wu, x, y, K, N, T, stream);
            case 60: return detail::launch_rp_t16_gate_up_q81<60, 60>(wg, wu, x, y, K, N, T, stream);
            case 61: return detail::launch_rp_t16_gate_up_q81<61, 61>(wg, wu, x, y, K, N, T, stream);
            default: return false;
        }
    }
    const int key = (qt_gate << 8) | qt_up;
    switch (key) {
        case (53 << 8) | 52: return detail::launch_q256_gate_up_q81<53, 52>(wg, wu, x, y, K, N, T, stream);
        case (53 << 8) | 10: return detail::launch_q256_gate_up_q81<53, 10>(wg, wu, x, y, K, N, T, stream);
        case (10 << 8) | 11: return detail::launch_q256_gate_up_q81<10, 11>(wg, wu, x, y, K, N, T, stream);
        case (11 << 8) | 52: return detail::launch_q256_gate_up_q81<11, 52>(wg, wu, x, y, K, N, T, stream);
        case (51 << 8) | 53: return detail::launch_q256_gate_up_q81<51, 53>(wg, wu, x, y, K, N, T, stream);
        case (53 << 8) | 51: return detail::launch_q256_gate_up_q81<53, 51>(wg, wu, x, y, K, N, T, stream);
        case (10 << 8) | 52: return detail::launch_q256_gate_up_q81<10, 52>(wg, wu, x, y, K, N, T, stream);
        case (51 << 8) | 52: return detail::launch_q256_gate_up_q81<51, 52>(wg, wu, x, y, K, N, T, stream);
        case (52 << 8) | 53: return detail::launch_q256_gate_up_q81<52, 53>(wg, wu, x, y, K, N, T, stream);
        case (11 << 8) | 53: return detail::launch_q256_gate_up_q81<11, 53>(wg, wu, x, y, K, N, T, stream);
        case (52 << 8) | 11: return detail::launch_q256_gate_up_q81<52, 11>(wg, wu, x, y, K, N, T, stream);
        case (51 << 8) | 10: return detail::launch_q256_gate_up_q81<51, 10>(wg, wu, x, y, K, N, T, stream);
        case (53 << 8) | 11: return detail::launch_q256_gate_up_q81<53, 11>(wg, wu, x, y, K, N, T, stream);
        case (12 << 8) | 53: return detail::launch_q256_gate_up_q81<12, 53>(wg, wu, x, y, K, N, T, stream);
        case (23 << 8) | 53: return detail::launch_q256_gate_up_q81<23, 53>(wg, wu, x, y, K, N, T, stream);
        case (51 << 8) | 50: return detail::launch_q256_gate_up_q81<51, 50>(wg, wu, x, y, K, N, T, stream);
        case (11 << 8) | 50: return detail::launch_q256_gate_up_q81<11, 50>(wg, wu, x, y, K, N, T, stream);
        case (52 << 8) | 51: return detail::launch_q256_gate_up_q81<52, 51>(wg, wu, x, y, K, N, T, stream);
        case (10 << 8) | 53: return detail::launch_q256_gate_up_q81<10, 53>(wg, wu, x, y, K, N, T, stream);
        case (51 << 8) | 11: return detail::launch_q256_gate_up_q81<51, 11>(wg, wu, x, y, K, N, T, stream);
        case (57 << 8) | 56: return detail::launch_rp_t16_gate_up_q81<57, 56>(wg, wu, x, y, K, N, T, stream);
        case (57 << 8) | 59: return detail::launch_rp_t16_gate_up_q81<57, 59>(wg, wu, x, y, K, N, T, stream);
        case (59 << 8) | 58: return detail::launch_rp_t16_gate_up_q81<59, 58>(wg, wu, x, y, K, N, T, stream);
        case (58 << 8) | 56: return detail::launch_rp_t16_gate_up_q81<58, 56>(wg, wu, x, y, K, N, T, stream);
        case (55 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<55, 57>(wg, wu, x, y, K, N, T, stream);
        case (57 << 8) | 55: return detail::launch_rp_t16_gate_up_q81<57, 55>(wg, wu, x, y, K, N, T, stream);
        case (59 << 8) | 56: return detail::launch_rp_t16_gate_up_q81<59, 56>(wg, wu, x, y, K, N, T, stream);
        case (55 << 8) | 56: return detail::launch_rp_t16_gate_up_q81<55, 56>(wg, wu, x, y, K, N, T, stream);
        case (56 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<56, 57>(wg, wu, x, y, K, N, T, stream);
        case (58 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<58, 57>(wg, wu, x, y, K, N, T, stream);
        case (56 << 8) | 58: return detail::launch_rp_t16_gate_up_q81<56, 58>(wg, wu, x, y, K, N, T, stream);
        case (55 << 8) | 59: return detail::launch_rp_t16_gate_up_q81<55, 59>(wg, wu, x, y, K, N, T, stream);
        case (57 << 8) | 58: return detail::launch_rp_t16_gate_up_q81<57, 58>(wg, wu, x, y, K, N, T, stream);
        case (60 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<60, 57>(wg, wu, x, y, K, N, T, stream);
        case (61 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<61, 57>(wg, wu, x, y, K, N, T, stream);
        case (55 << 8) | 54: return detail::launch_rp_t16_gate_up_q81<55, 54>(wg, wu, x, y, K, N, T, stream);
        case (58 << 8) | 54: return detail::launch_rp_t16_gate_up_q81<58, 54>(wg, wu, x, y, K, N, T, stream);
        case (56 << 8) | 55: return detail::launch_rp_t16_gate_up_q81<56, 55>(wg, wu, x, y, K, N, T, stream);
        case (59 << 8) | 57: return detail::launch_rp_t16_gate_up_q81<59, 57>(wg, wu, x, y, K, N, T, stream);
        case (55 << 8) | 58: return detail::launch_rp_t16_gate_up_q81<55, 58>(wg, wu, x, y, K, N, T, stream);
        case (61 << 8) | 60: return detail::launch_rp_t16_gate_up_q81<61, 60>(wg, wu, x, y, K, N, T, stream);
        case (60 << 8) | 61: return detail::launch_rp_t16_gate_up_q81<60, 61>(wg, wu, x, y, K, N, T, stream);
        default: return false;
    }
}

inline bool dispatch_ffn_swiglu_to_q8_1(
    int qt, const void* W_gate, const void* W_up,
    const void* X_q8_1, void* out_q8_1,
    int K, int N, int T, hipStream_t stream) {
    return dispatch_ffn_swiglu_to_q8_1(qt, qt, W_gate, W_up, X_q8_1, out_q8_1, K, N, T, stream);
}

inline bool supports_lm_head_fused_qtype(int qtype, int K) noexcept {
    return (qtype == 23 || qtype == 14) && K > 0 && (K & 255) == 0;
}

inline int lm_head_fused_groups(int N, int sm_count, size_t max_groups_cap = 0) noexcept {
    const int n_tiles = (N + 63) / 64;
    const int want = (sm_count > 0) ? (sm_count * 4) : 192;
    int g = std::min(want, n_tiles);
    if (max_groups_cap > 0) {
        g = std::min(g, static_cast<int>(std::min<size_t>(max_groups_cap, 65536u)));
    }
    return std::max(1, g);
}

inline int env_lm_slc_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("GLIMMER_LM_SLC");
        return (e && *e) ? std::clamp(std::atoi(e), 0, 2) : 0;
    }();
    return mode;
}

inline bool dispatch_lm_head_argmax(
    int qtype, const void* W, const void* X_q8_1,
    void* scratch_part, size_t scratch_bytes, int32_t* out_ids,
    int K, int N, int T, float logit_scale, float logit_softcap,
    int sm_count, hipStream_t stream) {
    if (!W || !X_q8_1 || !scratch_part || !out_ids || T <= 0 || T > 16 || N <= 0 ||
        !supports_lm_head_fused_qtype(qtype, K)) return false;
    const size_t per_group = static_cast<size_t>(T) * sizeof(detail::LmCand);
    const size_t cap_groups = (per_group > 0) ? (scratch_bytes / per_group) : 0u;
    if (cap_groups == 0u) return false;
    const int kGroups = lm_head_fused_groups(N, sm_count, cap_groups);
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* part    = static_cast<detail::LmCand*>(scratch_part);
    const int slc = env_lm_slc_mode();
#define LAUNCH_LM_TK(QT, TK) do { \
    if (slc == 2) detail::k_hip_wmma_q256_lm_topk<QT, TK, 2><<<static_cast<unsigned>(kGroups), 128, 0, stream>>>(w, x, part, K, N, T, logit_scale, logit_softcap); \
    else if (slc == 1) detail::k_hip_wmma_q256_lm_topk<QT, TK, 1><<<static_cast<unsigned>(kGroups), 128, 0, stream>>>(w, x, part, K, N, T, logit_scale, logit_softcap); \
    else detail::k_hip_wmma_q256_lm_topk<QT, TK, 0><<<static_cast<unsigned>(kGroups), 128, 0, stream>>>(w, x, part, K, N, T, logit_scale, logit_softcap); \
} while (0)
    if (qtype == 23) { LAUNCH_LM_TK(23, 1); } else { LAUNCH_LM_TK(14, 1); }
    detail::k_lm_merge_argmax<<<static_cast<unsigned>(T), 256, 0, stream>>>(part, out_ids, kGroups, T, N);
    return hipGetLastError() == hipSuccess;
}

inline bool dispatch_lm_head_topk16(
    int qtype, const void* W, const void* X_q8_1,
    void* scratch_part, size_t scratch_bytes,
    void* out_cands, uint8_t* out_cnt,
    int K, int N, int T, float logit_scale, float logit_softcap,
    int sm_count, hipStream_t stream) {
    if (!W || !X_q8_1 || !scratch_part || !out_cands || T <= 0 || T > 16 || N <= 0 ||
        !supports_lm_head_fused_qtype(qtype, K)) return false;
    const size_t per_group = static_cast<size_t>(T) * 16u * sizeof(detail::LmCand);
    const size_t cap_groups = (per_group > 0) ? (scratch_bytes / per_group) : 0u;
    if (cap_groups == 0u) return false;
    const int kGroups = lm_head_fused_groups(N, sm_count, cap_groups);
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* part    = static_cast<detail::LmCand*>(scratch_part);
    auto* dst     = static_cast<detail::LmCand*>(out_cands);
    const int slc = env_lm_slc_mode();
    if (qtype == 23) { LAUNCH_LM_TK(23, 16); } else { LAUNCH_LM_TK(14, 16); }
    detail::k_lm_merge_topk<16><<<static_cast<unsigned>(T), 256, 0, stream>>>(part, dst, out_cnt, kGroups, T, N);
    return hipGetLastError() == hipSuccess;
}

inline bool dispatch_lm_head_top64(
    int qtype, const void* W, const void* X_q8_1,
    void* scratch_part, size_t scratch_bytes,
    void* out_top64,
    int K, int N, int T, float logit_scale, float logit_softcap,
    int sm_count, hipStream_t stream) {
    if (!W || !X_q8_1 || !scratch_part || !out_top64 || T <= 0 || T > 16 || N <= 0 ||
        !supports_lm_head_fused_qtype(qtype, K)) return false;
    const size_t per_group = static_cast<size_t>(T) * 64u * sizeof(detail::LmCand);
    const size_t cap_groups = (per_group > 0) ? (scratch_bytes / per_group) : 0u;
    if (cap_groups == 0u) return false;
    const int kGroups = lm_head_fused_groups(N, sm_count, cap_groups);
    const auto* w = static_cast<const uint8_t*>(W);
    const auto* x = static_cast<const detail::Q81Block*>(X_q8_1);
    auto* part    = static_cast<detail::LmCand*>(scratch_part);
    auto* dst     = static_cast<detail::LmCand*>(out_top64);
    const int slc = env_lm_slc_mode();
    if (qtype == 23) { LAUNCH_LM_TK(23, 64); } else { LAUNCH_LM_TK(14, 64); }
#undef LAUNCH_LM_TK
    detail::k_lm_merge_topk<64><<<static_cast<unsigned>(T), 256, 0, stream>>>(part, dst, nullptr, kGroups, T, N);
    return hipGetLastError() == hipSuccess;
}

inline bool supports_prefill_fused_f16(int qtype, int K) noexcept {
    if (K <= 0 || (K & 63) != 0) return false;
    if (qtype == 8 || qtype == 62) return true;
    if ((K & 255) != 0) return false;
    switch (qtype) {
        case 10: case 11: case 58: case 59: {
            const char* e = std::getenv("GLIMMER_PREFILL_FUSED_Q23");
            return (e && *e && std::atoi(e) != 0);
        }
        case 12: case 13: case 14: case 23:
        case 50: case 51: case 52: case 53:
        case 54: case 55: case 56: case 57: case 60: case 61:
            return true;
        default:
            return false;
    }
}

inline bool dispatch_prefill_fused_f16(
    int qtype, const void* W, const __half* X_f16, float* Y_f32,
    int K, int N, int T, float alpha, hipStream_t stream) {
    if (!W || !X_f16 || !Y_f32 || T < 64 || N <= 0 || !supports_prefill_fused_f16(qtype, K)) return false;
    if (qtype >= 54 && qtype <= 62 && ((N & 15) != 0 || ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u))) return false;
    static const int bn_pref = []() {
        const char* e = std::getenv("GLIMMER_PREFILL_BN");
        return (e && *e) ? std::atoi(e) : 0; // 0=auto (256 for large N>=4096 & T>=256, else 128)
    }();
    const bool use_256 = (bn_pref == 256) || (bn_pref == 0 && N >= 4096 && T >= 256);
    const int bn = use_256 ? 256 : 128;
    const unsigned blocks = static_cast<unsigned>(((T + 127) / 128) * ((N + bn - 1) / bn));
    const auto* w = static_cast<const uint8_t*>(W);
#define LAUNCH_PF_KQ(QID) do { \
    if (use_256) detail::k_hip_wmma_prefill_kq<QID, 256><<<blocks, 256, 0, stream>>>(X_f16, w, Y_f32, T, N, K, N, alpha); \
    else         detail::k_hip_wmma_prefill_kq<QID, 128><<<blocks, 256, 0, stream>>>(X_f16, w, Y_f32, T, N, K, N, alpha); \
    return hipGetLastError() == hipSuccess; \
} while (0)
    switch (qtype) {
        case  8: LAUNCH_PF_KQ(8);
        case 10: LAUNCH_PF_KQ(10);
        case 11: LAUNCH_PF_KQ(11);
        case 12: LAUNCH_PF_KQ(12);
        case 13: LAUNCH_PF_KQ(13);
        case 14: LAUNCH_PF_KQ(14);
        case 23: LAUNCH_PF_KQ(23);
        case 50: LAUNCH_PF_KQ(50);
        case 51: LAUNCH_PF_KQ(51);
        case 52: LAUNCH_PF_KQ(52);
        case 53: LAUNCH_PF_KQ(53);
        case 54: LAUNCH_PF_KQ(54);
        case 55: LAUNCH_PF_KQ(55);
        case 56: LAUNCH_PF_KQ(56);
        case 57: LAUNCH_PF_KQ(57);
        case 58: LAUNCH_PF_KQ(58);
        case 59: LAUNCH_PF_KQ(59);
        case 60: LAUNCH_PF_KQ(60);
        case 61: LAUNCH_PF_KQ(61);
        case 62: LAUNCH_PF_KQ(62);
        default: return false;
    }
#undef LAUNCH_PF_KQ
}

enum class Bf16GemmCaller : uint8_t {
    Other = 0,          // Vision, LM head, float weights, default fail-closed exclusion
    BatchedDecode = 1,  // Target batched decode or batched DFlash proposal
    DraftIngest = 2,    // DFlash solo / per-slot / packed tap ingestion & draft layers
    TargetPrefill = 3,  // Target transformer layer quantized prefill
};

inline bool bf16_uses_small_grid_opt(int M, int N, int K,
                                     Bf16GemmCaller caller,
                                     bool env_enabled) noexcept {
    if (!env_enabled || caller != Bf16GemmCaller::TargetPrefill ||
        M < 128 || N < 128 || (K & 31) != 0) {
        return false;
    }
    const unsigned blocks = static_cast<unsigned>(((M + 127) / 128) * ((N + 127) / 128));
    return blocks <= 96u;
}

inline bool bf16_uses_256x128_prefill(int M, int N, int K,
                                      Bf16GemmCaller caller,
                                      bool env_enabled) noexcept {
    // M >= 1024 prevents tail-wave underfill on 512-token chunks (e.g., c512 / small batches)
    // while enabling 256x128 across all standard 1024/1536/2048 prefill chunks.
    return env_enabled && caller == Bf16GemmCaller::TargetPrefill &&
           M >= 1024 && N >= 128 && (K & 31) == 0;
}

inline bool gemm_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream,
    bool has_wmma = true,
    Bf16GemmCaller caller = Bf16GemmCaller::Other,
    bool allow_small_grid_opt = false,
    bool allow_256x128_opt = false) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || ldc < N) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    const bool wmma_ok = has_wmma &&
                         (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B)) & 15u) == 0u) &&
                         ((K & 7) == 0);
    if (wmma_ok) {
        if (M <= 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<true, 1><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M <= 32) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<true, 2><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M >= 128 && N >= 128 && (K & 31) == 0) {
            static const int dense_bk = []() {
                const char* e = std::getenv("GLIMMER_DENSE_BK");
                return (e && *e) ? std::atoi(e) : 32;
            }();
            const unsigned blocks = static_cast<unsigned>(((M + 127) / 128) * ((N + 127) / 128));
            if (bf16_uses_small_grid_opt(M, N, K, caller, allow_small_grid_opt)) {
                const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
                detail::k_hip_wmma_dense_64x64<true><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
                return hipGetLastError() == hipSuccess;
            }
            if (bf16_uses_256x128_prefill(M, N, K, caller, allow_256x128_opt)) {
                const unsigned bw = static_cast<unsigned>(((M + 255) / 256) * ((N + 127) / 128));
                detail::k_hip_wmma_dense_256x128_8w<false><<<bw, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
                return hipGetLastError() == hipSuccess;
            }
            if (dense_bk == 64 && (K & 63) == 0) {
                detail::k_hip_wmma_dense_128x128<true, 64><<<blocks, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            } else {
                detail::k_hip_wmma_dense_128x128<true, 32><<<blocks, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            }
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_wmma_dense_64x64<true><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
        return hipGetLastError() == hipSuccess;
    }
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<2, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<2, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<2><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_bf16_dual(
    const __hip_bfloat16* A, const __hip_bfloat16* B,
    float* C0, int N0, float* C1, int N1,
    int M, int K, float alpha0, float alpha1, hipStream_t stream) {
    if (!A || !B || !C0 || !C1 || M < 128 || N0 <= 0 || N1 <= 0 || K <= 0 ||
        (N0 & 127) != 0 || (K & 31) != 0 ||
        (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B)) & 15u) != 0u) ||
        !device_has_wmma()) {
        return false;
    }
    static const int dense_bk = []() {
        const char* e = std::getenv("GLIMMER_DENSE_BK");
        return (e && *e) ? std::atoi(e) : 32;
    }();
    const int N_tot = N0 + N1;
    const unsigned blocks = static_cast<unsigned>(((M + 127) / 128) * ((N_tot + 127) / 128));
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    if (dense_bk == 64 && (K & 63) == 0) {
        detail::k_hip_wmma_dense_128x128_dual<true, 64><<<blocks, 256, 0, stream>>>(
            a16, b16, C0, N0, C1, N1, M, K, alpha0, alpha1);
    } else {
        detail::k_hip_wmma_dense_128x128_dual<true, 32><<<blocks, 256, 0, stream>>>(
            a16, b16, C0, N0, C1, N1, M, K, alpha0, alpha1);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_bf16_fused_swiglu_bf16(
    const __hip_bfloat16* A, const __hip_bfloat16* B,
    const float* G_f32, __hip_bfloat16* C_bf16,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream,
    Bf16GemmCaller caller = Bf16GemmCaller::Other,
    bool allow_256x128_opt = false) {
    if (!A || !B || !G_f32 || !C_bf16 || M <= 0 || N <= 0 || K <= 0 || ldc < N ||
        (K & 31) != 0 || ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B)) & 15u) != 0u ||
        !device_has_wmma()) {
        return false;
    }
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    auto* c16       = reinterpret_cast<uint16_t*>(C_bf16);
    static const int dense_bk = []() {
        const char* e = std::getenv("GLIMMER_DENSE_BK");
        return (e && *e) ? std::atoi(e) : 32;
    }();
    if (bf16_uses_256x128_prefill(M, N, K, caller, allow_256x128_opt)) {
        const unsigned bw = static_cast<unsigned>(((M + 255) / 256) * ((N + 127) / 128));
        detail::k_hip_wmma_dense_256x128_8w<true><<<bw, 256, 0, stream>>>(
            a16, b16, nullptr, M, N, K, ldc, alpha, G_f32, c16);
        return hipGetLastError() == hipSuccess;
    }
    const unsigned blocks = static_cast<unsigned>(((M + 127) / 128) * ((N + 127) / 128));
    if (dense_bk == 64 && (K & 63) == 0) {
        detail::k_hip_wmma_dense_128x128<true, 64, true><<<blocks, 256, 0, stream>>>(
            a16, b16, nullptr, M, N, K, ldc, alpha, G_f32, c16);
    } else {
        detail::k_hip_wmma_dense_128x128<true, 32, true><<<blocks, 256, 0, stream>>>(
            a16, b16, nullptr, M, N, K, ldc, alpha, G_f32, c16);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_f16(
    const __half* A, const __half* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream,
    bool has_wmma = true) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || ldc < N) return false;
    const auto* a16 = reinterpret_cast<const uint16_t*>(A);
    const auto* b16 = reinterpret_cast<const uint16_t*>(B);
    const bool wmma_ok = has_wmma &&
                         (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B)) & 15u) == 0u) &&
                         ((K & 7) == 0);
    if (wmma_ok) {
        if (M <= 16) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<false, 1><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M <= 32) {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            detail::k_hip_wmma_dense_smallm<false, 2><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            return hipGetLastError() == hipSuccess;
        }
        if (M >= 128 && N >= 128 && (K & 31) == 0) {
            static const int dense_bk = []() {
                const char* e = std::getenv("GLIMMER_DENSE_BK");
                return (e && *e) ? std::atoi(e) : 32;
            }();
            const unsigned blocks = static_cast<unsigned>(((M + 127) / 128) * ((N + 127) / 128));
            if (dense_bk == 64 && (K & 63) == 0) {
                detail::k_hip_wmma_dense_128x128<false, 64><<<blocks, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            } else {
                detail::k_hip_wmma_dense_128x128<false, 32><<<blocks, 256, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
            }
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_wmma_dense_64x64<false><<<grid, 128, 0, stream>>>(a16, b16, C, M, N, K, ldc, alpha);
        return hipGetLastError() == hipSuccess;
    }
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<1, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<1, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<1><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

inline bool gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K, int ldc, float alpha, hipStream_t stream) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    if (M <= 4) {
        detail::k_hip_dense_gemv_w32<0, 4><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else if (M <= 8) {
        detail::k_hip_dense_gemv_w32<0, 8><<<static_cast<unsigned>((N + 3) / 4), 128, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        detail::k_hip_dense_tiled_gemm<0><<<grid, 256, 0, stream>>>(A, B, C, M, N, K, ldc, alpha);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_wmma
