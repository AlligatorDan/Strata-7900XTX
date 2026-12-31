// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/raw_buffer.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <unordered_map>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
void rdna_rawbuf_test_override(int mode);
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq_strided(const void* w, const void* xq, float* y, int n_in, int n_out, int ld_y, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_pair_mmvq(const void* w1, const void* w2, const void* xq, float* y1, float* y2,
                            int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q40_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
struct Q40 {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34 && sizeof(Q40) == 18);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#elif defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __dp4a(w, a, acc);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS : the weight reads of the Q6_K / K-quant kernels through a buffer resource
// descriptor (buffer_load_b32: a 32-bit byte offset from the row's base, no 64-bit address per load, the hardware bounds check) instead of a
// global pointer.  RB = 0: the pointer path, the expressions of the kernels before this change (the instance's code is unchanged); RB = 1: raw
// buffer loads, cache policy none; RB = 2: the same with slc (streaming: the line is not kept for reuse).  The descriptor is the ROW's: base = the row's
// first byte, size = EXACTLY the row's bytes (an offset is always below 2^32 whatever the matrix size; the hardware bound check is real), and every load
// lies inside the block: a sub-dword read takes the dword that holds it and shifts, pulled back to the block's last dword when the block size is not a multiple
// of 4 (Q6_K 210, IQ3_S 110; rawbuf::rb_dword_start).  A descriptor sized row + 4 would let the dword at 208 / 108 reach 2 bytes past the last
// row of an allocation, a page fault when the allocation ends on a page boundary; hence the exact size.  A block's start rides
// in the instruction's scalar soffset (a loop-uniform value), the lane's place in the block in voffset, so the per-load 64-bit address adds of the
// pointer path are gone.  The
// descriptor words are wave-uniform (a wave is one row): readfirstlane makes them scalar so the load needs no waterfall loop.  Word 3 is the gfx11
// value (rawbuf::kGfx11Word3, checked only by running rdna_rawbuf_parity on a gfx11 card): a wrong word shows as zeros in rdna_rawbuf_parity.
template <int RB, int BB>   // BB = the format's block bytes (210, 144, 176, 136, 110): a sub-dword read never leaves the block (rawbuf::rb_dword_start)
struct WRd {
    rawbuf::rb_rsrc_t r;
    __device__ __forceinline__ WRd(const uint8_t* row, int row_bytes) {
        if constexpr (RB != 0) {
            const uint64_t a = (uint64_t) row;
            const int lo = __builtin_amdgcn_readfirstlane((int) (uint32_t) (a & 0xffffffffu));
            const int hi = __builtin_amdgcn_readfirstlane((int) (uint32_t) ((a >> 32) & 0xffffu));
            r = rawbuf::rb_rsrc_t{lo, hi, __builtin_amdgcn_readfirstlane(row_bytes), (int) rawbuf::kGfx11Word3};
        }
    }
    // the dword at byte (soff + voff) of the row: soff = the block's start (wave-uniform loop value, the instruction's SGPR offset), voff = the lane's
    // offset inside the block (a constant or a loop-invariant VGPR); any alignment the unaligned-access mode allows (the pointer path's ld32u has the same)
    __device__ __forceinline__ uint32_t dw(int soff, int voff) const {
        return (uint32_t) rawbuf::strata_rb_load_i32(r, voff, __builtin_amdgcn_readfirstlane(soff), RB == 2 ? rawbuf::kAuxSlc : rawbuf::kAuxNone);
    }
    __device__ __forceinline__ uint32_t u32(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return ld32u(b + off);
        else return dw(sbo, off);
    }
    // u8 returns int and u16 uint16_t: the types the pointer path's expressions had (b[i] promotes to int), so the RB = 0 instance compiles to the same code
    __device__ __forceinline__ int u8(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return b[off];
        else { const int st = rawbuf::rb_dword_start(off, BB); return (int) rawbuf::rb_byte_of(dw(sbo, st), off, st); }
    }
    __device__ __forceinline__ uint16_t u16(const uint8_t* b, int sbo, int off) const {   // off even
        if constexpr (RB == 0) return *reinterpret_cast<const uint16_t*>(b + off);
        else { const int st = rawbuf::rb_dword_start(off, BB); return (uint16_t) rawbuf::rb_u16_of(dw(sbo, st), off, st); }
    }
    __device__ __forceinline__ __half h16(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return *reinterpret_cast<const __half*>(b + off);
        else { const unsigned short v = (unsigned short) u16(b, sbo, off); return *reinterpret_cast<const __half*>(&v); }
    }
    __device__ __forceinline__ half2 h2(const uint8_t* b, int sbo, int off) const {   // off a multiple of 2; a dword read
        if constexpr (RB == 0) return *reinterpret_cast<const half2*>(b + off);
        else { const uint32_t v = dw(sbo, off); return *reinterpret_cast<const half2*>(&v); }
    }
};

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 8 ? 2 : 1)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2,
                                                       int ld_y = 0) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
        ld_y = 0;
    }
    if (row >= n_out) return;
    const int stride_y = (ld_y > 0) ? ld_y : n_out;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * stride_y + row] = v;
    }
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS only (RB = 1 / 2): rdna_q6k_kernel with the weight reads through WRd; the default kernel above is upstream's, untouched
template <int NC, int UNR, int RB>
__global__ void __launch_bounds__(256) rdna_q6k_rb_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out,
                                                          const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2,
                                                          int ld_y = 0) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
        ld_y = 0;
    }
    if (row >= n_out) return;
    const int stride_y = (ld_y > 0) ? ld_y : n_out;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
    const WRd<RB, BB_Q6K> wd(wr, nsb * BB_Q6K);
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const int sbo = sb * BB_Q6K;
        const uint32_t l0 = wd.u32(b, sbo, ql_off), l1 = wd.u32(b, sbo, ql_off + 4);
        const uint32_t h0 = wd.u32(b, sbo, qh_off), h1 = wd.u32(b, sbo, qh_off + 4);
        const int sc = (int) (int8_t) wd.u8(b, sbo, sc_off);
        const float d = __half2float(wd.h16(b, sbo, 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * stride_y + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, bool FASTMIN = false, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 8 ? 2 : 1))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                const float d8 = __low2float(xb8->ds);
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else if constexpr (FASTMIN) {
                const float2 ds = __half22float2(xb8->ds);
                acc[c] = fmaf(ds.x * f1, (float) s1, fmaf(-0.25f * f2, ds.y, acc[c]));
            } else {
                const float d8 = __low2float(xb8->ds);
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// Opt-in STRATA_RDNA_MMVQ_WIDE=3 (gfx11): Zero-LDS 2-superblock-per-wave Q4_K (12) and Q5_K (13) GEMV.
// Each lane reads 8 unique bytes of qs ONCE (and 8 bytes of qh ONCE for Q5_K), unpacking both lo (2g) and hi (2g+1)
// sub-blocks with zero duplicate byte reads, zero __syncthreads(), +0 MiB VRAM, and exact FASTMIN Q8_1 math.
template <int FMT, int NC>
__global__ void __launch_bounds__(256) rdna_kq_v3_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out,
                                                         const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                         int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    constexpr int QO_BASE = (FMT == 12) ? 16 : 48;
    const int lane = threadIdx.x & 31;
    int row = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int sb_hi = lane >> 4;        // 0 or 1: 2 superblocks per Wave32
    const int g = (lane >> 2) & 3;      // 0..3: sub-block pair (2g, 2g+1)
    const int l0 = (lane & 3) * 8;      // 0, 8, 16, 24
    const int j_lo = 2 * g;
    const int j_hi = 2 * g + 1;
    const int qi = l0 >> 2;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + sb_hi;
        const uint8_t* b = wr + (size_t) sb * BB_;
        const uint32_t q0 = ld32u(b + QO_BASE + g * 32 + l0);
        const uint32_t q1 = ld32u(b + QO_BASE + g * 32 + l0 + 4);
        uint32_t lo0 = q0 & 0x0f0f0f0fu, lo1 = q1 & 0x0f0f0f0fu;
        uint32_t hi0 = (q0 >> 4) & 0x0f0f0f0fu, hi1 = (q1 >> 4) & 0x0f0f0f0fu;
        if constexpr (FMT == 13) {
            const uint32_t h0 = ld32u(b + 16 + l0);
            const uint32_t h1 = ld32u(b + 16 + l0 + 4);
            lo0 |= ((h0 >> j_lo) & 0x01010101u) << 4;
            lo1 |= ((h1 >> j_lo) & 0x01010101u) << 4;
            hi0 |= ((h0 >> j_hi) & 0x01010101u) << 4;
            hi1 |= ((h1 >> j_hi) & 0x01010101u) << 4;
        }
        const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
        auto sb8 = [&](int k) -> int {
            const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
            return (int) ((wd >> (8 * (k & 3))) & 0xffu);
        };
        int sc_lo, m_lo, sc_hi, m_hi;
        if (g < 2) {
            sc_lo = sb8(j_lo) & 63; m_lo = sb8(j_lo + 4) & 63;
            sc_hi = sb8(j_hi) & 63; m_hi = sb8(j_hi + 4) & 63;
        } else {
            sc_lo = (sb8(j_lo + 4) & 0xF) | ((sb8(j_lo - 4) >> 6) << 4);
            m_lo  = (sb8(j_lo + 4) >> 4)  | ((sb8(j_lo)     >> 6) << 4);
            sc_hi = (sb8(j_hi + 4) & 0xF) | ((sb8(j_hi - 4) >> 6) << 4);
            m_hi  = (sb8(j_hi + 4) >> 4)  | ((sb8(j_hi)     >> 6) << 4);
        }
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        const float f1_lo = dm.x * (float) sc_lo, f2_lo = -0.25f * dm.y * (float) m_lo;
        const float f1_hi = dm.x * (float) sc_hi, f2_hi = -0.25f * dm.y * (float) m_hi;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb_lo = x + (size_t) c * xs + sb * 8 + j_lo;
            const int* ql = reinterpret_cast<const int*>(xb_lo->qs) + qi;
            const int sl = dot2((int) lo0, (int) lo1, ql, 0);
            const float2 dsl = __half22float2(xb_lo->ds);
            float a = fmaf(dsl.x * f1_lo, (float) sl, fmaf(f2_lo, dsl.y, acc[c]));
            const Q81* xb_hi = xb_lo + 1;
            const int* qh_x = reinterpret_cast<const int*>(xb_hi->qs) + qi;
            const int sh = dot2((int) hi0, (int) hi1, qh_x, 0);
            const float2 dsh = __half22float2(xb_hi->ds);
            acc[c] = fmaf(dsh.x * f1_hi, (float) sh, fmaf(f2_hi, dsh.y, a));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_v3_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                        const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1:  rdna_kq_v3_kernel<FMT, 1> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_kq_v3_kernel<FMT, 2> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_kq_v3_kernel<FMT, 3> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_kq_v3_kernel<FMT, 4> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_kq_v3_kernel<FMT, 5> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_kq_v3_kernel<FMT, 6> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_kq_v3_kernel<FMT, 7> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 8:  rdna_kq_v3_kernel<FMT, 8> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 9:  rdna_kq_v3_kernel<FMT, 9> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 10: rdna_kq_v3_kernel<FMT, 10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 11: rdna_kq_v3_kernel<FMT, 11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 12: rdna_kq_v3_kernel<FMT, 12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 13: rdna_kq_v3_kernel<FMT, 13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 14: rdna_kq_v3_kernel<FMT, 14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 15: rdna_kq_v3_kernel<FMT, 15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_v3_kernel<FMT, 16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// Opt-in STRATA_RDNA_MMVQ_WIDE=3 (gfx11): Zero-LDS 2-superblock-per-wave Q6_K GEMV (dense Q6_K + exact Q6_K LM head).
// Processes (w0,w1) then (w2,w3) in two halves to halve live VGPR pressure (zero spill at NC=1..4, +0 MiB VRAM).
template <int NC>
__global__ void __launch_bounds__(256) rdna_q6k_v3_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out,
                                                          const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                          int n_out2, int ld_y = 0) {
    const int lane = threadIdx.x & 31;
    int row = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
        ld_y = 0;
    }
    if (row >= n_out) return;
    const int stride_y = (ld_y > 0) ? ld_y : n_out;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int sb_hi = lane >> 4;
    const int n = (lane >> 3) & 1;
    const int l = (lane & 7) * 4;
    const int xi = l >> 2;
    const int sc_base = 192 + n * 8 + (l >> 4);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
    auto mk_q6 = [](uint32_t lo, uint32_t hi) -> int {
        return (int) ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    };
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + sb_hi;
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t ql0 = ld32u(b + n * 64 + l);
        const uint32_t ql1 = ld32u(b + n * 64 + 32 + l);
        const uint32_t qh = ld32u(b + 128 + n * 32 + l);
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        {
            const int w0 = mk_q6(ql0 & 0x0f0f0f0fu, (qh & 0x03030303u) << 4);
            const int w1 = mk_q6(ql1 & 0x0f0f0f0fu, ((qh >> 2) & 0x03030303u) << 4);
            const float ds0 = d * (float) (int8_t) b[sc_base + 0];
            const float ds1 = d * (float) (int8_t) b[sc_base + 2];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * xs + sb * 8 + n * 4;
                float a = acc[c];
                a = fmaf(ds0 * __low2float(xb[0].ds), (float) dot4_s8(w0, reinterpret_cast<const int*>(xb[0].qs)[xi], 0), a);
                a = fmaf(ds1 * __low2float(xb[1].ds), (float) dot4_s8(w1, reinterpret_cast<const int*>(xb[1].qs)[xi], 0), a);
                acc[c] = a;
            }
        }
        {
            const int w2q = mk_q6((ql0 >> 4) & 0x0f0f0f0fu, ((qh >> 4) & 0x03030303u) << 4);
            const int w3 = mk_q6((ql1 >> 4) & 0x0f0f0f0fu, ((qh >> 6) & 0x03030303u) << 4);
            const float ds2 = d * (float) (int8_t) b[sc_base + 4];
            const float ds3 = d * (float) (int8_t) b[sc_base + 6];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * xs + sb * 8 + n * 4;
                float a = acc[c];
                a = fmaf(ds2 * __low2float(xb[2].ds), (float) dot4_s8(w2q, reinterpret_cast<const int*>(xb[2].qs)[xi], 0), a);
                a = fmaf(ds3 * __low2float(xb[3].ds), (float) dot4_s8(w3, reinterpret_cast<const int*>(xb[3].qs)[xi], 0), a);
                acc[c] = a;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * stride_y + row] = v;
    }
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS only (RB = 1 / 2): rdna_kq_kernel with the weight reads through WRd; the default kernel above is upstream's, untouched
template <int FMT, int NC, int UNR, int RB>
__global__ void __launch_bounds__(256) rdna_kq_rb_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out,
                                                         const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    const WRd<RB, BB_> wd(wr, nsb * BB_);
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        const int sbo = sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            if constexpr (RB == 0) {
                const uint8_t* qs = b + 2 + 8 * j + 2 * l;
                const int qh = b[66 + j];
                const uint32_t sg = b[74 + 4 * j + l];
                const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
                w0 = neg_by_signbits4(g1, sg & 0x0Fu);
                w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
                const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
                f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
            } else {
                const int qo = 2 + 8 * j + 2 * l;
                const int qh = wd.u8(b, sbo, 66 + j);
                const uint32_t sg = wd.u8(b, sbo, 74 + 4 * j + l);
                const uint32_t g1 = s_grid[wd.u8(b, sbo, qo) | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g2 = s_grid[wd.u8(b, sbo, qo + 1) | ((qh << (7 - 2 * l)) & 0x100)];
                w0 = neg_by_signbits4(g1, sg & 0x0Fu);
                w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
                const int sc = (wd.u8(b, sbo, 106 + j / 2) >> (4 * (j & 1))) & 0x0f;
                f1 = __half2float(wd.h16(b, sbo, 0)) * (float) (1 + 2 * sc);
            }
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            if constexpr (RB == 0) {
                const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
                w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
                const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
            } else {
                const uint32_t q0 = wd.u32(b, sbo, 8 + 16 * j + (l0 & 15)), q1 = wd.u32(b, sbo, 8 + 16 * j + (l0 & 15) + 4);
                w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = wd.u16(b, sbo, 2);
                const int ls = ((wd.u8(b, sbo, 4 + j / 2) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1 = __half2float(wd.h16(b, sbo, 0)) * (float) (ls - 32);
            }
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (wd.u32(b, sbo, qo) >> ns) & 0x0f0f0f0fu, v1 = (wd.u32(b, sbo, qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((wd.u32(b, sbo, 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((wd.u32(b, sbo, 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = wd.u32(b, sbo, 4), s1 = wd.u32(b, sbo, 8), s2 = wd.u32(b, sbo, 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(wd.h2(b, sbo, 0));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS (rdna_rawbuf_mode(): 0 off, 1 buffer loads, 2 buffer loads + slc): up to 8 columns (a slice is at most 8 columns here),
// the types Q6_K, Q4_K, Q5_K, IQ4_XS, IQ3_S only (no Q3_K / Q8_0 / expert kernels in this tree).
std::atomic<int> g_rb_test{-1};
inline int rdna_rawbuf_mode() {
    const int t = g_rb_test.load(std::memory_order_relaxed);
    if (t >= 0) return t <= 2 ? t : 0;
    static const int v = [] {
        const char* e = std::getenv("STRATA_HIP_RAW_BUFFER_WEIGHTS");
        int n = e != nullptr ? std::atoi(e) : 0;
        if (n < 0 || n > 2) n = 0;
        if (n != 0) {
            int dev = 0;
            cudaDeviceProp prop{};
            const bool g11 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(prop.gcnArchName);
            if (!g11) {
                std::fprintf(stderr, "strata: STRATA_HIP_RAW_BUFFER_WEIGHTS=%d ignored: the buffer descriptor word is the gfx11 one\n", n);
                n = 0;
            } else {
                std::fprintf(stderr, "strata: STRATA_HIP_RAW_BUFFER_WEIGHTS=%d: the RDNA dense GEMVs (Q6_K, Q4_K, Q5_K, IQ4_XS, IQ3_S; up to 8 columns) read their weights with buffer loads%s (bitwise the pointer kernels' result)\n",
                             n, n == 2 ? " + slc" : "");
            }
        }
        return n;
    }();
    return v;
}

template <int FMT, int NC>
void kq_launch_rb(unsigned blocks, const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, cudaStream_t s, const uint8_t* w2, float* y2,
                  int n_out2, int rb) {
    if (rb == 2) rdna_kq_rb_kernel<FMT, NC, (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)), 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2);
    else rdna_kq_rb_kernel<FMT, NC, (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)), 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2);
}

template <int FMT, bool FASTMIN = false>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    if constexpr (!FASTMIN) {
        if (ncols <= 8) {
            if (const int rb = rdna_rawbuf_mode()) {   // STRATA_HIP_RAW_BUFFER_WEIGHTS: the same kernels, buffer loads
                switch (ncols) {
                    case 1: kq_launch_rb<FMT, 1>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 2: kq_launch_rb<FMT, 2>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 3: kq_launch_rb<FMT, 3>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 4: kq_launch_rb<FMT, 4>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 5: kq_launch_rb<FMT, 5>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 6: kq_launch_rb<FMT, 6>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    case 7: kq_launch_rb<FMT, 7>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                    default: kq_launch_rb<FMT, 8>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, rb); break;
                }
                return;
            }
        }
    }
    switch (ncols) {
        case 1:  rdna_kq_kernel<FMT, 1, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_kq_kernel<FMT, 2, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_kq_kernel<FMT, 3, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_kq_kernel<FMT, 4, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_kq_kernel<FMT, 5, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_kq_kernel<FMT, 6, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_kq_kernel<FMT, 7, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 8:  rdna_kq_kernel<FMT, 8, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 9:  rdna_kq_kernel<FMT, 9, FASTMIN> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 10: rdna_kq_kernel<FMT, 10, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 11: rdna_kq_kernel<FMT, 11, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 12: rdna_kq_kernel<FMT, 12, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 13: rdna_kq_kernel<FMT, 13, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 14: rdna_kq_kernel<FMT, 14, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 15: rdna_kq_kernel<FMT, 15, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 16, FASTMIN><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// Opt-in STRATA_RDNA_IQ4XS_WMMA=<min_ncols>: Wave32 INT8 WMMA IQ4_XS x Q8_1 (64 rows/CTA, 16 rows/wave,
// 100% coalesced 128-B wave loads of each 136-B superblock into bank-conflict-free LDS + 1 sync per 256 K).
__global__ void __launch_bounds__(128) rdna_iq4xs_wmma_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols,
                                                               const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                               int n_out2) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk_out1 = (n_out + 63) / 64;
    int bx = (int) blockIdx.x;
    if (w2 != nullptr && bx >= blk_out1) {
        bx -= blk_out1;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    const int row0 = (bx * 4 + wv) * 16;
    const int nsb = n_in / QK;
    const int xs = n_in / 32;

    __shared__ int s_x[8][16][8];
    __shared__ float s_xd[8][16];
    __shared__ uint32_t s_w[4][16][35];   // 8,960 B: 34 u32/superblock, stride 35 (odd -> 0 bank conflicts)

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int sc = tid >> 3;
    const int si = tid & 7;

    for (int sb = 0; sb < nsb; ++sb) {
        if (sc < ncols) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const Q81* xb = x + (size_t) sc * xs + (sb * 8 + j);
                s_x[j][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
                if (si == 0) s_xd[j][sc] = __low2float(xb->ds);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_x[j][sc][si] = 0;
                if (si == 0) s_xd[j][sc] = 0.0f;
            }
        }
        // Coalesced wave load: 32 lanes load 128 consecutive bytes of row r in ONE transaction (0 cross-row scatter!)
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int gr = row0 + r;
            if (gr < n_out) {
                const uint8_t* bp = w + ((size_t) gr * nsb + sb) * 136u;
                s_w[wv][r][lane] = ld32u(bp + lane * 4);
                if (lane < 2) s_w[wv][r][32 + lane] = ld32u(bp + 128 + lane * 4);
            } else {
                s_w[wv][r][lane] = 0u;
                if (lane < 2) s_w[wv][r][32 + lane] = 0u;
            }
        }
        __syncthreads();

        const uint32_t* rw = s_w[wv][r16];
        const uint32_t hdr0 = rw[0];
        const uint16_t d16 = (uint16_t) (hdr0 & 0xffffu);
        const float d_sb = __half2float(*reinterpret_cast<const __half*>(&d16));
        const uint16_t sh = (uint16_t) (hdr0 >> 16);
        const uint32_t sl_w = rw[1];

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q0 = rw[2 + 4 * j + 0];
            const uint32_t q1 = rw[2 + 4 * j + 1];
            const uint32_t q2 = rw[2 + 4 * j + 2];
            const uint32_t q3 = rw[2 + 4 * j + 3];
            v4i a0 = {(int) iq4_lut4(q0 & 0x0f0f0f0fu), (int) iq4_lut4(q1 & 0x0f0f0f0fu),
                      (int) iq4_lut4(q2 & 0x0f0f0f0fu), (int) iq4_lut4(q3 & 0x0f0f0f0fu)};
            v4i a1 = {(int) iq4_lut4((q0 >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((q1 >> 4) & 0x0f0f0f0fu),
                      (int) iq4_lut4((q2 >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((q3 >> 4) & 0x0f0f0f0fu)};
            const int ls = (int) (((sl_w >> (4 * j)) & 0xfu) | (((sh >> (2 * j)) & 3u) << 4));
            const float f1 = (row0 + r16 < n_out) ? (d_sb * (float) (ls - 32)) : 0.0f;

            v4i b0 = {s_x[j][r16][0], s_x[j][r16][1], s_x[j][r16][2], s_x[j][r16][3]};
            v4i b1 = {s_x[j][r16][4], s_x[j][r16][5], s_x[j][r16][6], s_x[j][r16][7]};
            v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
            const float xd = s_xd[j][r16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float wdk = __shfl_sync(0xffffffffu, f1, 2 * k + half);
                acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
            }
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) w2; (void) y2; (void) n_out2;
#endif
}

// Opt-in STRATA_RDNA_Q40_WMMA=<min_ncols>: Wave32 INT8 WMMA Q4_0 x Q8_1 with 100% coalesced 144-B wave loads into LDS.
__global__ void __launch_bounds__(128) rdna_q40_wmma_kernel(const Q40* __restrict__ w, const Q81* __restrict__ x,
                                                             float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[8][16][8];
    __shared__ float s_xd[8][16];
    __shared__ float s_xs[8][16];
    __shared__ uint32_t s_w[4][16][37];   // 9,472 B: 8 Q4_0 blocks = 144 B = 36 u32, stride 37 (0 bank conflicts)

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int sc = tid >> 3;
    const int si = tid & 7;

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int nj = (nb - b0) < 8 ? (nb - b0) : 8;
        for (int j = 0; j < nj; ++j) {
            if (sc < ncols) {
                const Q81* xb = x + (size_t) sc * nb + (b0 + j);
                s_x[j][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
                if (si == 0) {
                    const float2 ds = __half22float2(xb->ds);
                    s_xd[j][sc] = ds.x;
                    s_xs[j][sc] = ds.y;
                }
            } else {
                s_x[j][sc][si] = 0;
                if (si == 0) { s_xd[j][sc] = 0.0f; s_xs[j][sc] = 0.0f; }
            }
        }
        const int nbytes = nj * 18;
        const int nw = nbytes >> 2;
        for (int r = 0; r < 16; ++r) {
            const int gr = row0 + r;
            if (gr < n_out) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(w + (size_t) gr * nb + b0);
                if (nj == 8) {
                    s_w[wv][r][lane] = *reinterpret_cast<const uint32_t __attribute__((aligned(2), may_alias))*>(bp + lane * 4);
                    if (lane < 4) s_w[wv][r][32 + lane] = *reinterpret_cast<const uint32_t __attribute__((aligned(2), may_alias))*>(bp + 128 + lane * 4);
                } else {
                    if (lane < nw) s_w[wv][r][lane] = *reinterpret_cast<const uint32_t __attribute__((aligned(2), may_alias))*>(bp + lane * 4);
                    if (lane == 0 && (nbytes & 2)) {
                        reinterpret_cast<uint16_t*>(s_w[wv][r])[nw * 2] = *reinterpret_cast<const uint16_t*>(bp + nw * 4);
                    }
                }
            } else {
                s_w[wv][r][lane] = 0u;
                if (lane < 4) s_w[wv][r][32 + lane] = 0u;
            }
        }
        __syncthreads();

        const uint8_t* row_b = reinterpret_cast<const uint8_t*>(s_w[wv][r16]);
        for (int j = 0; j < nj; ++j) {
            const uint8_t* wb = row_b + j * 18;
            const uint16_t d16 = *reinterpret_cast<const uint16_t*>(wb);
            const float wd = (row0 + r16 < n_out) ? __half2float(*reinterpret_cast<const __half*>(&d16)) : 0.0f;
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb + 2);
            auto ld32 = [&](int idx) -> uint32_t {
                return (uint32_t) q16[2 * idx] | ((uint32_t) q16[2 * idx + 1] << 16);
            };
            const uint32_t q0 = ld32(0), q1 = ld32(1), q2 = ld32(2), q3 = ld32(3);
            v4i a0 = {(int) (q0 & 0x0f0f0f0fu), (int) (q1 & 0x0f0f0f0fu),
                      (int) (q2 & 0x0f0f0f0fu), (int) (q3 & 0x0f0f0f0fu)};
            v4i a1 = {(int) ((q0 >> 4) & 0x0f0f0f0fu), (int) ((q1 >> 4) & 0x0f0f0f0fu),
                      (int) ((q2 >> 4) & 0x0f0f0f0fu), (int) ((q3 >> 4) & 0x0f0f0f0fu)};
            v4i b0v = {s_x[j][r16][0], s_x[j][r16][1], s_x[j][r16][2], s_x[j][r16][3]};
            v4i b1v = {s_x[j][r16][4], s_x[j][r16][5], s_x[j][r16][6], s_x[j][r16][7]};
            v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0v, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1v, ci, false);
            const float xd = s_xd[j][r16];
            const float xs = s_xs[j][r16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
                acc[k] = fmaf(wdk, fmaf(xd, (float) ci[k], -8.0f * xs), acc[k]);
            }
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// Opt-in STRATA_RDNA_Q80_PAIR_WIDE=1 (gfx11, T=9..16): Zero-LDS fused Q8_0 pair GEMV (8 rows/CTA = 128 CTAs for
// QSA K+V 512+512 -> 100% 96-CU saturation vs two 8-CTA WMMA launches).
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_pair_kernel(const Q80* __restrict__ w1, const Q80* __restrict__ w2,
                                                                const Q81* __restrict__ x, float* __restrict__ y1,
                                                                float* __restrict__ y2, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    int row = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const Q80* w = w1;
    float* y = y1;
    if (row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
    }
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;
    const int q_off = (lane & 3) * 8;
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1i = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1i, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// Wave32 DPP Q4_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 16 blocks/step, 2 lanes/block).
template <int NC>
__global__ void __launch_bounds__(256) rdna_q40_dpp_kernel(const Q40* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 1;   // 0..15 blocks in parallel per wave step
    const int h_lane = lane & 1;    // 0: qs[0..7] -> x[0..7,16..23], 1: qs[8..15] -> x[8..15,24..31]
    const Q40* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q40* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const uint32_t v0 = ld32_a2(wb->qs + h_lane * 8);
            const uint32_t v1 = ld32_a2(wb->qs + h_lane * 8 + 4);
            const int lo0 = (int) (v0 & 0x0f0f0f0fu);
            const int hi0 = (int) ((v0 >> 4) & 0x0f0f0f0fu);
            const int lo1 = (int) (v1 & 0x0f0f0f0fu);
            const int hi1 = (int) ((v1 >> 4) & 0x0f0f0f0fu);
            const int qi = h_lane * 2;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs);
                int s = dot4_s8(lo0, qp[qi], 0);
                s = dot4_s8(hi0, qp[qi + 4], s);
                s = dot4_s8(lo1, qp[qi + 1], s);
                s = dot4_s8(hi1, qp[qi + 5], s);
                const float2 ds = __half22float2(xb->ds);
                acc[c] = fmaf(wd, fmaf(ds.x, (float) s, -4.0f * ds.y), acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// Opt-in STRATA_RDNA_IQ4XS_V2=1|2 (1=1 row/warp, 2=2 rows/warp):
// 2 superblocks per step (16 lanes/sb -> ZERO duplicate weight loads, 100% coalesced 128-B cache lines),
// 4.6 KiB LDS-staged Q8_1 activations (eliminates 8x redundant global x loads), 2x fewer scale unpacks/muls.
template <int NC, int RPW>
__global__ void __launch_bounds__(256) rdna_iq4xs_v2_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                            float* __restrict__ y, int n_in, int n_out,
                                                            const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                            int n_out2) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb_hi = lane >> 4;       // 0 or 1 (which of 2 superblocks in this step)
    const int sub16 = lane & 15;
    const int j = sub16 >> 1;          // 0..7 sub-block within superblock
    const int half8 = sub16 & 1;       // 0: qs[0..7], 1: qs[8..15]
    const int sb_blk = sb_hi * 8 + j;  // 0..15 index into LDS s_x
    const int qi_lo = half8 * 2;       // 0 or 2
    const int qi_hi = qi_lo + 4;       // 4 or 6

    const int rows_per_blk = 8 * RPW;
    const int blk_out1 = (n_out + rows_per_blk - 1) / rows_per_blk;
    int bx = (int) blockIdx.x;
    if (w2 != nullptr && bx >= blk_out1) {
        bx -= blk_out1;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    const int r0 = (bx * 8 + warp) * RPW;
    const int nsb = n_in / QK;
    const int xs = n_in / 32;

    __shared__ __align__(16) int s_xq[NC][16][8];
    __shared__ float s_xd[NC][16];

    float acc[RPW][NC];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const uint8_t* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        wr[r] = (r0 + r < n_out) ? (w + (size_t) (r0 + r) * (size_t) nsb * 136u) : nullptr;

    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        for (int idx = tid; idx < NC * 128; idx += 256) {
            const int c = idx >> 7;
            const int blk16 = (idx >> 3) & 15;
            const int wi = idx & 7;
            const Q81* xb = x + (size_t) c * xs + (sb0 * 8 + blk16);
            s_xq[c][blk16][wi] = reinterpret_cast<const int*>(xb->qs)[wi];
            if (wi == 0) s_xd[c][blk16] = __low2float(xb->ds);
        }
        __syncthreads();

        int lo0[RPW], lo1[RPW], hi0[RPW], hi1[RPW];
        float f1[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (wr[r] != nullptr) {
                const uint8_t* b = wr[r] + (size_t) (sb0 + sb_hi) * 136u;
                const uint32_t q0 = ld32u(b + 8 + 16 * j + half8 * 8);
                const uint32_t q1 = ld32u(b + 8 + 16 * j + half8 * 8 + 4);
                lo0[r] = (int) iq4_lut4(q0 & 0x0f0f0f0fu);
                lo1[r] = (int) iq4_lut4(q1 & 0x0f0f0f0fu);
                hi0[r] = (int) iq4_lut4((q0 >> 4) & 0x0f0f0f0fu);
                hi1[r] = (int) iq4_lut4((q1 >> 4) & 0x0f0f0f0fu);
                const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
                const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1[r] = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
            } else {
                lo0[r] = 0; lo1[r] = 0; hi0[r] = 0; hi1[r] = 0; f1[r] = 0.0f;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int x0 = s_xq[c][sb_blk][qi_lo];
            const int x1 = s_xq[c][sb_blk][qi_lo + 1];
            const int x2 = s_xq[c][sb_blk][qi_hi];
            const int x3 = s_xq[c][sb_blk][qi_hi + 1];
            const float d8 = s_xd[c][sb_blk];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                int s = dot4_s8(lo0[r], x0, 0);
                s = dot4_s8(lo1[r], x1, s);
                s = dot4_s8(hi0[r], x2, s);
                s = dot4_s8(hi1[r], x3, s);
                acc[r][c] = fmaf(d8 * f1[r], (float) s, acc[r][c]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r0 + r < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wsum32(acc[r][c]);
                if (lane == 0) y[(size_t) c * n_out + (r0 + r)] = v;
            }
        }
    }
}

template <int RPW>
static void iq4xs_v2_launch(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                            const uint8_t* w2, float* y2, int n_out2) {
    const int rpb = 8 * RPW;
    const unsigned blocks = (unsigned) ((n_out + rpb - 1) / rpb + (w2 ? (n_out2 + rpb - 1) / rpb : 0));
    switch (ncols) {
        case 1:  rdna_iq4xs_v2_kernel<1,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_iq4xs_v2_kernel<2,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_iq4xs_v2_kernel<3,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_iq4xs_v2_kernel<4,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_iq4xs_v2_kernel<5,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_iq4xs_v2_kernel<6,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_iq4xs_v2_kernel<7,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 8:  rdna_iq4xs_v2_kernel<8,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 9:  rdna_iq4xs_v2_kernel<9,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 10: rdna_iq4xs_v2_kernel<10, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 11: rdna_iq4xs_v2_kernel<11, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 12: rdna_iq4xs_v2_kernel<12, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 13: rdna_iq4xs_v2_kernel<13, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 14: rdna_iq4xs_v2_kernel<14, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 15: rdna_iq4xs_v2_kernel<15, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_iq4xs_v2_kernel<16, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// Opt-in STRATA_RDNA_Q40_V2=1|2 (1=1 row/warp, 2=2 rows/warp):
// LDS-staged Q8_1 activations (5.1 KiB at NC=8, eliminates 8x redundant global x loads on LM head).
template <int NC, int RPW>
__global__ void __launch_bounds__(256) rdna_q40_v2_kernel(const Q40* __restrict__ w, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = ((int) blockIdx.x * 8 + warp) * RPW;
    const int nb = n_in / 32;
    const int b_lane = lane >> 1;   // 0..15 blocks in parallel per wave step
    const int h_lane = lane & 1;    // 0: qs[0..7], 1: qs[8..15]
    const int qi = h_lane * 2;

    __shared__ __align__(16) int s_xq[NC][16][8];
    __shared__ float s_xd[NC][16];
    __shared__ float s_xs[NC][16];

    float acc[RPW][NC];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    const Q40* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        wr[r] = (r0 + r < n_out) ? (w + (size_t) (r0 + r) * nb) : nullptr;

    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int nj = (nb - b0) < 16 ? (nb - b0) : 16;
        for (int idx = tid; idx < NC * 128; idx += 256) {
            const int c = idx >> 7;
            const int blk16 = (idx >> 3) & 15;
            const int wi = idx & 7;
            if (blk16 < nj) {
                const Q81* xb = x + (size_t) c * nb + (b0 + blk16);
                s_xq[c][blk16][wi] = reinterpret_cast<const int*>(xb->qs)[wi];
                if (wi == 0) {
                    const float2 ds = __half22float2(xb->ds);
                    s_xd[c][blk16] = ds.x;
                    s_xs[c][blk16] = ds.y;
                }
            }
        }
        __syncthreads();

        if (b_lane < nj) {
            int lo0[RPW], hi0[RPW], lo1[RPW], hi1[RPW];
            float wd[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (wr[r] != nullptr) {
                    const Q40* wb = wr[r] + (b0 + b_lane);
                    wd[r] = __half2float(wb->d);
                    const uint32_t v0 = ld32_a2(wb->qs + h_lane * 8);
                    const uint32_t v1 = ld32_a2(wb->qs + h_lane * 8 + 4);
                    lo0[r] = (int) (v0 & 0x0f0f0f0fu);
                    hi0[r] = (int) ((v0 >> 4) & 0x0f0f0f0fu);
                    lo1[r] = (int) (v1 & 0x0f0f0f0fu);
                    hi1[r] = (int) ((v1 >> 4) & 0x0f0f0f0fu);
                } else {
                    lo0[r] = 0; hi0[r] = 0; lo1[r] = 0; hi1[r] = 0; wd[r] = 0.0f;
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int x0 = s_xq[c][b_lane][qi];
                const int x1 = s_xq[c][b_lane][qi + 1];
                const int x2 = s_xq[c][b_lane][qi + 4];
                const int x3 = s_xq[c][b_lane][qi + 5];
                const float xd = s_xd[c][b_lane];
                const float xs_ = -4.0f * s_xs[c][b_lane];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    int s = dot4_s8(lo0[r], x0, 0);
                    s = dot4_s8(hi0[r], x2, s);
                    s = dot4_s8(lo1[r], x1, s);
                    s = dot4_s8(hi1[r], x3, s);
                    acc[r][c] = fmaf(wd[r], fmaf(xd, (float) s, xs_), acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r0 + r < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wsum32(acc[r][c]);
                if (lane == 0) y[(size_t) c * n_out + (r0 + r)] = v;
            }
        }
    }
}

template <int RPW>
static void q40_v2_launch(const Q40* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int rpb = 8 * RPW;
    const unsigned blocks = (unsigned) ((n_out + rpb - 1) / rpb);
    switch (ncols) {
        case 1:  rdna_q40_v2_kernel<1,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2:  rdna_q40_v2_kernel<2,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3:  rdna_q40_v2_kernel<3,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4:  rdna_q40_v2_kernel<4,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5:  rdna_q40_v2_kernel<5,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6:  rdna_q40_v2_kernel<6,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 7:  rdna_q40_v2_kernel<7,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 8:  rdna_q40_v2_kernel<8,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 9:  rdna_q40_v2_kernel<9,  RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 10: rdna_q40_v2_kernel<10, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 11: rdna_q40_v2_kernel<11, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 12: rdna_q40_v2_kernel<12, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 13: rdna_q40_v2_kernel<13, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 14: rdna_q40_v2_kernel<14, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 15: rdna_q40_v2_kernel<15, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q40_v2_kernel<16, RPW><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
}

static float rdna_fp16_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct alignas(16) Iq4XsTile16 {
    uint4 qs[16];     // 256 B: 16 rows x 16 B nibbles -> 100% coalesced global_load_dwordx4
    float sc[16];     //  64 B: 16 pre-decoded FP32 scales d*(ls-32) -> 0-ULP exact, 0 scale bit-unpack
};
static_assert(sizeof(Iq4XsTile16) == 320);

struct alignas(16) Q4KTile16 {
    uint4 qs[16];     // 256 B: 16 rows x 16 B nibbles (lo=0..15, hi=16..31) -> 100% coalesced uint4
    float2 dm[16];    // 128 B: {d*sc, dmin*m} exact FP32 -> 100% coalesced float2
};
static_assert(sizeof(Q4KTile16) == 384);

struct alignas(16) Q5KTile16 {
    uint4 qs[16];     // 256 B: 16 rows x 16 B low nibbles (lo=0..15, hi=16..31) -> 100% coalesced uint4
    uint32_t qh[16];  //  64 B: 16 rows x 32-bit high 5th-bit mask -> 100% coalesced uint32_t
    float2 dm[16];    // 128 B: {d*sc, dmin*m} exact FP32 -> 100% coalesced float2
};
static_assert(sizeof(Q5KTile16) == 448);

struct DensePackedEntry {
    const void* tiles = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
};

static std::unordered_map<const void*, DensePackedEntry>& dense_packed_registry() {
    static std::unordered_map<const void*, DensePackedEntry> reg;
    return reg;
}

static int dense_packed_min_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DENSE_PACKED");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        return 0;
    }();
    return v;
}

static int iq4xs_packed_min_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_IQ4XS_PACKED");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    return v;
}

__device__ __forceinline__ uint32_t q5_hi4_bytes(uint32_t qh4) {
    return (((qh4 & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
}

// High-occupancy 16-row-tiled coalesced RDNA3 INT8 WMMA kernel for Q4_K(12), Q5_K(13), IQ4_XS(23).
// NW=1 (32t = 16 rows/CTA, ZERO __syncthreads(), 128 CTAs on n_out=2048 -> full 96-CU saturation!).
// NW=2 (64t = 32 rows/CTA, 128..384 CTAs on n_out>=4096 / fused qkv+z -> 2x LDS x-reuse + full saturation!).
template <int FMT, int NW>
__global__ void __launch_bounds__(NW * 32) rdna_dense_wmma_packed_kernel(
    const void* __restrict__ wpv, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int ncols,
    const void* __restrict__ wp2v, float* __restrict__ y2, int n_out2) {
#if STRATA_RDNA_WMMA_I8
    using TileT = typename std::conditional<FMT == 23, Iq4XsTile16,
                  typename std::conditional<FMT == 12, Q4KTile16, Q5KTile16>::type>::type;
    constexpr int NTHREADS = NW * 32;
    constexpr int ROWS_CTA = NW * 16;
    const int tid = (int) threadIdx.x;
    const int wv = (NW > 1) ? (tid >> 5) : 0;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk_out1 = n_out / ROWS_CTA;
    int bx = (int) blockIdx.x;
    const TileT* wp = static_cast<const TileT*>(wpv);
    if (wp2v != nullptr && bx >= blk_out1) {
        bx -= blk_out1;
        wp = static_cast<const TileT*>(wp2v);
        y = y2;
        n_out = n_out2;
    }
    const int rt = bx * NW + wv;
    const int row0 = rt * 16;
    const int nsb = n_in / QK;
    const int xs = n_in / 32;

    __shared__ __align__(16) int s_x[8][16][8];
    __shared__ float s_xd[8][16];
    __shared__ float s_xs[(FMT == 12 || FMT == 13) ? 8 : 1][(FMT == 12 || FMT == 13) ? 16 : 1];

    for (int idx = tid; idx < 16 * 64; idx += NTHREADS) {
        const int c = idx >> 6, j = (idx >> 3) & 7, si = idx & 7;
        if (c >= ncols) {
            s_x[j][c][si] = 0;
            if (si == 0) {
                s_xd[j][c] = 0.0f;
                if constexpr (FMT == 12 || FMT == 13) s_xs[j][c] = 0.0f;
            }
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int total_i = ncols * 64;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int idx = tid; idx < total_i; idx += NTHREADS) {
            const int c = idx >> 6, j = (idx >> 3) & 7, si = idx & 7;
            const Q81* xb = x + (size_t) c * xs + (sb * 8 + j);
            s_x[j][c][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) {
                const float2 ds = __half22float2(xb->ds);
                s_xd[j][c] = ds.x;
                if constexpr (FMT == 12 || FMT == 13) s_xs[j][c] = ds.y;
            }
        }
        if constexpr (NW > 1) __syncthreads();

        const TileT* tbase = wp + ((size_t) rt * nsb + sb) * 8u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 q = tbase[j].qs[r16];
            v4i a0, a1;
            if constexpr (FMT == 23) {
                a0 = v4i{(int) iq4_lut4(q.x & 0x0f0f0f0fu), (int) iq4_lut4(q.y & 0x0f0f0f0fu),
                         (int) iq4_lut4(q.z & 0x0f0f0f0fu), (int) iq4_lut4(q.w & 0x0f0f0f0fu)};
                a1 = v4i{(int) iq4_lut4((q.x >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((q.y >> 4) & 0x0f0f0f0fu),
                         (int) iq4_lut4((q.z >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((q.w >> 4) & 0x0f0f0f0fu)};
            } else if constexpr (FMT == 12) {
                a0 = v4i{(int) (q.x & 0x0f0f0f0fu), (int) (q.y & 0x0f0f0f0fu),
                         (int) (q.z & 0x0f0f0f0fu), (int) (q.w & 0x0f0f0f0fu)};
                a1 = v4i{(int) ((q.x >> 4) & 0x0f0f0f0fu), (int) ((q.y >> 4) & 0x0f0f0f0fu),
                         (int) ((q.z >> 4) & 0x0f0f0f0fu), (int) ((q.w >> 4) & 0x0f0f0f0fu)};
            } else {
                const uint32_t qh = tbase[j].qh[r16];
                a0 = v4i{(int) ((q.x & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 0)),
                         (int) ((q.y & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 4)),
                         (int) ((q.z & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 8)),
                         (int) ((q.w & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 12))};
                a1 = v4i{(int) (((q.x >> 4) & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 16)),
                         (int) (((q.y >> 4) & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 20)),
                         (int) (((q.z >> 4) & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 24)),
                         (int) (((q.w >> 4) & 0x0f0f0f0fu) | q5_hi4_bytes(qh >> 28))};
            }
            v4i b0 = {s_x[j][r16][0], s_x[j][r16][1], s_x[j][r16][2], s_x[j][r16][3]};
            v4i b1 = {s_x[j][r16][4], s_x[j][r16][5], s_x[j][r16][6], s_x[j][r16][7]};
            v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
            constexpr bool kASigned = (FMT == 23);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(kASigned, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(kASigned, a1, true, b1, ci, false);
            const float xd = s_xd[j][r16];
            if constexpr (FMT == 23) {
                const float f1 = tbase[j].sc[r16];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float wdk = __shfl_sync(0xffffffffu, f1, 2 * k + half);
                    acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
                }
            } else {
                const float2 dm = tbase[j].dm[r16];
                const float xsum = s_xs[j][r16];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float f1k = __shfl_sync(0xffffffffu, dm.x, 2 * k + half);
                    const float f2k = __shfl_sync(0xffffffffu, dm.y, 2 * k + half);
                    acc[k] = fmaf(f1k * xd, (float) ci[k], fmaf(-f2k, xsum, acc[k]));
                }
            }
        }
        if constexpr (NW > 1) __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            y[(size_t) r16 * n_out + (row0 + 2 * k + half)] = acc[k];
        }
    }
#else
    (void) wpv; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) wp2v; (void) y2; (void) n_out2;
#endif
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_RDNA_MMVQ", false)) return true;
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

void rdna_rawbuf_test_override(int mode) { g_rb_test.store(mode, std::memory_order_relaxed); }   // tests: -1 = the environment, 0 / 1 / 2 = the mode

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const int dense_pack_min = dense_packed_min_env();
    const int iq4xs_pack_min = iq4xs_packed_min_env();
    const int eff_pack_min = (dense_pack_min > 0 && (type == 12 || type == 13 || type == 23)) ? dense_pack_min
                           : ((iq4xs_pack_min > 0 && type == 23) ? iq4xs_pack_min : 0);
    if (eff_pack_min > 0 && ncols >= eff_pack_min && ncols <= 16 &&
        (n_out % 32) == 0 && (w2 == nullptr || (n_out2 % 32) == 0) && arch_is_gfx11_wmma()) {
        auto& reg = dense_packed_registry();
        auto it1 = reg.find(w);
        if (it1 != reg.end() && it1->second.type == type && it1->second.n_in == n_in && it1->second.n_out == n_out) {
            const void* wp2 = nullptr;
            bool ok2 = true;
            if (w2 != nullptr) {
                auto it2 = reg.find(w2v);
                if (it2 != reg.end() && it2->second.type == type && it2->second.n_in == n_in && it2->second.n_out == n_out2)
                    wp2 = it2->second.tiles;
                else
                    ok2 = false;
            }
            if (ok2) {
                const bool use_nw1 = (wp2 == nullptr && n_out <= 2048);
                if (use_nw1) {
                    const unsigned blocks = (unsigned) (n_out / 16);
                    if (type == 23) rdna_dense_wmma_packed_kernel<23, 1><<<blocks, 32, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, nullptr, nullptr, 0);
                    else if (type == 12) rdna_dense_wmma_packed_kernel<12, 1><<<blocks, 32, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, nullptr, nullptr, 0);
                    else rdna_dense_wmma_packed_kernel<13, 1><<<blocks, 32, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, nullptr, nullptr, 0);
                } else {
                    const unsigned blocks = (unsigned) ((n_out / 32) + (wp2 ? (n_out2 / 32) : 0));
                    if (type == 23) rdna_dense_wmma_packed_kernel<23, 2><<<blocks, 64, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, wp2, y2, n_out2);
                    else if (type == 12) rdna_dense_wmma_packed_kernel<12, 2><<<blocks, 64, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, wp2, y2, n_out2);
                    else rdna_dense_wmma_packed_kernel<13, 2><<<blocks, 64, 0, s>>>(it1->second.tiles, x, y, n_in, n_out, ncols, wp2, y2, n_out2);
                }
                return true;
            }
        }
    }
    static const int iq4xs_wmma_min = [] {
        const char* v = std::getenv("STRATA_RDNA_IQ4XS_WMMA");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (iq4xs_wmma_min > 0 && type == 23 && ncols >= iq4xs_wmma_min && arch_is_gfx11_wmma() &&
        (w2 == nullptr || (n_out % 64) == 0)) {
        const unsigned blocks = (unsigned) ((n_out + 63) / 64 + (w2 ? (n_out2 + 63) / 64 : 0));
        rdna_iq4xs_wmma_kernel<<<blocks, 128, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
        return true;
    }
    static const int iq4xs_v2_mode = [] {
        const char* v = std::getenv("STRATA_RDNA_IQ4XS_V2");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (iq4xs_v2_mode > 0 && type == 23 && ((n_in / QK) & 1) == 0 && ncols >= 1 && ncols <= 16) {
        const int rpw = (iq4xs_v2_mode >= 2 && (w2 == nullptr || (n_out % 16) == 0)) ? 2 : 1;
        if (rpw == 2) iq4xs_v2_launch<2>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        else iq4xs_v2_launch<1>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        return true;
    }
    static const int wide_mode = [] {
        const char* v = std::getenv("STRATA_RDNA_MMVQ_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (wide_mode >= 3 && (type == 12 || type == 13) && ncols <= 5 && ((n_in / QK) & 1) == 0) {
        if (type == 12) kq_v3_launch_slice<12>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        else kq_v3_launch_slice<13>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        return true;
    }
    if (wide_mode >= 1 && (type == 12 || type == 13 || type == 23)) {
        const bool fastmin = (wide_mode >= 2);
        if (type == 12) {
            if (fastmin) kq_launch_slice<12, true>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
            else kq_launch_slice<12, false>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        } else if (type == 13) {
            if (fastmin) kq_launch_slice<13, true>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
            else kq_launch_slice<13, false>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        } else {
            kq_launch_slice<23, false>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2);
        }
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                // #12265: in-place packed Q8_0 matrices store split qs/d planes (not raw 34-byte GGUF blocks);
                // decline so native_q8_0_mmvq falls through to q8_packed_mmvq.
                if (w2 != nullptr || (type == 8 && native_q8_0_is_inplace(wb))) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq_strided(const void* w, const void* xq, float* y, int n_in, int n_out, int ld_y, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16 || ld_y < n_out) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    static const int wide_mode = [] {
        const char* v = std::getenv("STRATA_RDNA_MMVQ_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (wide_mode >= 3 && ncols <= 4 && ((n_in / QK) & 1) == 0) {
        switch (ncols) {
            case 1:  rdna_q6k_v3_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 2:  rdna_q6k_v3_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 3:  rdna_q6k_v3_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            default: rdna_q6k_v3_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
        }
        return true;
    }
    if (wide_mode >= 1) {
        switch (ncols) {
            case 1:  rdna_q6k_kernel<1> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 2:  rdna_q6k_kernel<2> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 3:  rdna_q6k_kernel<3> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 4:  rdna_q6k_kernel<4> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 5:  rdna_q6k_kernel<5> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 6:  rdna_q6k_kernel<6> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 7:  rdna_q6k_kernel<7> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 8:  rdna_q6k_kernel<8> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 9:  rdna_q6k_kernel<9> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 10: rdna_q6k_kernel<10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 11: rdna_q6k_kernel<11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 12: rdna_q6k_kernel<12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 13: rdna_q6k_kernel<13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 14: rdna_q6k_kernel<14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 15: rdna_q6k_kernel<15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            default: rdna_q6k_kernel<16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
        }
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * ld_y;
        if (const int rb = rdna_rawbuf_mode()) {   // STRATA_HIP_RAW_BUFFER_WEIGHTS
            switch (nc) {
#define STRATA_Q6K_RB_STRIDED(N) case N: if (rb == 2) rdna_q6k_rb_kernel<N, (N <= 2 ? 5 : N <= 4 ? 3 : 2), 2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); \
                                         else rdna_q6k_rb_kernel<N, (N <= 2 ? 5 : N <= 4 ? 3 : 2), 1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
                STRATA_Q6K_RB_STRIDED(1) STRATA_Q6K_RB_STRIDED(2) STRATA_Q6K_RB_STRIDED(3) STRATA_Q6K_RB_STRIDED(4)
                STRATA_Q6K_RB_STRIDED(5) STRATA_Q6K_RB_STRIDED(6) STRATA_Q6K_RB_STRIDED(7)
                default: STRATA_Q6K_RB_STRIDED(8)
#undef STRATA_Q6K_RB_STRIDED
            }
            continue;
        }
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, nullptr, nullptr, 0, ld_y); break;
        }
    }
    return true;
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    static const int wide_mode = [] {
        const char* v = std::getenv("STRATA_RDNA_MMVQ_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (wide_mode >= 3 && ncols <= 4 && ((n_in / QK) & 1) == 0) {
        switch (ncols) {
            case 1:  rdna_q6k_v3_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 2:  rdna_q6k_v3_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 3:  rdna_q6k_v3_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            default: rdna_q6k_v3_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        }
        return true;
    }
    if (wide_mode >= 1) {
        switch (ncols) {
            case 1:  rdna_q6k_kernel<1> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 2:  rdna_q6k_kernel<2> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 3:  rdna_q6k_kernel<3> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 4:  rdna_q6k_kernel<4> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 5:  rdna_q6k_kernel<5> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 6:  rdna_q6k_kernel<6> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 7:  rdna_q6k_kernel<7> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 8:  rdna_q6k_kernel<8> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 9:  rdna_q6k_kernel<9> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 10: rdna_q6k_kernel<10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 11: rdna_q6k_kernel<11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 12: rdna_q6k_kernel<12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 13: rdna_q6k_kernel<13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 14: rdna_q6k_kernel<14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 15: rdna_q6k_kernel<15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            default: rdna_q6k_kernel<16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        }
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        if (const int rb = rdna_rawbuf_mode()) {   // STRATA_HIP_RAW_BUFFER_WEIGHTS
            switch (nc) {
#define STRATA_Q6K_RB(N) case N: if (rb == 2) rdna_q6k_rb_kernel<N, (N <= 2 ? 5 : N <= 4 ? 3 : 2), 2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); \
                                 else rdna_q6k_rb_kernel<N, (N <= 2 ? 5 : N <= 4 ? 3 : 2), 1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
                STRATA_Q6K_RB(1) STRATA_Q6K_RB(2) STRATA_Q6K_RB(3) STRATA_Q6K_RB(4) STRATA_Q6K_RB(5) STRATA_Q6K_RB(6) STRATA_Q6K_RB(7)
                default: STRATA_Q6K_RB(8)
#undef STRATA_Q6K_RB
            }
            continue;
        }
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    // #12265: on <= 20 GiB HIP cards (#11641) or under STRATA_Q8_INPLACE=1, eligible Q8_0 dense matrices are
    // repacked in-place as split qs/d planes; raw-block WMMA readers must decline so q8_packed_mmvq serves them.
    if (!rdna_q6k_enabled() || native_q8_0_is_inplace(w)) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q80_dpp_pair_mmvq(const void* w1, const void* w2, const void* xq, float* y1, float* y2,
                            int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool pair_wide = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_PAIR_WIDE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (!pair_wide || ncols < 9 || ncols > 16 || (n_in % 32) != 0 || n_out <= 0 || (n_out % 8) != 0) return false;
    const auto* a = static_cast<const Q80*>(w1);
    const auto* b = static_cast<const Q80*>(w2);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((2 * n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 9:  rdna_q80_dpp_pair_kernel<9> <<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 10: rdna_q80_dpp_pair_kernel<10><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 11: rdna_q80_dpp_pair_kernel<11><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 12: rdna_q80_dpp_pair_kernel<12><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 13: rdna_q80_dpp_pair_kernel<13><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 14: rdna_q80_dpp_pair_kernel<14><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        case 15: rdna_q80_dpp_pair_kernel<15><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
        default: rdna_q80_dpp_pair_kernel<16><<<blocks, 256, 0, s>>>(a, b, x, y1, y2, n_in, n_out); break;
    }
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || native_q8_0_is_inplace(w) || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

bool rdna_q40_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q40");
        const char* h = std::getenv("STRATA_HEAD_Q4");
        return (v && v[0] == '1') || (h && h[0] == '1');
    }();
    if (!on || !rdna_q6k_enabled() || ncols < 1 || ncols > 16 || (n_in % 32) != 0 || n_out <= 0) return false;
    static const int q40_v2_mode = [] {
        const char* v = std::getenv("STRATA_RDNA_Q40_V2");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (q40_v2_mode > 0 && ncols >= 1 && ncols <= 16) {
        if (q40_v2_mode >= 2) q40_v2_launch<2>(static_cast<const Q40*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols, (cudaStream_t) stream);
        else q40_v2_launch<1>(static_cast<const Q40*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols, (cudaStream_t) stream);
        return true;
    }
    static const int q40_wmma_min = [] {
        const char* v = std::getenv("STRATA_RDNA_Q40_WMMA");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    if (q40_wmma_min > 0 && ncols >= q40_wmma_min && arch_is_gfx11_wmma()) {
        const unsigned blocks = (unsigned) ((n_out + 63) / 64);
        rdna_q40_wmma_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
            static_cast<const Q40*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
        return true;
    }
    const auto* wb = static_cast<const Q40*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    (void) xs;
    switch (ncols) {
        case 1:  rdna_q40_dpp_kernel<1> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2:  rdna_q40_dpp_kernel<2> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3:  rdna_q40_dpp_kernel<3> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4:  rdna_q40_dpp_kernel<4> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5:  rdna_q40_dpp_kernel<5> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6:  rdna_q40_dpp_kernel<6> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 7:  rdna_q40_dpp_kernel<7> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 8:  rdna_q40_dpp_kernel<8> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 9:  rdna_q40_dpp_kernel<9> <<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 10: rdna_q40_dpp_kernel<10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 11: rdna_q40_dpp_kernel<11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 12: rdna_q40_dpp_kernel<12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 13: rdna_q40_dpp_kernel<13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 14: rdna_q40_dpp_kernel<14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 15: rdna_q40_dpp_kernel<15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q40_dpp_kernel<16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

bool rdna_dense_packed_enabled() {
    return (dense_packed_min_env() > 0 || iq4xs_packed_min_env() > 0) && arch_is_gfx11_wmma();
}

bool rdna_dense_packed_supported(int ggml_type) {
    if (dense_packed_min_env() > 0) return ggml_type == 12 || ggml_type == 13 || ggml_type == 23;
    if (iq4xs_packed_min_env() > 0) return ggml_type == 23;
    return false;
}

std::size_t rdna_dense_packed_bytes(int ggml_type, int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0 || (n_in % QK) != 0 || (n_out % 16) != 0) return 0;
    const std::size_t nt = (std::size_t) (n_out / 16) * (std::size_t) (n_in / QK) * 8u;
    if (ggml_type == 23) return nt * sizeof(Iq4XsTile16);
    if (ggml_type == 12) return nt * sizeof(Q4KTile16);
    if (ggml_type == 13) return nt * sizeof(Q5KTile16);
    return 0;
}

void rdna_dense_pack_host(int ggml_type, const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* src = static_cast<const uint8_t*>(gguf_blocks);
    const int nsb = n_in / QK;
    const int ntiles = n_out / 16;
    if (ggml_type == 23) {
        auto* dst = static_cast<Iq4XsTile16*>(out);
        for (int rt = 0; rt < ntiles; ++rt) {
            for (int sb = 0; sb < nsb; ++sb) {
                Iq4XsTile16* t8 = dst + ((std::size_t) rt * nsb + sb) * 8u;
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* b = src + ((std::size_t) (rt * 16 + r) * nsb + sb) * 136u;
                    uint16_t d16 = 0, sh = 0;
                    std::memcpy(&d16, b + 0, 2);
                    std::memcpy(&sh, b + 2, 2);
                    const float d = rdna_fp16_to_f32_host(d16);
                    for (int j = 0; j < 8; ++j) {
                        const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                        t8[j].sc[r] = d * (float) (ls - 32);
                        std::memcpy(&t8[j].qs[r], b + 8 + 16 * j, 16);
                    }
                }
            }
        }
    } else if (ggml_type == 12) {
        auto* dst = static_cast<Q4KTile16*>(out);
        for (int rt = 0; rt < ntiles; ++rt) {
            for (int sb = 0; sb < nsb; ++sb) {
                Q4KTile16* t8 = dst + ((std::size_t) rt * nsb + sb) * 8u;
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* b = src + ((std::size_t) (rt * 16 + r) * nsb + sb) * 144u;
                    uint16_t d16 = 0, dm16 = 0;
                    std::memcpy(&d16, b + 0, 2);
                    std::memcpy(&dm16, b + 2, 2);
                    const float d = rdna_fp16_to_f32_host(d16);
                    const float dmin = rdna_fp16_to_f32_host(dm16);
                    const uint8_t* sb8 = b + 4;
                    for (int j = 0; j < 8; ++j) {
                        int sc, m;
                        if (j < 4) { sc = sb8[j] & 63; m = sb8[j + 4] & 63; }
                        else { sc = (sb8[j + 4] & 0xF) | ((sb8[j - 4] >> 6) << 4);
                               m  = (sb8[j + 4] >> 4)  | ((sb8[j]     >> 6) << 4); }
                        t8[j].dm[r] = float2{d * (float) sc, dmin * (float) m};
                        const uint8_t* qs = b + 16 + (j >> 1) * 32;
                        const int sh = 4 * (j & 1);
                        uint8_t packed16[16];
                        for (int i = 0; i < 16; ++i)
                            packed16[i] = (uint8_t) (((qs[i] >> sh) & 0xf) | (((qs[16 + i] >> sh) & 0xf) << 4));
                        std::memcpy(&t8[j].qs[r], packed16, 16);
                    }
                }
            }
        }
    } else if (ggml_type == 13) {
        auto* dst = static_cast<Q5KTile16*>(out);
        for (int rt = 0; rt < ntiles; ++rt) {
            for (int sb = 0; sb < nsb; ++sb) {
                Q5KTile16* t8 = dst + ((std::size_t) rt * nsb + sb) * 8u;
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* b = src + ((std::size_t) (rt * 16 + r) * nsb + sb) * 176u;
                    uint16_t d16 = 0, dm16 = 0;
                    std::memcpy(&d16, b + 0, 2);
                    std::memcpy(&dm16, b + 2, 2);
                    const float d = rdna_fp16_to_f32_host(d16);
                    const float dmin = rdna_fp16_to_f32_host(dm16);
                    const uint8_t* sb8 = b + 4;
                    const uint8_t* qh_src = b + 16;
                    for (int j = 0; j < 8; ++j) {
                        int sc, m;
                        if (j < 4) { sc = sb8[j] & 63; m = sb8[j + 4] & 63; }
                        else { sc = (sb8[j + 4] & 0xF) | ((sb8[j - 4] >> 6) << 4);
                               m  = (sb8[j + 4] >> 4)  | ((sb8[j]     >> 6) << 4); }
                        t8[j].dm[r] = float2{d * (float) sc, dmin * (float) m};
                        const uint8_t* qs = b + 48 + (j >> 1) * 32;
                        const int sh = 4 * (j & 1);
                        uint8_t packed16[16];
                        for (int i = 0; i < 16; ++i)
                            packed16[i] = (uint8_t) (((qs[i] >> sh) & 0xf) | (((qs[16 + i] >> sh) & 0xf) << 4));
                        std::memcpy(&t8[j].qs[r], packed16, 16);
                        uint32_t qh_mask = 0u;
                        for (int idx = 0; idx < 32; ++idx)
                            if ((qh_src[idx] >> j) & 1u) qh_mask |= (1u << idx);
                        t8[j].qh[r] = qh_mask;
                    }
                }
            }
        }
    }
}

void rdna_dense_packed_register(int ggml_type, const void* gguf_weights, const void* packed, int n_in, int n_out) {
    if (!gguf_weights || !packed) return;
    dense_packed_registry()[gguf_weights] = DensePackedEntry{packed, ggml_type, n_in, n_out};
}

void rdna_dense_packed_unregister(const void* gguf_weights) {
    dense_packed_registry().erase(gguf_weights);
}

bool rdna_iq4xs_packed_enabled() { return rdna_dense_packed_enabled(); }
std::size_t rdna_iq4xs_packed_bytes(int n_in, int n_out) { return rdna_dense_packed_bytes(23, n_in, n_out); }
void rdna_iq4xs_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    rdna_dense_pack_host(23, gguf_blocks, out, n_in, n_out);
}
void rdna_iq4xs_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    rdna_dense_packed_register(23, gguf_weights, packed, n_in, n_out);
}
void rdna_iq4xs_packed_unregister(const void* gguf_weights) { rdna_dense_packed_unregister(gguf_weights); }

#else

void rdna_rawbuf_test_override(int) {}
bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq_strided(const void*, const void*, float*, int, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_pair_mmvq(const void*, const void*, const void*, float*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q40_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_dense_packed_enabled() { return false; }
bool rdna_dense_packed_supported(int) { return false; }
std::size_t rdna_dense_packed_bytes(int, int, int) { return 0; }
void rdna_dense_pack_host(int, const void*, void*, int, int) {}
void rdna_dense_packed_register(int, const void*, const void*, int, int) {}
void rdna_dense_packed_unregister(const void*) {}
bool rdna_iq4xs_packed_enabled() { return false; }
std::size_t rdna_iq4xs_packed_bytes(int, int) { return 0; }
void rdna_iq4xs_pack_host(const void*, void*, int, int) {}
void rdna_iq4xs_packed_register(const void*, const void*, int, int) {}
void rdna_iq4xs_packed_unregister(const void*) {}

#endif

}  // namespace strata::kernels
