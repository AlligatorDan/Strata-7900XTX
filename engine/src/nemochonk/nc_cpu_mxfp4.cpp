// engine/src/nemochonk/nc_cpu_mxfp4.cpp - Baseline-ISA CPU expert coordinator with runtime AVX-512 / AVX2 / ARM64 NEON / scalar dispatch + Strata S_K gemm_sk_q8_1.
#include "nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>

#include <cerrno>
#include <set>
#include <string>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace strata::nemochonk {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

bool nc_cpu_has_avx2() noexcept {
#if defined(NC_HAVE_AVX2_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    bool avx     = (regs[2] & (1 << 28)) != 0;
    bool f16c    = (regs[2] & (1 << 29)) != 0;
    bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !f16c || !fma) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
#else
    return false;
#endif
}

bool nc_cpu_has_avx512() noexcept {
#if defined(NC_HAVE_AVX512_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx     = (regs[2] & (1 << 28)) != 0;
    const bool f16c    = (regs[2] & (1 << 29)) != 0;
    const bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !f16c || !fma) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    // Require XMM (1) + YMM (2) + opmask (5) + ZMM_Hi256 (6) + Hi16_ZMM (7) = 0xE6
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(regs, 7, 0);
    // Require AVX512F (16) + AVX512DQ (17) + AVX512BW (30) + AVX512VL (31)
    constexpr unsigned int kAvx512Mask = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (static_cast<unsigned int>(regs[1]) & kAvx512Mask) == kAvx512Mask;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
#else
    return false;
#endif
}

bool nc_cpu_has_avx512_vnni() noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (!nc_cpu_has_avx512()) return false;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, 7, 0);
    return (static_cast<unsigned int>(regs[2]) & (1u << 11)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
#else
    return false;
#endif
}

Mxfp4IsaMode nc_select_mxfp4_isa() noexcept {
    const char* env = std::getenv("STRATA_NC_AVX512");
    if (env && *env) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "avx2") == 0) {
            return nc_cpu_has_avx2() ? Mxfp4IsaMode::AVX2 : Mxfp4IsaMode::Fallback;
        }
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "f32") == 0) {
            if (nc_cpu_has_avx512()) return Mxfp4IsaMode::AVX512_F32;
            return nc_cpu_has_avx2() ? Mxfp4IsaMode::AVX2 : Mxfp4IsaMode::Fallback;
        }
        if (std::strcmp(env, "2") == 0 || std::strcmp(env, "vnni") == 0) {
            if (nc_cpu_has_avx512_vnni()) return Mxfp4IsaMode::AVX512_VNNI;
            if (nc_cpu_has_avx512()) return Mxfp4IsaMode::AVX512_F32;
            return nc_cpu_has_avx2() ? Mxfp4IsaMode::AVX2 : Mxfp4IsaMode::Fallback;
        }
        if (std::strcmp(env, "3") == 0 || std::strcmp(env, "hybrid") == 0) {
            if (nc_cpu_has_avx512_vnni()) return Mxfp4IsaMode::AVX512_HYBRID;
            if (nc_cpu_has_avx512()) return Mxfp4IsaMode::AVX512_F32;
            return nc_cpu_has_avx2() ? Mxfp4IsaMode::AVX2 : Mxfp4IsaMode::Fallback;
        }
    }
    // Measured faster on Zen 5 (AVX-512 F32 for decode T<=6 + Fused AVX-512 VNNI for prefill T>=8);
    // override via STRATA_NC_AVX512=0|1|2|3|avx2|f32|vnni|hybrid.
    if (nc_cpu_has_avx512_vnni()) return Mxfp4IsaMode::AVX512_HYBRID;
    if (nc_cpu_has_avx512()) return Mxfp4IsaMode::AVX512_F32;
    if (nc_cpu_has_avx2()) return Mxfp4IsaMode::AVX2;
    return Mxfp4IsaMode::Fallback;
}

const char* active_mxfp4_cpu_isa() noexcept {
    switch (nc_select_mxfp4_isa()) {
        case Mxfp4IsaMode::AVX512_HYBRID: return "avx512-hyb";
        case Mxfp4IsaMode::AVX512_VNNI:   return "avx512-vnni";
        case Mxfp4IsaMode::AVX512_F32:    return "avx512-f32";
        case Mxfp4IsaMode::AVX2:          return "avx2-fma";
        case Mxfp4IsaMode::Fallback:      break;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
    return "scalar";
#endif
}

static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

static inline float nc_e8m0_half_scalar(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = (e == 1) ? 0x00400000u : (static_cast<uint32_t>(e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static void mxfp4_w2_colmajor_1tok_dispatch(Mxfp4IsaMode mode,
                                            const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                            const float* inter, int I, float weight, float* dst128) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (mode >= Mxfp4IsaMode::AVX512_F32) {
        nc_mxfp4_w2_colmajor_1tok_avx512_impl(w2_piece_packed, w2_piece_scale, inter, I, weight, dst128);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (mode == Mxfp4IsaMode::AVX2) {
        nc_mxfp4_w2_colmajor_1tok_avx2_impl(w2_piece_packed, w2_piece_scale, inter, I, weight, dst128);
        return;
    }
#endif
    static constexpr float kE2M1_2x[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
    };
    const int nb = I >> 5;
    float acc[128] = {};
    for (int b = 0; b < nb; ++b) {
        const float* xb = inter + (b << 5);
        uint32_t mask = 0u;
        for (int k = 0; k < 32; ++k) if (xb[k] != 0.0f) mask |= (1u << k);
        if (!mask) continue;
        float blk[128] = {};
        const uint8_t* bp = w2_piece_packed + static_cast<size_t>(b) * 32u * 64u;
        const uint8_t* sb = w2_piece_scale  + static_cast<size_t>(b) * 128u;
        for (int k = 0; k < 32; ++k) {
            if ((mask & (1u << k)) == 0u) continue;
            const float a = xb[k];
            const uint8_t* cp = bp + static_cast<size_t>(k) * 64u;
            for (int r = 0; r < 64; ++r) {
                const uint8_t v = cp[r];
                blk[r]      += a * kE2M1_2x[v & 0x0Fu];
                blk[64 + r] += a * kE2M1_2x[v >> 4];
            }
        }
        for (int r = 0; r < 128; ++r) acc[r] += blk[r] * nc_e8m0_half_scalar(sb[r]);
    }
    for (int r = 0; r < 128; ++r) dst128[r] += acc[r] * weight;
}

static void mxfp4_w2_colmajor_multi_tok_dispatch(Mxfp4IsaMode mode,
                                                 const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                                 const float* const* inter_ptrs, const float* weights,
                                                 const int* tok_ids, int cnt, int I, int H,
                                                 int piece_row0, float* my_out) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (mode >= Mxfp4IsaMode::AVX512_F32) {
        nc_mxfp4_w2_colmajor_multi_tok_avx512_impl(w2_piece_packed, w2_piece_scale,
                                                   inter_ptrs, weights, tok_ids, cnt, I, H, piece_row0, my_out);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (mode == Mxfp4IsaMode::AVX2) {
        nc_mxfp4_w2_colmajor_multi_tok_avx2_impl(w2_piece_packed, w2_piece_scale,
                                                 inter_ptrs, weights, tok_ids, cnt, I, H, piece_row0, my_out);
        return;
    }
#endif
    for (int m = 0; m < cnt; ++m) {
        mxfp4_w2_colmajor_1tok_dispatch(mode, w2_piece_packed, w2_piece_scale,
                                        inter_ptrs[m], I, weights[m],
                                        my_out + static_cast<size_t>(tok_ids[m]) * static_cast<size_t>(H) + piece_row0);
    }
}

static inline strata::quant::sk::SkCode fmt_to_sk(ExpertFmt f) noexcept {
    using strata::quant::sk::SkCode;
    if (f == ExpertFmt::S4_K) return SkCode::S4_K;
    if (f == ExpertFmt::S3_K) return SkCode::S3_K;
    return SkCode::S2_K;
}

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if defined(__aarch64__) || defined(_M_ARM64)
static float mxfp4_dot_f32_neon(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* x, int K) noexcept {
    static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kLut2x);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const int n_blocks = K >> 5;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float32x4_t vs = vdupq_n_f32(0.5f * e8m0_to_f32(e));
        const uint8x16_t raw = vld1q_u8(packed_row + (b << 4));
        const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int8x16x2_t zipped = vzipq_s8(lo, hi);
        const float* xb = x + (b << 5);
        auto accum16 = [&](int8x16_t q16, const float* xp) {
            int16x8_t s0 = vmovl_s8(vget_low_s8(q16));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q16));
            float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xp + 0));
            b0 = vmlaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xp + 4));
            float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xp + 8));
            b1 = vmlaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xp + 12));
            acc0 = vmlaq_f32(acc0, b0, vs);
            acc1 = vmlaq_f32(acc1, b1, vs);
        };
        accum16(zipped.val[0], xb + 0);
        accum16(zipped.val[1], xb + 16);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static float mxfp4_dot_f32_scalar(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = e8m0_to_f32(scale_row[b]);
        if (sc == 0.0f) continue;
        float bacc = 0.0f;
        const uint8_t* pb = packed_row + (b << 4);
        const float* xb = x + (b << 5);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = pb[j];
            bacc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += bacc * sc;
    }
    return total;
}

float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (nc_select_mxfp4_isa() >= Mxfp4IsaMode::AVX512_F32) {
        return nc_mxfp4_dot_f32_avx512_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        return nc_mxfp4_dot_f32_avx2_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return mxfp4_dot_f32_neon(packed_row, scale_row, x, K);
#else
    return mxfp4_dot_f32_scalar(packed_row, scale_row, x, K);
#endif
}

static inline void mxfp4_gemv_4rows(
    Mxfp4IsaMode mode,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const float* x, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (mode >= Mxfp4IsaMode::AVX512_F32) {
        nc_mxfp4_gemv_4rows_avx512_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (mode == Mxfp4IsaMode::AVX2) {
        nc_mxfp4_gemv_4rows_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)mode;
#endif
    for (int r = 0; r < 4; ++r) {
        out4[r] = mxfp4_dot_f32_avx2(packed_base + (size_t)r * packed_stride,
                                     scale_base + (size_t)r * scale_stride, x, K);
    }
}

static inline void mxfp4_row_multi_tok(
    Mxfp4IsaMode mode,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (mode >= Mxfp4IsaMode::AVX512_F32) {
        nc_mxfp4_row_multi_tok_avx512_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (mode == Mxfp4IsaMode::AVX2) {
        nc_mxfp4_row_multi_tok_avx2_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)mode;
#endif
    for (int m = 0; m < cnt; ++m) {
        out_m[m] = mxfp4_dot_f32_avx2(packed_row, scale_row, x_ptrs[m], K);
    }
}


// ---- Portable scalar K-quant activation quantizer & dot fallbacks (used on non-AVX2 / ARM64) ----
namespace {

inline void quant_f32_to_q8_1_scalar(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        int sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            float r = xb[i] * id;
            if (r > 127.0f) r = 127.0f;
            if (r < -127.0f) r = -127.0f;
            int q = (int)std::nearbyintf(r);
            out[b].qs[i] = (int8_t)q;
            sum_q += q;
        }
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
}

inline void kquant_row_multi_tok_scalar(NcQuantType qt, const uint8_t* row,
                                        const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                        float* out_m) noexcept {
    float acc[8] = {};
    if (qt == NcQuantType::Q4_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 144u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        i0 += (int)(v & 15u) * (int)a0.qs[l];
                        i1 += (int)(v >> 4)  * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q5_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 176u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
                        int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
                        i0 += q0 * (int)a0.qs[l];
                        i1 += q1 * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q6_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 210u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 208));
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = p + 64 * n;
                const uint8_t* qh = p + 128 + 32 * n;
                for (int l = 0; l < 32; ++l) {
                    q[128 * n + l +  0] = (int8_t)(((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    q[128 * n + l + 32] = (int8_t)(((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    q[128 * n + l + 64] = (int8_t)(((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    q[128 * n + l + 96] = (int8_t)(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q3_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc_raw = p + 96;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 108));
            int sc[16];
            for (int t = 0; t < 16; ++t) {
                int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
                int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                for (int k = 0; k < 4; ++k) {
                    for (int l = 0; l < 32; ++l) {
                        int lo = (qs[32 * n + l] >> (2 * k)) & 3;
                        int hb = (hm[l] >> (4 * n + k)) & 1;
                        q[128 * n + 32 * k + l] = (int8_t)(hb ? lo : (lo - 4));
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 34u;
            const float dw = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)(int8_t)p[2 + l] * (int)a.qs[l];
                acc[m] += (dw * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ2_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 66u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux0 = nc_dq::rd_u32(qs + ib32 * 8);
                const uint32_t aux1 = nc_dq::rd_u32(qs + ib32 * 8 + 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 74u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = nc_dq::rd_u16(qs + (ib32 * 4 + l) * 2);
                    const uint64_t grid = iq::iq2xs_grid[q16 & 511u];
                    const uint8_t signs = iq::ksigns_iq2xs[q16 >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 98u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux1 = nc_dq::rd_u32(sc + ib32 * 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l]];
                    const uint32_t g1 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((signs & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::Q2_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 84u;
            const uint8_t* sc = p;
            const uint8_t* qs = p + 16;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 80));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 82));
            int8_t q[256];
            int is = 0;
            for (int n = 0; n < 2; ++n) {
                const uint8_t* qptr = qs + 32 * n;
                for (int shift = 0; shift < 8; shift += 2) {
                    for (int l = 0; l < 16; ++l) {
                        q[128 * n + 16 * shift + l]      = (int8_t)((qptr[l] >> shift) & 3u);
                        q[128 * n + 16 * shift + 16 + l] = (int8_t)((qptr[l + 16] >> shift) & 3u);
                    }
                    is += 2;
                }
            }
            (void)is;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    const uint8_t s0 = sc[2 * b], s1 = sc[2 * b + 1];
                    int lo16 = 0, hi16 = 0, sum_a_lo = 0, sum_a_hi = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                        sum_a_lo += (int)a[b].qs[l];
                        sum_a_hi += (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (d * ((float)(s0 & 15u) * (float)lo16 + (float)(s1 & 15u) * (float)hi16)
                                        - dmin * ((float)(s0 >> 4) * (float)sum_a_lo + (float)(s1 >> 4) * (float)sum_a_hi));
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 82u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* signs = qs + 32;
            const uint8_t* qh = p + 66;
            const uint8_t* sc = p + 74;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)(qh[ib32] >> (2 * l)) & 3u) << 8);
                    const uint64_t grid = iq::iq2s_grid[gidx];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* signs = p + 74;
            const uint8_t* sc = p + 106;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t sc4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                db[ib32] = d * (1.0f + 2.0f * (float)sc4);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = (uint32_t)qs[ib32 * 8 + 2 * l]     | (((uint32_t)(qh[ib32] >> (2 * l))     & 1u) << 8);
                    const uint32_t i1 = (uint32_t)qs[ib32 * 8 + 2 * l + 1] | (((uint32_t)(qh[ib32] >> (2 * l + 1)) & 1u) << 8);
                    const uint32_t g0 = iq::iq3s_grid[i0];
                    const uint32_t g1 = iq::iq3s_grid[i1];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((sbyte & iq::kmask_iq2xs[j])     ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ4_NL) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[32];
            for (int j = 0; j < 16; ++j) {
                q[j]      = iq::kvalues_iq4nl[qs[j] & 15u];
                q[j + 16] = iq::kvalues_iq4nl[qs[j] >> 4];
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)q[l] * (int)a.qs[l];
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ4_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 136u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint16_t sh = nc_dq::rd_u16(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            int8_t q[256];
            float dl[8];
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                dl[ib] = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qv = qs[16 * ib + j];
                    q[32 * ib + j]      = iq::kvalues_iq4nl[qv & 15u];
                    q[32 * ib + 16 + j] = iq::kvalues_iq4nl[qv >> 4];
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (dl[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 50u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 34;
            int8_t q[256];
            float dl[8], delta[8];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhv = nc_dq::rd_u16(qh + ib * 2);
                dl[ib] = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
                delta[ib] = (qhv & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
                    const uint64_t grid = iq::iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += dl[b] * (a[b].d * (float)dot + delta[b] * a[b].s);
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_M) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 56u;
            const uint8_t* qs = p;
            const uint8_t* qh = p + 32;
            const uint16_t sc[4] = { nc_dq::rd_u16(p + 48), nc_dq::rd_u16(p + 50), nc_dq::rd_u16(p + 52), nc_dq::rd_u16(p + 54) };
            const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                  ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = nc_dq::fp16_to_f32(scale_u16);
            int8_t q[256];
            float dl[16], delta[32];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sc_ib = (uint16_t)(sc[ib >> 1] >> (6 * (ib & 1)));
                dl[2 * ib]     = d * (float)(2 * (sc_ib & 7u) + 1);
                dl[2 * ib + 1] = d * (float)(2 * ((sc_ib >> 3) & 7u) + 1);
                const uint8_t qh0 = qh[2 * ib], qh1 = qh[2 * ib + 1];
                const uint32_t idx[4] = {
                    (uint32_t)qs[4 * ib + 0] | (((uint32_t)qh0 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 1] | (((uint32_t)qh0 << 4) & 0x700u),
                    (uint32_t)qs[4 * ib + 2] | (((uint32_t)qh1 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 3] | (((uint32_t)qh1 << 4) & 0x700u)
                };
                delta[4 * ib + 0] = (qh0 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 1] = (qh0 & 0x80u) ? -0.125f : 0.125f;
                delta[4 * ib + 2] = (qh1 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 3] = (qh1 & 0x80u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    for (int hf = 0; hf < 2; ++hf) {
                        int d0 = 0, d1 = 0, sa0 = 0, sa1 = 0;
                        const int off0 = 32 * b + hf * 16;
                        for (int j = 0; j < 8; ++j) {
                            d0 += (int)q[off0 + j]     * (int)a[b].qs[hf * 16 + j];
                            d1 += (int)q[off0 + 8 + j] * (int)a[b].qs[hf * 16 + 8 + j];
                            sa0 += (int)a[b].qs[hf * 16 + j];
                            sa1 += (int)a[b].qs[hf * 16 + 8 + j];
                        }
                        const float dlt = dl[2 * b + hf] * a[b].d;
                        acc[m] += dlt * ((float)(d0 + d1) + delta[4 * b + 2 * hf] * (float)sa0 + delta[4 * b + 2 * hf + 1] * (float)sa1);
                    }
                }
            }
        }
    } else if (qt == NcQuantType::Q4_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += ((int)(qs[j] & 15u) - 8) * (int)a.qs[j] + ((int)(qs[j] >> 4) - 8) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q4_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 20u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* qs = p + 4;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += (int)(qs[j] & 15u) * (int)a.qs[j] + (int)(qs[j] >> 4) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    } else if (qt == NcQuantType::Q5_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 22u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint32_t qh = nc_dq::rd_u32(p + 2);
            const uint8_t* qs = p + 6;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q5_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 24u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint32_t qh = nc_dq::rd_u32(p + 4);
            const uint8_t* qs = p + 8;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u));
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u));
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

}  // namespace

void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (nc_select_mxfp4_isa() >= Mxfp4IsaMode::AVX512_F32) {
        nc_quant_f32_to_q8_1_avx512_impl(x, out, K);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        nc_quant_f32_to_q8_1_avx2_impl(x, out, K);
        return;
    }
#endif
    quant_f32_to_q8_1_scalar(x, out, K);
}

void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        switch (qt) {
            case NcQuantType::Q4_K: nc_q4k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q6_K: nc_q6k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q5_K: nc_q5k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q3_K: nc_q3k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q8_0: nc_q8_0_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            default: break;
        }
    }
#endif
    kquant_row_multi_tok_scalar(qt, row, act_ptrs, cnt, K, out_m);
}

float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept {
    const NcCpuActQ8_1* ptrs[1] = { act };
    float out = 0.0f;
    nc_kquant_row_multi_tok_cpu(qt, row, ptrs, 1, K, &out);
    return out;
}

#if defined(__linux__)
namespace {

// The logical CPUs in this process's affinity mask, or an empty list if it cannot be read.
std::vector<int> affinity_cpus() {
    std::vector<int> cpus;
    long n = std::max<long>(sysconf(_SC_NPROCESSORS_CONF), CPU_SETSIZE);
    for (int attempt = 0; attempt < 6; ++attempt, n *= 2) {   // EINVAL: the kernel's mask is wider, grow the set
        cpu_set_t* set = CPU_ALLOC(n);
        if (set == nullptr) break;
        const size_t bytes = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(bytes, set);
        const int rc = sched_getaffinity(0, bytes, set);
        const int err = errno;
        if (rc == 0) {
            for (long c = 0; c < n; ++c)
                if (CPU_ISSET_S(c, bytes, set)) cpus.push_back(static_cast<int>(c));
        }
        CPU_FREE(set);
        if (rc == 0 || err != EINVAL) break;
    }
    return cpus;
}

}  // namespace
#endif

#if defined(_WIN32)
namespace {

bool win_pin_current_thread(int lp) noexcept {
    if (lp < 0) return false;
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(lp / 64);
    ga.Mask = static_cast<KAFFINITY>(1ULL << (lp % 64));
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}

// Discover Windows physical cores (primary LP of each core first, then SMT siblings).
// Mirrors engine/src/kernels/cpu/pool.cpp:349-474 & 867-889 using GetLogicalProcessorInformationEx.
std::vector<int> win_discover_cpu_order(bool one_l3, int* out_phys_cores, int* out_total_usable) {
    std::vector<int> order;
    int phys = 0;
    int usable = 0;

    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool limited = (GetActiveProcessorGroupCount() == 1) &&
                         (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0);

    // Optional L3/CCD filter (e.g., stay on CCD0 on dual-CCD Ryzen 9 9900X)
    std::vector<int> l3_filter;
    if (one_l3) {
        DWORD clen = 0;
        GetLogicalProcessorInformationEx(RelationCache, nullptr, &clen);
        if (clen > 0) {
            std::vector<char> cbuf(clen);
            if (GetLogicalProcessorInformationEx(
                    RelationCache,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cbuf.data()),
                    &clen)) {
                DWORD best_bytes = 0;
                for (DWORD off = 0; off < clen;) {
                    const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(cbuf.data() + off);
                    if (e->Size == 0 || off + e->Size > clen) break;
                    if (e->Relationship == RelationCache && e->Cache.Level == 3 && e->Cache.CacheSize > best_bytes) {
                        std::vector<int> dom;
                        const GROUP_AFFINITY& g = e->Cache.GroupMask;
                        for (int bit = 0; bit < 64; ++bit) {
                            if ((g.Mask & (KAFFINITY(1) << bit)) &&
                                (!limited || (g.Group == 0 && (proc_mask & (DWORD_PTR(1) << bit))))) {
                                dom.push_back(static_cast<int>(g.Group * 64 + bit));
                            }
                        }
                        if (!dom.empty()) {
                            best_bytes = e->Cache.CacheSize;
                            l3_filter = std::move(dom);
                        }
                    }
                    off += e->Size;
                }
            }
        }
    }

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            struct CoreDesc {
                uint8_t eff = 0;
                std::vector<int> lps;
            };
            std::vector<CoreDesc> cores;
            for (DWORD off = 0; off < len;) {
                const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (e->Size == 0 || off + e->Size > len) break;
                if (e->Relationship == RelationProcessorCore) {
                    CoreDesc cd;
                    cd.eff = e->Processor.EfficiencyClass;
                    for (WORD gidx = 0; gidx < e->Processor.GroupCount; ++gidx) {
                        const GROUP_AFFINITY& g = e->Processor.GroupMask[gidx];
                        for (int bit = 0; bit < 64; ++bit) {
                            if (g.Mask & (KAFFINITY(1) << bit)) {
                                if (!limited || (g.Group == 0 && (proc_mask & (DWORD_PTR(1) << bit)))) {
                                    const int lp = static_cast<int>(g.Group * 64 + bit);
                                    ++usable;
                                    if (l3_filter.empty() ||
                                        std::find(l3_filter.begin(), l3_filter.end(), lp) != l3_filter.end()) {
                                        cd.lps.push_back(lp);
                                    }
                                }
                            }
                        }
                    }
                    if (!cd.lps.empty()) cores.push_back(std::move(cd));
                }
                off += e->Size;
            }
            // Hybrid CPUs: P-cores first, stable order within each class
            std::stable_sort(cores.begin(), cores.end(),
                             [](const CoreDesc& a, const CoreDesc& b) { return a.eff > b.eff; });
            phys = static_cast<int>(cores.size());
            order.reserve(static_cast<size_t>(usable > 0 ? usable : phys));
            // Reserve core 0 for Windows interrupts/DPCs and the GPU host thread (mirrors pool.cpp:430 skip_first).
            // Place cores 1..N-1 first, then core 0, then SMT siblings of cores 1..N-1, then core 0's sibling last.
            const size_t start = (cores.size() > 1) ? 1u : 0u;
            for (size_t i = start; i < cores.size(); ++i) order.push_back(cores[i].lps[0]);
            if (start == 1u) order.push_back(cores[0].lps[0]);
            for (size_t i = start; i < cores.size(); ++i) {
                for (size_t s = 1; s < cores[i].lps.size(); ++s) order.push_back(cores[i].lps[s]);
            }
            if (start == 1u) {
                for (size_t s = 1; s < cores[0].lps.size(); ++s) order.push_back(cores[0].lps[s]);
            }
        }
    }

    if (out_phys_cores) *out_phys_cores = phys;
    if (out_total_usable) *out_total_usable = usable;
    return order;
}

}  // namespace
#endif

int nc_physical_cpu_count() {
#if defined(_WIN32)
    int phys = 0, usable = 0;
    (void)win_discover_cpu_order(false, &phys, &usable);
    if (phys > 0) return phys;
#elif defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) {
        std::set<std::pair<int, int>> cores;
        auto read_sysfs_int = [](const std::string& p, int& out) -> bool {
            FILE* f = std::fopen(p.c_str(), "r");
            if (!f) return false;
            int v = -1;
            const bool ok = (std::fscanf(f, "%d", &v) == 1);
            std::fclose(f);
            if (ok) out = v;
            return ok;
        };
        for (int cpu : cpus) {
            int pkg = 0, core = 0;
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
            if (read_sysfs_int(base + "physical_package_id", pkg) &&
                read_sysfs_int(base + "core_id", core)) {
                cores.insert({pkg, core});
            }
        }
        if (!cores.empty()) return static_cast<int>(cores.size());
    }
#endif
    return nc_usable_cpu_count();
}

int nc_usable_cpu_count() {
#if defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) return static_cast<int>(cpus.size());
#elif defined(_WIN32)
    int phys = 0, usable = 0;
    (void)win_discover_cpu_order(false, &phys, &usable);
    if (usable > 0) return usable;
    const DWORD active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (active > 0) return static_cast<int>(active);
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

// hardware_concurrency() counts every online CPU, including those a container cpuset or taskset forbids. The
// pool's workers spin while they wait, so more workers than allowed CPUs is very costly (a 15-CPU cpuset on a
// 32-thread host: 30 threads, decode at ~34 instead of ~80 tok/s). On Linux, size the pool from the affinity mask:
// keep three logical CPUs free for the engine thread, async coordinator, and OS while preserving SMT memory-latency
// hiding on multi-channel DDR4/DDR5 workstations (measured +10.5% to +13.6% faster prefill on 12c/24t Threadripper
// vs capping to physical cores - 1).
int nc_auto_cpu_threads() {
#if defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) {
        const int n = static_cast<int>(cpus.size());
        return std::max(1, n - 3);
    }
#elif defined(_WIN32)
    const char* phys_env = std::getenv("STRATA_NC_CPU_PHYS_AUTO");
    const char* one_l3_env = std::getenv("STRATA_NC_CPU_ONE_L3");
    const bool one_l3 = one_l3_env && one_l3_env[0] == '1';
    if ((phys_env && phys_env[0] == '1') || one_l3) {
        int phys = 0, usable = 0;
        (void)win_discover_cpu_order(one_l3, &phys, &usable);
        if (phys > 0) {
            // Reserve core 0 for Windows interrupts/DPCs and the GPU host thread (measured +21..56% faster on 12C Zen 5).
            return (!one_l3 && phys > 2) ? (phys - 1) : phys;
        }
    }
#endif
    const int hc = nc_usable_cpu_count();
    return std::max(1, hc > 4 ? hc - 2 : hc);   // previous default (non-Linux, or the mask could not be read)
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads) {
    mxfp4_mode_ = nc_select_mxfp4_isa();
    use_avx2_ = (mxfp4_mode_ != Mxfp4IsaMode::Fallback);
    phys_cpus_ = std::max(1, nc_physical_cpu_count());
    if (num_threads <= 0) {
        num_threads_ = nc_auto_cpu_threads();
    } else {
        num_threads_ = std::max(1, num_threads);
    }
    active_threads_ = num_threads_;
#if defined(_WIN32)
    // On Windows with >=6 physical cores + SMT, reserve Core 0 for WDDM/OS interrupts AND reserve
    // the last physical core exclusively for the spinning GPU/HTTP host thread (hipStreamSynchronize),
    // giving phys-2 symmetric decode workers with zero LP preemption and zero SMT contention.
    // Measured on 12c/24t Ryzen 9 9900X + RX 7900 XTX (32K): eliminates 2.8x quantum cliff and lifts
    // B=3 +21.8% (116->147 tok/s), B=4 +8.8% (162->181.6 tok/s), pp32K +6.0% (2,870->3,057 tok/s).
    decode_workers_ = (num_threads_ > phys_cpus_ && phys_cpus_ >= 6)
        ? (phys_cpus_ - 2)
        : ((num_threads_ > phys_cpus_ && phys_cpus_ > 2) ? (phys_cpus_ - 1) : num_threads_);
#else
    decode_workers_ = (num_threads_ > phys_cpus_ && phys_cpus_ > 2) ? (phys_cpus_ - 1) : num_threads_;
#endif
    if (const char* dc_env = std::getenv("STRATA_NC_CPU_DECODE_CORES"); dc_env && dc_env[0]) {
        const int req = std::atoi(dc_env);
        if (req >= 1) decode_workers_ = std::min(num_threads_, req);
    }
#if defined(_WIN32)
    const char* pin_env = std::getenv("STRATA_NC_CPU_PIN");
    const char* one_l3_env = std::getenv("STRATA_NC_CPU_ONE_L3");
    const bool one_l3 = one_l3_env && one_l3_env[0] == '1';
    // Default ON on Windows so decode workers 0..phys-2 stay on distinct physical cores (core 0 free for GPU/WDDM)
    const bool pin_on = one_l3 || (!pin_env || !pin_env[0] || pin_env[0] != '0');
    if (pin_on) {
        int phys = 0, usable = 0;
        pin_cpus_ = win_discover_cpu_order(one_l3, &phys, &usable);
        if (!pin_cpus_.empty()) {
            pin_enabled_ = true;
            // Core 0 was reserved free of decode workers (cores 1..phys-1 take pin_cpus_[0..phys-2]);
            // pin_cpus_.back() is Core 0's SMT sibling (e.g. CPU 1 on 9900X, unused by decode AND prefill)
            // or Core 0's sole LP on non-SMT CPUs. Pinning the GPU/HTTP host thread here prevents Windows
            // from parking hipStreamSynchronize's busy-spin on a decode worker's SMT sibling (e.g. Core 11).
            if (!one_l3 && phys > 2) {
                host_cpu_ = pin_cpus_.back();
            }
            if (one_l3 && num_threads <= 0 && phys > 0 && num_threads_ > phys) {
                num_threads_ = phys;
                decode_workers_ = num_threads_;
            }
        }
    }
#endif
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
    async_thread_ = std::thread([this]() { async_loop(); });
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    wait_groups_async();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(worker_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    worker_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(smt_mu_);
        smt_epoch_.fetch_add(1, std::memory_order_release);
    }
    smt_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_epoch_.fetch_add(1, std::memory_order_release);
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

void CpuMxfp4Pool::pin_current_thread_as_worker0() const noexcept {
#if defined(_WIN32)
    if (pin_enabled_ && !pin_cpus_.empty()) {
        win_pin_current_thread(pin_cpus_[0]);
    }
#endif
}

void CpuMxfp4Pool::pin_current_thread_as_host() const noexcept {
#if defined(_WIN32)
    // STRATA_NC_PIN_HOST (default 2 on Windows when a spare physical core is reserved, else 0):
    //   0 = off (unpinned; Windows can co-schedule on a decode worker LP!)
    //   1 = pin host to reserved Core 0 LP (host_cpu_)
    //   2 = pin host to dedicated spare physical core (e.g. Core 11 CPU 23 when decode_workers_ < phys_cpus_-1)
    //   3 = exclusion mask: allow any LP EXCEPT decode workers 0..decode_workers_-1 (prevents LP preemption)
    const char* env = std::getenv("STRATA_NC_PIN_HOST");
    int mode = (decode_workers_ > 0 && decode_workers_ < phys_cpus_ - 1) ? 2 : 0;
    if (env && env[0]) mode = std::atoi(env);
    if (mode <= 0) return;
    if (!pin_enabled_ || pin_cpus_.empty()) return;
    if (mode == 3) {
        DWORD_PTR proc_mask = 0, sys_mask = 0;
        if (GetActiveProcessorGroupCount() == 1 &&
            GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0) {
            DWORD_PTR dec_mask = 0;
            const int n_dec = std::min(decode_workers_, static_cast<int>(pin_cpus_.size()));
            for (int i = 0; i < n_dec; ++i) {
                if (pin_cpus_[static_cast<size_t>(i)] >= 0 && pin_cpus_[static_cast<size_t>(i)] < 64) {
                    dec_mask |= (DWORD_PTR(1) << pin_cpus_[static_cast<size_t>(i)]);
                }
            }
            const DWORD_PTR host_mask = proc_mask & ~dec_mask;
            if (host_mask != 0) {
                GROUP_AFFINITY ga{};
                ga.Group = 0;
                ga.Mask = static_cast<KAFFINITY>(host_mask);
                (void)SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
            }
        }
        return;
    }
    int target = host_cpu_;
    if (mode == 2 && decode_workers_ > 0 && decode_workers_ < phys_cpus_ - 1) {
        // pin_cpus_[0..phys-2] = Cores 1..N-1 T0, pin_cpus_[phys-1] = Core 0 T0,
        // pin_cpus_[phys..2*phys-2] = Cores 1..N-1 T1.
        // Thus the SMT sibling of spare physical core pin_cpus_[decode_workers_] is at
        // pin_cpus_[phys_cpus_ + decode_workers_] (e.g. CPU 23 = Core 11 T1 on 9900X:
        // ZERO decode workers on Core 11 AND ZERO prefill workers on LP 23!).
        const size_t smt_idx = static_cast<size_t>(phys_cpus_ + decode_workers_);
        if (smt_idx < pin_cpus_.size()) {
            target = pin_cpus_[smt_idx];
        } else if (static_cast<size_t>(decode_workers_) < pin_cpus_.size()) {
            target = pin_cpus_[static_cast<size_t>(decode_workers_)];
        }
    }
    if (target >= 0) {
        win_pin_current_thread(target);
    }
#endif
}

void CpuMxfp4Pool::async_loop() {
    pin_current_thread_as_worker0();
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = async_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= std::chrono::milliseconds(5)) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(async_mu_);
                async_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                async_cv_.wait(lk, [&]() {
                    return async_epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                async_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
                   async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_);
        async_done_.store(true, std::memory_order_release);
    }
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) {
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    async_done_.store(false, std::memory_order_release);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::wait_groups_async() {
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
#if defined(_WIN32)
    if (pin_enabled_ && !pin_cpus_.empty()) {
        win_pin_current_thread(pin_cpus_[static_cast<size_t>(tid) % pin_cpus_.size()]);
    }
#endif
    const bool is_smt = (tid >= decode_workers_);
    static const int kDecodeSpinIters = []() {
        const char* v = std::getenv("STRATA_NC_CPU_DECODE_SPIN");
        if (!v || !v[0]) return 2000;
        const int n = std::atoi(v);
        return (n > 0) ? n : 2000;
    }();
    auto& my_epoch    = is_smt ? smt_epoch_    : epoch_;
    auto& my_sleeping = is_smt ? smt_sleeping_ : sleeping_workers_;
    auto& my_mu       = is_smt ? smt_mu_       : worker_mu_;
    auto& my_cv       = is_smt ? smt_cv_       : worker_cv_;
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = my_epoch.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            const int spin_iters = is_smt ? 200 : kDecodeSpinIters;
            for (int spin = 0; spin < spin_iters; ++spin) {
                cur = my_epoch.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                const auto max_yield = is_smt ? std::chrono::milliseconds(1) : std::chrono::milliseconds(5);
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = my_epoch.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= max_yield) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(my_mu);
                my_sleeping.fetch_add(1, std::memory_order_seq_cst);
                my_cv.wait(lk, [&]() {
                    return my_epoch.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                my_sleeping.fetch_sub(1, std::memory_order_relaxed);
                cur = my_epoch.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_single_range(tid);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMxfp4Pool::run_single_range(int tid) {
    if (tid >= active_threads_) return;
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 0) {
        constexpr int TILE = 64;
        const int tiles_per_grp = (I + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        const int w_batch = (total_work >= active_threads_ * 8) ? 4 : ((total_work >= active_threads_ * 4) ? 2 : 1);
        std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
        std::vector<float> sk_tile_out;
        int w_cur = 0, w_end = 0;
        while (true) {
            if (w_cur >= w_end) {
                w_cur = next_work_.fetch_add(w_batch, std::memory_order_relaxed);
                if (w_cur >= total_work) break;
                w_end = std::min(w_cur + w_batch, total_work);
            }
            const int w = w_cur++;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, I);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int* grp_toks = grp.tokens();
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
#if defined(NC_HAVE_AVX512_TU)
                const bool use_vnni_here = (cnt == 1) ? use_vnni_mxfp4_1tok_ : use_vnni_mxfp4_multi_;
                if (use_vnni_here) {
                    const size_t kq_per_H = static_cast<size_t>(H >> 5);
                    const size_t kq_per_I = static_cast<size_t>(I >> 5);
                    const int nrows = r1 - r0;
                    if (cnt == 1) {
                        float tile_out[TILE];
                        nc_mxfp4_tile_1tok_avx512_vnni_impl(
                            grp.w1_packed + static_cast<size_t>(r0) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r0) * w1_sstride, w1_sstride,
                            kq_x_q8_.data() + static_cast<size_t>(grp_toks[0]) * kq_per_H,
                            H, nrows, tile_out);
                        for (int j = 0; j < nrows; ++j) {
                            tile_out[j] = clamped_relu2_scalar(tile_out[j], cur_clamp_);
                        }
                        if (has_kq_groups_ || grp.w2_colmajor) {
                            std::memcpy(inter_buf_.data() + static_cast<size_t>(ioff) * I + r0,
                                        tile_out, static_cast<size_t>(nrows) * sizeof(float));
                        }
                        if (!grp.w2_colmajor) {
                            // Fuse Q8_1 quantization while tile_out is hot in L1d (eliminates Phase 2 barrier!)
                            nc_quant_f32_to_q8_1_avx512_impl(
                                tile_out,
                                kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I + static_cast<size_t>(r0 >> 5),
                                nrows);
                        }
                    } else {
                        // Sub-tile tokens in 8-wide register batches INSIDE the 64-row W1 tile (25.5 KB):
                        // t0=0 pulls W1 tile from DDR5 into L1d/L2; t0=8,16,... reuse W1 at 100% cache hit!
                        for (int t0 = 0; t0 < cnt; t0 += 8) {
                            const int tc = std::min(8, cnt - t0);
                            const NcCpuActQ8_1* act_ptrs[8];
                            for (int m = 0; m < tc; ++m) {
                                act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp_toks[t0 + m]) * kq_per_H;
                            }
                            float tile_out[TILE * 8];
                            if (tc == 1) {
                                nc_mxfp4_tile_1tok_avx512_vnni_impl(
                                    grp.w1_packed + static_cast<size_t>(r0) * w1_pstride, w1_pstride,
                                    grp.w1_scale  + static_cast<size_t>(r0) * w1_sstride, w1_sstride,
                                    act_ptrs[0], H, nrows, tile_out);
                            } else {
                                nc_mxfp4_tile_multi_tok_avx512_vnni_impl(
                                    grp.w1_packed + static_cast<size_t>(r0) * w1_pstride, w1_pstride,
                                    grp.w1_scale  + static_cast<size_t>(r0) * w1_sstride, w1_sstride,
                                    act_ptrs, tc, H, nrows, tile_out);
                            }
                            float tok_act[TILE];
                            for (int m = 0; m < tc; ++m) {
                                for (int j = 0; j < nrows; ++j) {
                                    tok_act[j] = clamped_relu2_scalar(tile_out[j * tc + m], cur_clamp_);
                                }
                                if (has_kq_groups_ || grp.w2_colmajor) {
                                    std::memcpy(inter_buf_.data() + static_cast<size_t>(ioff + t0 + m) * I + r0,
                                                tok_act, static_cast<size_t>(nrows) * sizeof(float));
                                }
                                if (!grp.w2_colmajor) {
                                    nc_quant_f32_to_q8_1_avx512_impl(
                                        tok_act,
                                        kq_inter_q8_.data() + static_cast<size_t>(ioff + t0 + m) * kq_per_I + static_cast<size_t>(r0 >> 5),
                                        nrows);
                                }
                            }
                        }
                    }
                } else
#endif
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp_toks[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            mxfp4_mode_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, o4);
                        dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                        dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                        dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                        dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
#if defined(NC_HAVE_AVX512_TU)
                        if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                            v = nc_mxfp4_dot_f32_avx512_impl(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                                             grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H);
                        } else
#endif
                        {
                            v = mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                                   grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H);
                        }
                        dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                    }
                } else {
                    for (int t0 = 0; t0 < cnt; t0 += 8) {
                        const int tc = std::min(8, cnt - t0);
                        const float* x_ptrs[8];
                        for (int m = 0; m < tc; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp_toks[t0 + m]) * H;
                        float om[8];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok(
                                mxfp4_mode_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                x_ptrs, tc, H, om);
                            for (int m = 0; m < tc; ++m) {
                                inter_buf_[static_cast<size_t>(ioff + t0 + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                            }
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w1_qtype, H);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                for (int t0 = 0; t0 < cnt; t0 += 8) {
                    const int tc = std::min(8, cnt - t0);
                    const NcCpuActQ8_1* act_ptrs[8];
                    for (int m = 0; m < tc; ++m) {
                        act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp_toks[t0 + m]) * kq_per_H;
                    }
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        nc_kquant_row_multi_tok_cpu(grp.w1_qtype, grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, tc, H, om);
                        for (int m = 0; m < tc; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + t0 + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                        }
                    }
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp_toks[0]) * q8_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                        dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                    }
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp_toks[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                    }
                }
            }
        }
    } else if (p == 2) {
        const size_t kq_per_I = static_cast<size_t>(I >> 5);
        while (true) {
            int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_total_group_toks_) break;
            nc_quant_f32_to_q8_1_cpu(
                inter_buf_.data() + static_cast<size_t>(idx) * I,
                kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
        }
    } else if (p == 4) {
#if defined(NC_HAVE_AVX512_TU)
        // Fused 1-expert-per-worker AVX-512 VNNI prefill path:
        // Zero kq_inter_q8_ DDR5 round-trip, zero W2 PackedQ8Acts re-packing, AVX-512 clamped ReLU^2!
        const size_t kq_per_H = static_cast<size_t>(H >> 5);
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        uint64_t* my_dirty = use_dirty_tls_ ? (tls_dirty_.data() + static_cast<size_t>(tid) * tls_dirty_words_) : nullptr;
        if (my_dirty) {
            std::memset(my_dirty, 0, tls_dirty_words_ * sizeof(uint64_t));
        } else {
            std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));
        }
        void* my_scratch = tls_fused_scratch_.data() + static_cast<size_t>(tid) * tls_fused_stride_;
        while (true) {
            int g_i = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (g_i >= n_groups) break;
            const int ord = (static_cast<size_t>(g_i) < grp_order_.size()) ? grp_order_[static_cast<size_t>(g_i)] : g_i;
            const auto& grp = cur_groups_[ord];
            const int* toks = grp.tokens();
            if (my_dirty) {
                for (int m = 0; m < grp.count; ++m) {
                    const int tok = toks[m];
                    const size_t w = static_cast<size_t>(tok) >> 6;
                    const uint64_t bit = 1ULL << (tok & 63);
                    if ((my_dirty[w] & bit) == 0u) {
                        my_dirty[w] |= bit;
                        std::memset(my_out + static_cast<size_t>(tok) * static_cast<size_t>(H), 0,
                                    static_cast<size_t>(H) * sizeof(float));
                    }
                }
            }
            if (grp.w2_colmajor && (H & 127) == 0) {
                nc_mxfp4_expert_fused_colmajor_avx512_impl(
                    grp.w1_packed, w1_pstride, grp.w1_scale, w1_sstride,
                    grp.w2_packed, grp.w2_scale,
                    kq_x_q8_.data(), kq_per_H,
                    toks, grp.weights(), grp.count,
                    H, I, cur_clamp_, my_out, my_scratch, tls_fused_stride_);
            } else {
                nc_mxfp4_expert_fused_avx512_vnni_impl(
                    grp.w1_packed, w1_pstride, grp.w1_scale, w1_sstride,
                    grp.w2_packed, w2_pstride, grp.w2_scale, w2_sstride,
                    kq_x_q8_.data(), kq_per_H,
                    toks, grp.weights(), grp.count,
                    H, I, cur_clamp_, my_out, my_scratch, tls_fused_stride_);
            }
        }
#endif
    } else if (p == 3) {
        // Parallel bit-exact reduction of tls_out_ across active_threads_ (identical t=0..active_threads_-1 order)
        const size_t out_elems = static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        const size_t nt = static_cast<size_t>(active_threads_);
        if (use_dirty_tls_) {
            // Dirty-bitmask sparse reduction: sum ONLY workers that touched token `tok` (cuts ~70% merge DDR5 traffic!)
            const size_t t_span = (static_cast<size_t>(cur_n_tokens_) + nt - 1u) / nt;
            const size_t t0 = static_cast<size_t>(tid) * t_span;
            const size_t t1 = std::min(static_cast<size_t>(cur_n_tokens_), t0 + t_span);
            const float* srcs[64];
            for (size_t tok = t0; tok < t1; ++tok) {
                const size_t w = tok >> 6;
                const uint64_t bit = 1ULL << (tok & 63u);
                float* dst = cur_out_ + tok * static_cast<size_t>(H);
                int n_s = 0;
                for (int t = 0; t < active_threads_; ++t) {
                    if ((tls_dirty_[static_cast<size_t>(t) * tls_dirty_words_ + w] & bit) != 0u) {
                        srcs[n_s++] = tls_out_.data() + static_cast<size_t>(t) * out_elems + tok * static_cast<size_t>(H);
                        if (n_s == 64) {
#if defined(NC_HAVE_AVX512_TU)
                            if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                                nc_f32_add_ptrs_avx512_impl(dst, srcs, n_s, static_cast<size_t>(H));
                            } else
#endif
                            {
                                for (int s = 0; s < n_s; ++s) {
                                    for (int h = 0; h < H; ++h) dst[h] += srcs[s][h];
                                }
                            }
                            n_s = 0;
                        }
                    }
                }
                if (n_s > 0) {
#if defined(NC_HAVE_AVX512_TU)
                    if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                        nc_f32_add_ptrs_avx512_impl(dst, srcs, n_s, static_cast<size_t>(H));
                    } else
#endif
                    {
                        for (int s = 0; s < n_s; ++s) {
                            for (int h = 0; h < H; ++h) dst[h] += srcs[s][h];
                        }
                    }
                }
            }
            return;
        }
        const size_t span = (out_elems + nt - 1u) / nt;
        const size_t i0 = static_cast<size_t>(tid) * span;
        const size_t i1 = std::min(out_elems, i0 + span);
        if (i0 < i1) {
#if defined(NC_HAVE_AVX512_TU)
            if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                nc_f32_reduce_add_avx512_impl(cur_out_ + i0, tls_out_.data() + i0, out_elems,
                                              active_threads_, i1 - i0);
                return;
            }
#endif
            for (int t = 0; t < active_threads_; ++t) {
                const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
                for (size_t i = i0; i < i1; ++i) cur_out_[i] += src[i];
            }
        }
    } else {
        if (all_w2_colmajor_ && (H & 127) == 0 && (I & 31) == 0) {
            // Phase 13A: Piece-blocked Split-64 column-major W2 decode (128-row pieces = 64B/col cache lines, exact ReLU^2 zero-skip!)
            const int n_pieces = H >> 7;
            const int total_work = n_groups * n_pieces;
            const size_t piece_pstride = static_cast<size_t>(I) * 64u;
            const size_t piece_sstride = static_cast<size_t>(I >> 5) * 128u;
            float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
            std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));

            const float* inter_ptrs_buf[64];
            while (true) {
                const int w = next_work_.fetch_add(1, std::memory_order_relaxed);
                if (w >= total_work) break;
                const int g_i = w / n_pieces;
                const int pc  = w % n_pieces;
                const auto& grp = cur_groups_[g_i];
                const int cnt = grp.count;
                const int* grp_toks = grp.tokens();
                const float* grp_wts = grp.weights();
                const int ioff = grp_inter_off_[g_i];
                const uint8_t* p_pack = grp.w2_packed + static_cast<size_t>(pc) * piece_pstride;
                const uint8_t* p_scl  = grp.w2_scale  + static_cast<size_t>(pc) * piece_sstride;
                const int r0 = pc * 128;
                if (cnt == 1) {
                    const float* inter = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    mxfp4_w2_colmajor_1tok_dispatch(
                        mxfp4_mode_, p_pack, p_scl, inter, I, grp_wts[0],
                        my_out + static_cast<size_t>(grp_toks[0]) * static_cast<size_t>(H) + r0);
                } else {
                    for (int t0 = 0; t0 < cnt; t0 += 64) {
                        const int tc = std::min(64, cnt - t0);
                        for (int m = 0; m < tc; ++m) {
                            inter_ptrs_buf[m] = inter_buf_.data() + static_cast<size_t>(ioff + t0 + m) * I;
                        }
                        mxfp4_w2_colmajor_multi_tok_dispatch(
                            mxfp4_mode_, p_pack, p_scl, inter_ptrs_buf, grp_wts + t0, grp_toks + t0,
                            tc, I, H, r0, my_out);
                    }
                }
            }
            return;
        }
        constexpr int TILE = 32;
        const int tiles_per_grp = (H + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));

        std::vector<float> rot_tmp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;
        const int w_batch = (total_work >= active_threads_ * 4) ? 2 : 1;
        int w_cur = 0, w_end = 0;

        while (true) {
            if (w_cur >= w_end) {
                w_cur = next_work_.fetch_add(w_batch, std::memory_order_relaxed);
                if (w_cur >= total_work) break;
                w_end = std::min(w_cur + w_batch, total_work);
            }
            const int w = w_cur++;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, H);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int* grp_toks = grp.tokens();
            const float* grp_wts = grp.weights();
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
                if (grp.w2_colmajor && (H & 127) == 0 && (I & 31) == 0) {
                    if ((r0 & 127) != 0) continue;
                    const int pc = r0 >> 7;
                    const size_t piece_pstride = static_cast<size_t>(I) * 64u;
                    const size_t piece_sstride = static_cast<size_t>(I >> 5) * 128u;
                    const uint8_t* p_pack = grp.w2_packed + static_cast<size_t>(pc) * piece_pstride;
                    const uint8_t* p_scl  = grp.w2_scale  + static_cast<size_t>(pc) * piece_sstride;
                    if (cnt == 1) {
                        const float* inter = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                        mxfp4_w2_colmajor_1tok_dispatch(
                            mxfp4_mode_, p_pack, p_scl, inter, I, grp_wts[0],
                            my_out + static_cast<size_t>(grp_toks[0]) * static_cast<size_t>(H) + r0);
                    } else {
                        const float* inter_ptrs_buf[64];
                        for (int t0 = 0; t0 < cnt; t0 += 64) {
                            const int tc = std::min(64, cnt - t0);
                            for (int m = 0; m < tc; ++m) {
                                inter_ptrs_buf[m] = inter_buf_.data() + static_cast<size_t>(ioff + t0 + m) * I;
                            }
                            mxfp4_w2_colmajor_multi_tok_dispatch(
                                mxfp4_mode_, p_pack, p_scl, inter_ptrs_buf, grp_wts + t0, grp_toks + t0,
                                tc, I, H, r0, my_out);
                        }
                    }
                    continue;
                }
#if defined(NC_HAVE_AVX512_TU)
                const bool use_vnni_here = (cnt == 1) ? use_vnni_mxfp4_1tok_ : use_vnni_mxfp4_multi_;
                if (use_vnni_here) {
                    const size_t kq_per_I = static_cast<size_t>(I >> 5);
                    const int nrows = r1 - r0;
                    if (cnt == 1) {
                        float tile_out[TILE];
                        nc_mxfp4_tile_1tok_avx512_vnni_impl(
                            grp.w2_packed + static_cast<size_t>(r0) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r0) * w2_sstride, w2_sstride,
                            kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I,
                            I, nrows, tile_out);
                        float* dst = my_out + static_cast<size_t>(grp_toks[0]) * H + r0;
                        const float wt = grp_wts[0];
                        for (int j = 0; j < nrows; ++j) dst[j] += tile_out[j] * wt;
                    } else {
                        // Sub-tile tokens in 8-wide register batches INSIDE the 32-row W2 tile (68 KB):
                        // t0=0 pulls W2 tile from DDR5 into 1 MB L2; t0=8,16,... reuse W2 from L2 while
                        // compact 36 KB PackedQ8Acts fits in Zen 5's 48 KB L1d!
                        for (int t0 = 0; t0 < cnt; t0 += 8) {
                            const int tc = std::min(8, cnt - t0);
                            const NcCpuActQ8_1* act_ptrs[8];
                            for (int m = 0; m < tc; ++m) {
                                act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + t0 + m) * kq_per_I;
                            }
                            float tile_out[TILE * 8];
                            if (tc == 1) {
                                nc_mxfp4_tile_1tok_avx512_vnni_impl(
                                    grp.w2_packed + static_cast<size_t>(r0) * w2_pstride, w2_pstride,
                                    grp.w2_scale  + static_cast<size_t>(r0) * w2_sstride, w2_sstride,
                                    act_ptrs[0], I, nrows, tile_out);
                            } else {
                                nc_mxfp4_tile_multi_tok_avx512_vnni_impl(
                                    grp.w2_packed + static_cast<size_t>(r0) * w2_pstride, w2_pstride,
                                    grp.w2_scale  + static_cast<size_t>(r0) * w2_sstride, w2_sstride,
                                    act_ptrs, tc, I, nrows, tile_out);
                            }
                            for (int j = 0; j < nrows; ++j) {
                                const int r = r0 + j;
                                for (int m = 0; m < tc; ++m) {
                                    my_out[static_cast<size_t>(grp_toks[t0 + m]) * H + r] +=
                                        tile_out[j * tc + m] * grp_wts[t0 + m];
                                }
                            }
                        }
                    }
                } else
#endif
                if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = my_out + static_cast<size_t>(grp_toks[0]) * H;
                    const float wt = grp_wts[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            mxfp4_mode_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        float v = 0.0f;
#if defined(NC_HAVE_AVX512_TU)
                        if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                            v = nc_mxfp4_dot_f32_avx512_impl(grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                                             grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I);
                        } else
#endif
                        {
                            v = mxfp4_dot_f32_avx2(grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                                   grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I);
                        }
                        dst[r] += v * wt;
                    }
                } else {
                    for (int t0 = 0; t0 < cnt; t0 += 8) {
                        const int tc = std::min(8, cnt - t0);
                        const float* x_ptrs[8];
                        for (int m = 0; m < tc; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + t0 + m) * I;
                        float om[8];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok(
                                mxfp4_mode_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                x_ptrs, tc, I, om);
                            for (int m = 0; m < tc; ++m) {
                                my_out[static_cast<size_t>(grp_toks[t0 + m]) * H + r] += om[m] * grp_wts[t0 + m];
                            }
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                for (int t0 = 0; t0 < cnt; t0 += 8) {
                    const int tc = std::min(8, cnt - t0);
                    const NcCpuActQ8_1* act_ptrs[8];
                    for (int m = 0; m < tc; ++m) {
                        act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + t0 + m) * kq_per_I;
                    }
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, tc, I, om);
                        for (int m = 0; m < tc; ++m) {
                            my_out[static_cast<size_t>(grp_toks[t0 + m]) * H + r] += om[m] * grp_wts[t0 + m];
                        }
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = my_out + static_cast<size_t>(grp_toks[0]) * H;
                    const float wt = grp_wts[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = my_out + static_cast<size_t>(grp_toks[m]) * H + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp_wts[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) return;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;
    // Decode/verify (T<=8) is DDR5-bandwidth-bound -> cap to physical decode_workers_ to avoid SMT contention;
    // Prefill (T>8) is AVX-512 VNNI compute-bound -> unleash all SMT workers (+30% measured on Zen 5!).
    if (n_tokens <= 8 && decode_workers_ < num_threads_) {
        active_threads_ = decode_workers_;
    } else {
        active_threads_ = num_threads_;
    }

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    has_sk_groups_ = false;
    has_kq_groups_ = false;
    has_mxfp4_groups_ = false;
    has_w2_colmajor_ = false;
    all_w2_colmajor_ = (n_groups > 0);
    bool has_mxfp4_1tok = false;
    bool has_mxfp4_multi = false;
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        total_toks += groups[g].count;
        if (groups[g].fmt == ExpertFmt::KQUANT) {
            has_kq_groups_ = true;
            all_w2_colmajor_ = false;
        } else if (groups[g].fmt == ExpertFmt::MXFP4) {
            has_mxfp4_groups_ = true;
            if (groups[g].w2_colmajor) has_w2_colmajor_ = true;
            else all_w2_colmajor_ = false;
            if (groups[g].count == 1) has_mxfp4_1tok = true;
            else has_mxfp4_multi = true;
        } else {
            has_sk_groups_ = true;
            all_w2_colmajor_ = false;
        }
    }
    cur_total_group_toks_ = total_toks;
#if defined(NC_HAVE_AVX512_TU)
    const bool dims_ok = ((latent_dim & 31) == 0) && ((inter_dim & 31) == 0);
    use_vnni_mxfp4_1tok_  = dims_ok && has_mxfp4_1tok  && (mxfp4_mode_ == Mxfp4IsaMode::AVX512_VNNI);
    use_vnni_mxfp4_multi_ = dims_ok && has_mxfp4_multi &&
                            (mxfp4_mode_ == Mxfp4IsaMode::AVX512_VNNI || mxfp4_mode_ == Mxfp4IsaMode::AVX512_HYBRID);
    // Use fused 1-expert-per-worker VNNI path when prefill has ample experts across threads (eliminates 43 GB re-packing + 1.8 GB inter DDR5 traffic!)
    const bool fused_env_ok = []() {
        const char* v = std::getenv("STRATA_NC_CPU_FUSED");
        return !v || !v[0] || v[0] != '0';
    }();
    const int decode_fused_mode = []() {
        const char* v = std::getenv("STRATA_NC_CPU_DECODE_FUSED");
        if (!v || !v[0]) return 0;
        return std::atoi(v);
    }();
    const bool decode_fused_ok =
        (decode_fused_mode >= 2 && n_tokens >= 1 && n_groups >= std::max(4, active_threads_ / 2)) ||
        (decode_fused_mode == 1 && n_tokens >= 2 && n_groups >= active_threads_);
    use_fused_vnni_ = fused_env_ok && has_mxfp4_groups_ && !has_kq_groups_ && !has_sk_groups_ &&
                      ((latent_dim & 63) == 0) && ((inter_dim & 63) == 0) &&
                      ((mxfp4_mode_ == Mxfp4IsaMode::AVX512_VNNI &&
                        (n_groups >= std::max(8, num_threads_ * 2) || decode_fused_ok)) ||
                       (mxfp4_mode_ == Mxfp4IsaMode::AVX512_HYBRID &&
                        ((n_tokens >= 8 && n_groups >= std::max(8, num_threads_ * 2)) || decode_fused_ok)));
#else
    use_vnni_mxfp4_1tok_ = false;
    use_vnni_mxfp4_multi_ = false;
    use_fused_vnni_ = false;
#endif
    const bool need_vnni_q8 = use_vnni_mxfp4_1tok_ || use_vnni_mxfp4_multi_ || use_fused_vnni_;
    const bool need_f32_mxfp4_inter = !use_fused_vnni_ &&
                                      (has_w2_colmajor_ ||
                                       (has_mxfp4_1tok && !use_vnni_mxfp4_1tok_) ||
                                       (has_mxfp4_multi && !use_vnni_mxfp4_multi_));

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (has_kq_groups_ || need_vnni_q8) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        kq_x_q8_.resize(static_cast<size_t>(n_tokens) * kq_per_H);
        for (int t = 0; t < n_tokens; ++t) {
#if defined(NC_HAVE_AVX512_TU)
            if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
                nc_quant_f32_to_q8_1_avx512_impl(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                                 kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
                continue;
            }
#endif
            nc_quant_f32_to_q8_1_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                     kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
        }
        if (!use_fused_vnni_) {
            if (!all_w2_colmajor_ || has_kq_groups_) {
                const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
                const size_t need_ki = static_cast<size_t>(total_toks) * kq_per_I;
                if (kq_inter_q8_.size() < need_ki) kq_inter_q8_.resize(need_ki);
            }
        } else {
#if defined(NC_HAVE_AVX512_TU)
            tls_fused_stride_ = nc_mxfp4_expert_fused_scratch_bytes(latent_dim, inter_dim);
            if (has_w2_colmajor_) {
                tls_fused_stride_ = std::max(tls_fused_stride_,
                                             nc_mxfp4_expert_fused_colmajor_scratch_bytes(latent_dim, inter_dim));
            }
            const size_t need_fs = static_cast<size_t>(num_threads_) * tls_fused_stride_;
            if (tls_fused_scratch_.size() < need_fs) tls_fused_scratch_.resize(need_fs);
#endif
        }
    }

    if (has_kq_groups_ || has_sk_groups_ || need_f32_mxfp4_inter) {
        const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
        if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);
    }
    const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (tls_out_.size() < need_tls) tls_out_.resize(need_tls);
    const bool dirty_env_ok = []() {
        const char* v = std::getenv("STRATA_NC_CPU_DIRTY_MERGE");
        return !v || !v[0] || v[0] != '0';
    }();
    const bool dirty_ok = (dirty_merge_override_ >= 0) ? (dirty_merge_override_ != 0) : dirty_env_ok;
    use_dirty_tls_ = dirty_ok && use_fused_vnni_ && (n_tokens >= 16);
    if (use_dirty_tls_) {
        tls_dirty_words_ = (static_cast<size_t>(n_tokens) + 63u) >> 6;
        const size_t need_dirty = static_cast<size_t>(num_threads_) * tls_dirty_words_;
        if (tls_dirty_.size() < need_dirty) tls_dirty_.resize(need_dirty);
    }

    auto run_phase = [&](int ph) {
        const int need_workers = active_threads_ - 1;
        const bool wake_smt = (active_threads_ > decode_workers_) && (num_threads_ > decode_workers_);
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);
        if (decode_workers_ > 1 && need_workers > 0) {
            epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_cv_.notify_all();
            }
        }
        if (wake_smt) {
            smt_epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (smt_sleeping_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(smt_mu_);
                smt_cv_.notify_all();
            }
        }
        run_single_range(0);
        while (done_count_.load(std::memory_order_acquire) < need_workers) {
            cpu_relax();
        }
    };

    const auto prof_t0 = profile_timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (use_fused_vnni_) {
        // Schedule heaviest cold experts first to eliminate straggler tail across workers
        grp_order_.resize(static_cast<size_t>(n_groups));
        for (int g = 0; g < n_groups; ++g) grp_order_[static_cast<size_t>(g)] = g;
        std::sort(grp_order_.begin(), grp_order_.end(), [&](int a, int b) {
            return groups[a].count > groups[b].count;
        });
        run_phase(4);
    } else {
        run_phase(0);
        if (has_kq_groups_) {
            if (total_toks >= 4 && num_threads_ > 1) {
                run_phase(2);
            } else {
                const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
                for (int i = 0; i < total_toks; ++i) {
                    nc_quant_f32_to_q8_1_cpu(inter_buf_.data() + static_cast<size_t>(i) * inter_dim,
                                             kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
                }
            }
        }
        run_phase(1);
    }
    const auto prof_t1 = profile_timing_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (active_threads_ > 1 && (out_elems >= 4096u || use_dirty_tls_)) {
        run_phase(3);
    } else if (use_dirty_tls_) {
        phase_.store(3, std::memory_order_relaxed);
        run_single_range(0);
    } else {
#if defined(NC_HAVE_AVX512_TU)
        if (mxfp4_mode_ >= Mxfp4IsaMode::AVX512_F32) {
            nc_f32_reduce_add_avx512_impl(out_accum, tls_out_.data(), out_elems, active_threads_, out_elems);
        } else
#endif
        {
            for (int t = 0; t < active_threads_; ++t) {
                const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
                for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
            }
        }
    }
    if (profile_timing_) {
        const auto prof_t2 = std::chrono::steady_clock::now();
        last_compute_ms_ = std::chrono::duration<double, std::milli>(prof_t1 - prof_t0).count();
        last_merge_ms_   = std::chrono::duration<double, std::milli>(prof_t2 - prof_t1).count();
    }
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w2_colmajor = tasks[i].w2_colmajor;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}

}  // namespace strata::nemochonk
