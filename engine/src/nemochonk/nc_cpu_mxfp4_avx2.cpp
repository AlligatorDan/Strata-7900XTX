// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA+F16C translation unit for MXFP4 + K-quant CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC).
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avx2()).
#include "nc_cpu_mxfp4.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline int hsum256_epi32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum128_epi32_avx2(s);
}

inline float fp16_u16_to_f32_avx2(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return nc_dq::fp16_to_f32(h);
#endif
}

inline uint16_t rd_u16_avx2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline __m256 decode_8_e8m0_half_avx2(__m128i e8) noexcept {
    const __m256i e    = _mm256_cvtepu8_epi32(e8);
    const __m256i v0   = _mm256_setzero_si256();
    const __m256i v1   = _mm256_set1_epi32(1);
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i mz   = _mm256_or_si256(_mm256_cmpeq_epi32(e, v0), _mm256_cmpeq_epi32(e, v255));
    const __m256i m1   = _mm256_cmpeq_epi32(e, v1);
    __m256i bits = _mm256_slli_epi32(_mm256_sub_epi32(e, v1), 23);
    bits = _mm256_blendv_epi8(bits, _mm256_set1_epi32(0x00400000), m1);
    bits = _mm256_andnot_si256(mz, bits);
    return _mm256_castsi256_ps(bits);
}

// Returns [sum_lo16, sum_hi16] exact int32 dot products of 32 unsigned bytes u and 32 signed bytes s
inline void dot_u8s8_halves_avx2(__m256i u, __m256i s, int& lo16, int& hi16) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    lo16 = hsum128_epi32_avx2(_mm256_castsi256_si128(p32));
    hi16 = hsum128_epi32_avx2(_mm256_extracti128_si256(p32, 1));
}

inline int dot_u8s8_sum32_avx2(__m256i u, __m256i s) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32_avx2(p32);
}

inline void get_scale_min_k4_avx2(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx2(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_idx = _mm_and_si128(raw, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, lo_idx);
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, hi_idx);
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m256 blk_acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), blk_acc);
        total_acc = _mm256_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

// ============================================================================
// Fast AVX2+FMA+F16C K-Quant CPU Activation Quantizer & Multi-Token Row Dots
// ============================================================================

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
        int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        // Pack 4 x 8 int32 -> 32 int8 in linear lane order
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            wv[2 * g]     = _mm256_and_si256(raw, m4);
            wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1v;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1v);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1v;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g), m1), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g + 1), m1), 4);
            wv[2 * g]     = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            wv[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi8(32);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 32 * n));
            qv[4 * n + 0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), bias);
            qv[4 * n + 1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)), bias);
            qv[4 * n + 2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)), bias);
            qv[4 * n + 3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)), bias);
        }
        for (int b = 0; b < 8; ++b) av[b] = _mm256_abs_epi8(qv[b]);

        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    const __m256i four = _mm256_set1_epi8(4);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const uint8_t* sc_raw = p + 96;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 108));
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + 32 * n));
            for (int k = 0; k < 4; ++k) {
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * k), m3);
                __m256i hb  = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + k), m1);
                __m256i sub = _mm256_slli_epi16(_mm256_xor_si256(hb, m1), 2); // 0 if hb==1, 4 if hb==0
                qv[4 * n + k] = _mm256_sub_epi8(lo2, _mm256_and_si256(sub, four));
                av[4 * n + k] = _mm256_abs_epi8(qv[4 * n + k]);
            }
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    float acc[8] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i aw = _mm256_abs_epi8(qw);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            int dot = dot_u8s8_sum32_avx2(aw, _mm256_sign_epi8(aq, qw));
            acc[m] += (dw * a.d) * (float)dot;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_mxfp4_w2_colmajor_1tok_avx2_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                         const float* inter, int I, float weight, float* dst128) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = I >> 5;
    const __m128i lut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    alignas(32) float acc[128] = {};
    for (int b = 0; b < nb; ++b) {
        const float* xb = inter + (b << 5);
        uint32_t mask = 0u;
        for (int k = 0; k < 32; ++k) {
            if (xb[k] != 0.0f) mask |= (1u << k);
        }
        if (!mask) continue;

        const uint8_t* bp = w2_piece_packed + static_cast<size_t>(b) * 32u * 64u;
        const uint8_t* sb = w2_piece_scale  + static_cast<size_t>(b) * 128u;
        alignas(32) float blk[128] = {};

        for (int k = 0; k < 32; ++k) {
            if ((mask & (1u << k)) == 0u) continue;
            const __m256 va = _mm256_set1_ps(xb[k]);
            const uint8_t* cp = bp + static_cast<size_t>(k) * 64u;
            for (int half = 0; half < 2; ++half) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cp + half * 32));
                const __m256i ql  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask0f));
                const __m256i qh  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                const __m128i ql0 = _mm256_castsi256_si128(ql);
                const __m128i ql1 = _mm256_extracti128_si256(ql, 1);
                const __m128i qh0 = _mm256_castsi256_si128(qh);
                const __m128i qh1 = _mm256_extracti128_si256(qh, 1);
                const int lo_off = half * 32;
                const int hi_off = 64 + half * 32;
                _mm256_store_ps(blk + lo_off + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql0)),                    va, _mm256_load_ps(blk + lo_off + 0)));
                _mm256_store_ps(blk + lo_off + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql0, 8))), va, _mm256_load_ps(blk + lo_off + 8)));
                _mm256_store_ps(blk + lo_off + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql1)),                    va, _mm256_load_ps(blk + lo_off + 16)));
                _mm256_store_ps(blk + lo_off + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql1, 8))), va, _mm256_load_ps(blk + lo_off + 24)));
                _mm256_store_ps(blk + hi_off + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh0)),                    va, _mm256_load_ps(blk + hi_off + 0)));
                _mm256_store_ps(blk + hi_off + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh0, 8))), va, _mm256_load_ps(blk + hi_off + 8)));
                _mm256_store_ps(blk + hi_off + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh1)),                    va, _mm256_load_ps(blk + hi_off + 16)));
                _mm256_store_ps(blk + hi_off + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh1, 8))), va, _mm256_load_ps(blk + hi_off + 24)));
            }
        }
        for (int r = 0; r < 128; r += 8) {
            const __m256 sc = decode_8_e8m0_half_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb + r)));
            _mm256_store_ps(acc + r, _mm256_fmadd_ps(_mm256_load_ps(blk + r), sc, _mm256_load_ps(acc + r)));
        }
    }
    const __m256 vwt = _mm256_set1_ps(weight);
    for (int r = 0; r < 128; r += 8) {
        _mm256_storeu_ps(dst128 + r, _mm256_fmadd_ps(_mm256_load_ps(acc + r), vwt, _mm256_loadu_ps(dst128 + r)));
    }
#else
    (void)w2_piece_packed; (void)w2_piece_scale; (void)inter; (void)I; (void)weight; (void)dst128;
#endif
}

void nc_mxfp4_w2_colmajor_multi_tok_avx2_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                              const float* const* inter_ptrs, const float* weights,
                                              const int* tok_ids, int cnt, int I, int H,
                                              int piece_row0, float* my_out) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt <= 0) return;
    if (cnt == 1) {
        nc_mxfp4_w2_colmajor_1tok_avx2_impl(
            w2_piece_packed, w2_piece_scale, inter_ptrs[0], I, weights[0],
            my_out + static_cast<size_t>(tok_ids[0]) * static_cast<size_t>(H) + piece_row0);
        return;
    }
    const int nb = I >> 5;
    const __m128i lut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tc = (cnt - t0 < 8) ? (cnt - t0) : 8;
        alignas(32) float acc[8][128] = {};
        for (int b = 0; b < nb; ++b) {
            uint32_t tmask[8] = {};
            uint32_t any_mask = 0u;
            const int boff = b << 5;
            for (int m = 0; m < tc; ++m) {
                const float* xb = inter_ptrs[t0 + m] + boff;
                uint32_t mm = 0u;
                for (int k = 0; k < 32; ++k) if (xb[k] != 0.0f) mm |= (1u << k);
                tmask[m] = mm;
                any_mask |= mm;
            }
            if (!any_mask) continue;

            const uint8_t* bp = w2_piece_packed + static_cast<size_t>(b) * 32u * 64u;
            const uint8_t* sb = w2_piece_scale  + static_cast<size_t>(b) * 128u;
            __m256 sc[16];
            for (int r = 0; r < 16; ++r) {
                sc[r] = decode_8_e8m0_half_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb + r * 8)));
            }
            for (int k = 0; k < 32; ++k) {
                const uint32_t kbit = 1u << k;
                if ((any_mask & kbit) == 0u) continue;
                const uint8_t* cp = bp + static_cast<size_t>(k) * 64u;
                __m256 sw[16];
                for (int half = 0; half < 2; ++half) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cp + half * 32));
                    const __m256i ql  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask0f));
                    const __m256i qh  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                    const __m128i ql0 = _mm256_castsi256_si128(ql);
                    const __m128i ql1 = _mm256_extracti128_si256(ql, 1);
                    const __m128i qh0 = _mm256_castsi256_si128(qh);
                    const __m128i qh1 = _mm256_extracti128_si256(qh, 1);
                    const int lb = half * 4;
                    const int hb_i = 8 + half * 4;
                    sw[lb + 0]   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql0)),                    sc[lb + 0]);
                    sw[lb + 1]   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql0, 8))), sc[lb + 1]);
                    sw[lb + 2]   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql1)),                    sc[lb + 2]);
                    sw[lb + 3]   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql1, 8))), sc[lb + 3]);
                    sw[hb_i + 0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh0)),                    sc[hb_i + 0]);
                    sw[hb_i + 1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh0, 8))), sc[hb_i + 1]);
                    sw[hb_i + 2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh1)),                    sc[hb_i + 2]);
                    sw[hb_i + 3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh1, 8))), sc[hb_i + 3]);
                }
                const int col = boff + k;
                for (int m = 0; m < tc; ++m) {
                    if ((tmask[m] & kbit) == 0u) continue;
                    const __m256 va = _mm256_set1_ps(inter_ptrs[t0 + m][col]);
                    float* am = acc[m];
                    for (int r = 0; r < 16; ++r) {
                        _mm256_store_ps(am + r * 8, _mm256_fmadd_ps(sw[r], va, _mm256_load_ps(am + r * 8)));
                    }
                }
            }
        }
        for (int m = 0; m < tc; ++m) {
            const __m256 vwt = _mm256_set1_ps(weights[t0 + m]);
            float* dst = my_out + static_cast<size_t>(tok_ids[t0 + m]) * static_cast<size_t>(H) + piece_row0;
            for (int r = 0; r < 16; ++r) {
                _mm256_storeu_ps(dst + r * 8, _mm256_fmadd_ps(_mm256_load_ps(acc[m] + r * 8), vwt, _mm256_loadu_ps(dst + r * 8)));
            }
        }
    }
#else
    (void)w2_piece_packed; (void)w2_piece_scale; (void)inter_ptrs; (void)weights;
    (void)tok_ids; (void)cnt; (void)I; (void)H; (void)piece_row0; (void)my_out;
#endif
}

}  // namespace strata::nemochonk
