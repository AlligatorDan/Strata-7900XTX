// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512F/BW/DQ/VL + VNNI translation unit for MXFP4 CPU experts.
// Compiled ONLY on x86_64 with -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512vnni -mfma -mf16c (/arch:AVX512 on MSVC).
// Zero static initializers, zero STL headers (no COMDAT wide-ISA leakage; Strata #795 / #2324).
// Every entry point here is called strictly behind runtime CPUID + XCR0 checks (nc_cpu_has_avx512 / nc_cpu_has_avx512_vnni).
#include "nc_cpu_act_q8.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
#define NC_BUILD_AVX512_KERNELS 1
#if defined(__AVX512VNNI__) || defined(_MSC_VER)
#define NC_BUILD_AVX512_VNNI_KERNELS 1
#endif
#endif

namespace strata::nemochonk {

#if defined(NC_BUILD_AVX512_KERNELS)
namespace {

// Compile-time table of exact IEEE-754 bit patterns for 0.5f * e8m0_to_f32(e), e in [0..255].
// Pure constexpr data: zero runtime constructor / static initializer (#2324).
struct E8m0HalfBits {
    uint32_t u[256];
    constexpr E8m0HalfBits() : u() {
        u[0] = 0u;           // e == 0 -> 0.0f
        u[1] = 0x00400000u;  // 0.5f * 2^-126 = 2^-127 (exact subnormal)
        for (int e = 2; e <= 254; ++e) {
            u[e] = static_cast<uint32_t>(e - 1) << 23;  // 2^(e - 128) exact
        }
        u[255] = 0x7F800000u;  // 0.5f * +Inf = +Inf
    }
};
constexpr E8m0HalfBits kE8m0HalfBits{};

inline float e8m0_half_f32(uint8_t e) noexcept {
    float f;
    std::memcpy(&f, &kE8m0HalfBits.u[e], sizeof(f));
    return f;
}

// Software prefetch distance in bytes (STRATA_NC_PREFETCH, 0 = off, default = 2048).
// Function-local static read strictly behind the runtime CPUID check (never before main).
inline int nc_prefetch_distance() noexcept {
    static const int v = []() noexcept {
        const char* e = std::getenv("STRATA_NC_PREFETCH");
        if (!e || !*e) return 2048;
        int d = std::atoi(e);
        return d > 0 ? d : 0;
    }();
    return v;
}

inline __m256i mxfp4_signed_lut256() noexcept {
    const __m128i lut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    return _mm256_broadcastsi128_si256(lut128);
}

inline __m512i mxfp4_mag_lut512() noexcept {
    const __m128i mag128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12);
    return _mm512_broadcast_i32x4(mag128);
}

// Unpack 32 bytes (2 OCP MXFP4 blocks = 64 interleaved E2M1 codes) into linear element order [w0..w63].
// Byte j holds w[2*j] in low nibble and w[2*j+1] in high nibble.
inline __m512i unpack_64_codes(const uint8_t* pb, __m256i mask0f) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
    const __m256i lo = _mm256_and_si256(raw, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
    // p_lo lanes: [w0..15 | w32..47], p_hi lanes: [w16..31 | w48..63]
    const __m256i p_lo = _mm256_unpacklo_epi8(lo, hi);
    const __m256i p_hi = _mm256_unpackhi_epi8(lo, hi);
    // z0 128b lanes: [0: w0..15, 1: w32..47, 2: w16..31, 3: w48..63]
    const __m512i z0 = _mm512_inserti64x4(_mm512_castsi256_si512(p_lo), p_hi, 1);
    // Reorder 128b lanes -> [0, 2, 1, 3] = [w0..15, w16..31, w32..47, w48..63]
    return _mm512_shuffle_i32x4(z0, z0, _MM_SHUFFLE(3, 1, 2, 0));
}

// Unpack 16 bytes (1 MXFP4 block = 32 weights) directly into two 16-float ZMM registers.
inline void decode_32_f32(const uint8_t* pb, __m128i lut128, __m128i mask0f,
                          __m512& fw0, __m512& fw1) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb));
    const __m128i q_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, mask0f));
    const __m128i q_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
    const __m128i w0_15  = _mm_unpacklo_epi8(q_lo, q_hi);
    const __m128i w16_31 = _mm_unpackhi_epi8(q_lo, q_hi);
    fw0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0_15));
    fw1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w16_31));
}

// Unpack 32 bytes (2 MXFP4 blocks = 64 weights) into four 16-float ZMM registers.
inline void decode_64_f32(const uint8_t* pb, __m256i lut256, __m256i mask0f,
                          __m512& fw0, __m512& fw1, __m512& fw2, __m512& fw3) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
    const __m256i q_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, mask0f));
    const __m256i q_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
    const __m256i p_lo = _mm256_unpacklo_epi8(q_lo, q_hi);  // [w0..15 | w32..47]
    const __m256i p_hi = _mm256_unpackhi_epi8(q_lo, q_hi);  // [w16..31 | w48..63]
    fw0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(p_lo)));
    fw1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(p_hi)));
    fw2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(p_lo, 1)));
    fw3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(p_hi, 1)));
}

#if defined(NC_BUILD_AVX512_VNNI_KERNELS)

// Max 64-weight pairs cached on stack per tile (64 pairs = K up to 4096; larger K falls back to direct load).
constexpr int kMaxStackPairs = 64;

// Pre-packed contiguous Q8_1 activations for 1..8 tokens over a tile of rows.
// Pair-major, token-minor layout [p * nt + m] keeps inner-loop accesses strictly sequential
// and eliminates L1d set-associativity conflicts on Zen 5's 48 KB 12-way L1d.
struct PackedQ8Acts {
    int n_pairs = 0;
    int nt = 0;
    alignas(64) __m512i qs[kMaxStackPairs * 8];  // [p * nt + m] = 64 signed int8s
    alignas(64) __m512  da[kMaxStackPairs * 8];  // [p * nt + m] = [d0 x 8, d1 x 8]

    inline void init(const NcCpuActQ8_1* const* act_ptrs, int cnt, int pairs) noexcept {
        nt = cnt;
        n_pairs = pairs;
        const __mmask16 hi8 = static_cast<__mmask16>(0xFF00);
        for (int p = 0; p < pairs; ++p) {
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a0 = act_ptrs[m][2 * p];
                const NcCpuActQ8_1& a1 = act_ptrs[m][2 * p + 1];
                const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs));
                const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs));
                const int idx = p * cnt + m;
                qs[idx] = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                da[idx] = _mm512_mask_blend_ps(hi8, _mm512_set1_ps(a0.d), _mm512_set1_ps(a1.d));
            }
        }
    }
};

// Single-token pre-packed Q8_1 activations (4 KB for K=4096, 768 B for K=768).
struct PackedQ8Act1 {
    int n_pairs = 0;
    alignas(64) __m512i qs[kMaxStackPairs];
    float d0[kMaxStackPairs];
    float d1[kMaxStackPairs];

    inline void init(const NcCpuActQ8_1* act, int pairs) noexcept {
        n_pairs = pairs;
        for (int p = 0; p < pairs; ++p) {
            const NcCpuActQ8_1& a0 = act[2 * p];
            const NcCpuActQ8_1& a1 = act[2 * p + 1];
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs));
            qs[p] = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            d0[p] = a0.d;
            d1[p] = a1.d;
        }
    }
};

// Unpack 16 bytes (1 MXFP4 block = 32 weights) into lower 32 bytes of a 512-bit vector for odd-block tail.
inline float vnni_tail_block32(const uint8_t* pb, uint8_t e, const NcCpuActQ8_1& act) noexcept {
    if (e == 0 || act.d == 0.0f) return 0.0f;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
    const __m256i codes = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
        _mm_unpackhi_epi8(lo, hi), 1);
    const __m256i mag = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m256i g = _mm256_shuffle_epi8(mag, codes);
    const __mmask32 neg = _mm256_test_epi8_mask(codes, _mm256_set1_epi8(8));
    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.qs));
    const __m256i ys = _mm256_mask_sub_epi8(yv, neg, _mm256_setzero_si256(), yv);
    const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), g, ys);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    const __m128i t = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    const int sum_i = _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
    return (e8m0_half_f32(e) * act.d) * static_cast<float>(sum_i);
}

template <int NT>
inline void vnni_row_multi_packed(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const PackedQ8Acts& acts, const NcCpuActQ8_1* const* act_ptrs,
                                  bool has_tail, int tail_b, int prefetch_ahead,
                                  float* out_m) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mag = mxfp4_mag_lut512();
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask16 hi8 = static_cast<__mmask16>(0xFF00);

    __m512 acc[NT];
    for (int m = 0; m < NT; ++m) acc[m] = _mm512_setzero_ps();

    const int n_pairs = acts.n_pairs;
    for (int p = 0; p < n_pairs; ++p) {
        const uint8_t* pb = packed_row + (static_cast<size_t>(p) << 5);
        if (prefetch_ahead > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(pb) + prefetch_ahead, _MM_HINT_T0);
        }
        const uint8_t e0 = scale_row[2 * p];
        const uint8_t e1 = scale_row[2 * p + 1];
        if ((e0 | e1) == 0) continue;

        const __m512i codes = unpack_64_codes(pb, mask0f);
        const __m512i g = _mm512_shuffle_epi8(mag, codes);
        const __mmask64 neg = _mm512_test_epi8_mask(codes, eight);
        const __m512 sw = _mm512_mask_blend_ps(
            hi8, _mm512_set1_ps(e8m0_half_f32(e0)), _mm512_set1_ps(e8m0_half_f32(e1)));

        const int base = p * NT;
        for (int m = 0; m < NT; ++m) {
            const __m512i yv = acts.qs[base + m];
            const __m512i ys = _mm512_mask_sub_epi8(yv, neg, zero, yv);
            const __m512i dp = _mm512_dpbusd_epi32(zero, g, ys);
            acc[m] = _mm512_fmadd_ps(_mm512_mul_ps(sw, acts.da[base + m]), _mm512_cvtepi32_ps(dp), acc[m]);
        }
    }
    for (int m = 0; m < NT; ++m) {
        float sum = _mm512_reduce_add_ps(acc[m]);
        if (has_tail) {
            sum += vnni_tail_block32(packed_row + (static_cast<size_t>(tail_b) << 4),
                                     scale_row[tail_b], act_ptrs[m][tail_b]);
        }
        out_m[m] = sum;
    }
}

template <int NT>
inline void vnni_row_multi_direct(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const NcCpuActQ8_1* const* act_ptrs, int K,
                                  int prefetch_ahead, float* out_m) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mag = mxfp4_mag_lut512();
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask16 hi8 = static_cast<__mmask16>(0xFF00);

    __m512 acc[NT];
    for (int m = 0; m < NT; ++m) acc[m] = _mm512_setzero_ps();

    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;
    for (int p = 0; p < n_pairs; ++p) {
        const uint8_t* pb = packed_row + (static_cast<size_t>(p) << 5);
        if (prefetch_ahead > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(pb) + prefetch_ahead, _MM_HINT_T0);
        }
        const uint8_t e0 = scale_row[2 * p];
        const uint8_t e1 = scale_row[2 * p + 1];
        if ((e0 | e1) == 0) continue;

        const __m512i codes = unpack_64_codes(pb, mask0f);
        const __m512i g = _mm512_shuffle_epi8(mag, codes);
        const __mmask64 neg = _mm512_test_epi8_mask(codes, eight);
        const __m512 sw = _mm512_mask_blend_ps(
            hi8, _mm512_set1_ps(e8m0_half_f32(e0)), _mm512_set1_ps(e8m0_half_f32(e1)));

        for (int m = 0; m < NT; ++m) {
            const NcCpuActQ8_1& a0 = act_ptrs[m][2 * p];
            const NcCpuActQ8_1& a1 = act_ptrs[m][2 * p + 1];
            const __m512i yv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs)), 1);
            const __m512i ys = _mm512_mask_sub_epi8(yv, neg, zero, yv);
            const __m512i dp = _mm512_dpbusd_epi32(zero, g, ys);
            const __m512 da = _mm512_mask_blend_ps(hi8, _mm512_set1_ps(a0.d), _mm512_set1_ps(a1.d));
            acc[m] = _mm512_fmadd_ps(_mm512_mul_ps(sw, da), _mm512_cvtepi32_ps(dp), acc[m]);
        }
    }
    const bool has_tail = (n_blocks & 1) != 0;
    const int tail_b = n_pairs * 2;
    for (int m = 0; m < NT; ++m) {
        float sum = _mm512_reduce_add_ps(acc[m]);
        if (has_tail) {
            sum += vnni_tail_block32(packed_row + (static_cast<size_t>(tail_b) << 4),
                                     scale_row[tail_b], act_ptrs[m][tail_b]);
        }
        out_m[m] = sum;
    }
}

inline void vnni_4rows_direct(const uint8_t* packed_base, size_t packed_stride,
                              const uint8_t* scale_base,  size_t scale_stride,
                              const NcCpuActQ8_1* act_raw, int K, int prefetch_ahead,
                              float out4[4]) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mag = mxfp4_mag_lut512();
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask16 hi8 = static_cast<__mmask16>(0xFF00);

    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = packed_base + packed_stride;
    const uint8_t* p2 = packed_base + 2 * packed_stride;
    const uint8_t* p3 = packed_base + 3 * packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = scale_base + scale_stride;
    const uint8_t* s2 = scale_base + 2 * scale_stride;
    const uint8_t* s3 = scale_base + 3 * scale_stride;

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    const size_t pf4 = (prefetch_ahead <= 0) ? 0u
                     : (packed_stride <= 512u ? (4u * packed_stride)
                     : (static_cast<size_t>(prefetch_ahead) < packed_stride ? static_cast<size_t>(prefetch_ahead)
                                                                            : (packed_stride >> 1)));

    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;
    for (int p = 0; p < n_pairs; ++p) {
        const size_t off = static_cast<size_t>(p) << 5;
        if (pf4 > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + off) + pf4, _MM_HINT_T0);
        }
        const NcCpuActQ8_1& a0 = act_raw[2 * p];
        const NcCpuActQ8_1& a1 = act_raw[2 * p + 1];
        const __m512i yv = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs)), 1);
        const float ad0 = a0.d;
        const float ad1 = a1.d;

        auto step_row = [&](const uint8_t* rp, const uint8_t* rs, __m512& acc) noexcept {
            const uint8_t e0 = rs[2 * p];
            const uint8_t e1 = rs[2 * p + 1];
            if ((e0 | e1) == 0) return;
            const __m512i codes = unpack_64_codes(rp + off, mask0f);
            const __m512i g = _mm512_shuffle_epi8(mag, codes);
            const __mmask64 neg = _mm512_test_epi8_mask(codes, eight);
            const __m512i ys = _mm512_mask_sub_epi8(yv, neg, zero, yv);
            const __m512i dp = _mm512_dpbusd_epi32(zero, g, ys);
            const __m512 sc = _mm512_mask_blend_ps(
                hi8, _mm512_set1_ps(e8m0_half_f32(e0) * ad0), _mm512_set1_ps(e8m0_half_f32(e1) * ad1));
            acc = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(dp), acc);
        };
        step_row(p0, s0, acc0);
        step_row(p1, s1, acc1);
        step_row(p2, s2, acc2);
        step_row(p3, s3, acc3);
    }

    out4[0] = _mm512_reduce_add_ps(acc0);
    out4[1] = _mm512_reduce_add_ps(acc1);
    out4[2] = _mm512_reduce_add_ps(acc2);
    out4[3] = _mm512_reduce_add_ps(acc3);
    if (n_blocks & 1) {
        const int tail_b = n_pairs * 2;
        const size_t toff = static_cast<size_t>(tail_b) << 4;
        const NcCpuActQ8_1& ta = act_raw[tail_b];
        out4[0] += vnni_tail_block32(p0 + toff, s0[tail_b], ta);
        out4[1] += vnni_tail_block32(p1 + toff, s1[tail_b], ta);
        out4[2] += vnni_tail_block32(p2 + toff, s2[tail_b], ta);
        out4[3] += vnni_tail_block32(p3 + toff, s3[tail_b], ta);
    }
}

#endif  // NC_BUILD_AVX512_VNNI_KERNELS

template <int NT>
inline void f32_row_multi_tok_t(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* const* x_ptrs, int K, int prefetch_ahead,
                                float* out_m) noexcept {
    const __m256i lut256 = mxfp4_signed_lut256();
    const __m256i mask0f256 = _mm256_set1_epi8(0x0F);

    __m512 acc[NT];
    for (int m = 0; m < NT; ++m) acc[m] = _mm512_setzero_ps();

    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;
    for (int p = 0; p < n_pairs; ++p) {
        const uint8_t* pb = packed_row + (static_cast<size_t>(p) << 5);
        if (prefetch_ahead > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(pb) + prefetch_ahead, _MM_HINT_T0);
        }
        const uint8_t e0 = scale_row[2 * p];
        const uint8_t e1 = scale_row[2 * p + 1];
        if ((e0 | e1) == 0) continue;

        __m512 fw0, fw1, fw2, fw3;
        decode_64_f32(pb, lut256, mask0f256, fw0, fw1, fw2, fw3);
        const size_t xoff = static_cast<size_t>(p) << 6;

        if (e0 != 0) {
            const __m512 vs0 = _mm512_set1_ps(e8m0_half_f32(e0));
            const __m512 sw0 = _mm512_mul_ps(fw0, vs0);
            const __m512 sw1 = _mm512_mul_ps(fw1, vs0);
            for (int m = 0; m < NT; ++m) {
                const float* xb = x_ptrs[m] + xoff;
                acc[m] = _mm512_fmadd_ps(sw0, _mm512_loadu_ps(xb + 0), acc[m]);
                acc[m] = _mm512_fmadd_ps(sw1, _mm512_loadu_ps(xb + 16), acc[m]);
            }
        }
        if (e1 != 0) {
            const __m512 vs1 = _mm512_set1_ps(e8m0_half_f32(e1));
            const __m512 sw2 = _mm512_mul_ps(fw2, vs1);
            const __m512 sw3 = _mm512_mul_ps(fw3, vs1);
            for (int m = 0; m < NT; ++m) {
                const float* xb = x_ptrs[m] + xoff;
                acc[m] = _mm512_fmadd_ps(sw2, _mm512_loadu_ps(xb + 32), acc[m]);
                acc[m] = _mm512_fmadd_ps(sw3, _mm512_loadu_ps(xb + 48), acc[m]);
            }
        }
    }
    if (n_blocks & 1) {
        const int b = n_pairs * 2;
        const uint8_t e = scale_row[b];
        if (e != 0) {
            __m512 fw0, fw1;
            decode_32_f32(packed_row + (static_cast<size_t>(b) << 4),
                          _mm256_castsi256_si128(lut256), _mm256_castsi256_si128(mask0f256), fw0, fw1);
            const __m512 vs = _mm512_set1_ps(e8m0_half_f32(e));
            const __m512 sw0 = _mm512_mul_ps(fw0, vs);
            const __m512 sw1 = _mm512_mul_ps(fw1, vs);
            const size_t xoff = static_cast<size_t>(b) << 5;
            for (int m = 0; m < NT; ++m) {
                const float* xb = x_ptrs[m] + xoff;
                acc[m] = _mm512_fmadd_ps(sw0, _mm512_loadu_ps(xb + 0), acc[m]);
                acc[m] = _mm512_fmadd_ps(sw1, _mm512_loadu_ps(xb + 16), acc[m]);
            }
        }
    }
    for (int m = 0; m < NT; ++m) out_m[m] = _mm512_reduce_add_ps(acc[m]);
}

}  // namespace

// ---- Exact AVX-512 F32 MXFP4 kernels (64 weights/iter, 512-bit ZMM FMA + software prefetch) ----

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept {
    const __m256i lut256 = mxfp4_signed_lut256();
    const __m256i mask0f256 = _mm256_set1_epi8(0x0F);
    const int prefetch_ahead = nc_prefetch_distance();

    __m512 acc = _mm512_setzero_ps();
    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;

    for (int p = 0; p < n_pairs; ++p) {
        const uint8_t* pb = packed_row + (static_cast<size_t>(p) << 5);
        if (prefetch_ahead > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(pb) + prefetch_ahead, _MM_HINT_T0);
        }
        const uint8_t e0 = scale_row[2 * p];
        const uint8_t e1 = scale_row[2 * p + 1];
        if ((e0 | e1) == 0) continue;

        __m512 fw0, fw1, fw2, fw3;
        decode_64_f32(pb, lut256, mask0f256, fw0, fw1, fw2, fw3);
        const float* xb = x + (static_cast<size_t>(p) << 6);

        if (e0 != 0) {
            __m512 b0 = _mm512_mul_ps(fw0, _mm512_loadu_ps(xb + 0));
            b0 = _mm512_fmadd_ps(fw1, _mm512_loadu_ps(xb + 16), b0);
            acc = _mm512_fmadd_ps(b0, _mm512_set1_ps(e8m0_half_f32(e0)), acc);
        }
        if (e1 != 0) {
            __m512 b1 = _mm512_mul_ps(fw2, _mm512_loadu_ps(xb + 32));
            b1 = _mm512_fmadd_ps(fw3, _mm512_loadu_ps(xb + 48), b1);
            acc = _mm512_fmadd_ps(b1, _mm512_set1_ps(e8m0_half_f32(e1)), acc);
        }
    }
    if (n_blocks & 1) {
        const int b = n_pairs * 2;
        const uint8_t e = scale_row[b];
        if (e != 0) {
            __m512 fw0, fw1;
            decode_32_f32(packed_row + (static_cast<size_t>(b) << 4),
                          _mm256_castsi256_si128(lut256), _mm256_castsi256_si128(mask0f256), fw0, fw1);
            const float* xb = x + (static_cast<size_t>(b) << 5);
            __m512 b0 = _mm512_mul_ps(fw0, _mm512_loadu_ps(xb + 0));
            b0 = _mm512_fmadd_ps(fw1, _mm512_loadu_ps(xb + 16), b0);
            acc = _mm512_fmadd_ps(b0, _mm512_set1_ps(e8m0_half_f32(e)), acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base,  size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept {
    const __m256i lut256 = mxfp4_signed_lut256();
    const __m256i mask0f256 = _mm256_set1_epi8(0x0F);
    const int prefetch_ahead = nc_prefetch_distance();

    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = packed_base + packed_stride;
    const uint8_t* p2 = packed_base + 2 * packed_stride;
    const uint8_t* p3 = packed_base + 3 * packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = scale_base + scale_stride;
    const uint8_t* s2 = scale_base + 2 * scale_stride;
    const uint8_t* s3 = scale_base + 3 * scale_stride;

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    const size_t pf4 = (prefetch_ahead <= 0) ? 0u
                     : (packed_stride <= 512u ? (4u * packed_stride)
                     : (static_cast<size_t>(prefetch_ahead) < packed_stride ? static_cast<size_t>(prefetch_ahead)
                                                                            : (packed_stride >> 1)));

    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;
    for (int p = 0; p < n_pairs; ++p) {
        const size_t off = static_cast<size_t>(p) << 5;
        if (pf4 > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p2 + off) + pf4, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p3 + off) + pf4, _MM_HINT_T0);
        }
        const float* xb = x + (static_cast<size_t>(p) << 6);
        const __m512 vx0 = _mm512_loadu_ps(xb + 0);
        const __m512 vx1 = _mm512_loadu_ps(xb + 16);
        const __m512 vx2 = _mm512_loadu_ps(xb + 32);
        const __m512 vx3 = _mm512_loadu_ps(xb + 48);

        auto step_row = [&](const uint8_t* rp, const uint8_t* rs, __m512& acc) noexcept {
            const uint8_t e0 = rs[2 * p];
            const uint8_t e1 = rs[2 * p + 1];
            if ((e0 | e1) == 0) return;
            __m512 fw0, fw1, fw2, fw3;
            decode_64_f32(rp + off, lut256, mask0f256, fw0, fw1, fw2, fw3);
            if (e0 != 0) {
                __m512 b0 = _mm512_mul_ps(fw0, vx0);
                b0 = _mm512_fmadd_ps(fw1, vx1, b0);
                acc = _mm512_fmadd_ps(b0, _mm512_set1_ps(e8m0_half_f32(e0)), acc);
            }
            if (e1 != 0) {
                __m512 b1 = _mm512_mul_ps(fw2, vx2);
                b1 = _mm512_fmadd_ps(fw3, vx3, b1);
                acc = _mm512_fmadd_ps(b1, _mm512_set1_ps(e8m0_half_f32(e1)), acc);
            }
        };
        step_row(p0, s0, acc0);
        step_row(p1, s1, acc1);
        step_row(p2, s2, acc2);
        step_row(p3, s3, acc3);
    }

    if (n_blocks & 1) {
        const int b = n_pairs * 2;
        const size_t off = static_cast<size_t>(b) << 4;
        const float* xb = x + (static_cast<size_t>(b) << 5);
        const __m512 vx0 = _mm512_loadu_ps(xb + 0);
        const __m512 vx1 = _mm512_loadu_ps(xb + 16);
        const __m128i lut128 = _mm256_castsi256_si128(lut256);
        const __m128i m4 = _mm256_castsi256_si128(mask0f256);
        auto tail_row = [&](const uint8_t* rp, const uint8_t* rs, __m512& acc) noexcept {
            const uint8_t e = rs[b];
            if (e == 0) return;
            __m512 fw0, fw1;
            decode_32_f32(rp + off, lut128, m4, fw0, fw1);
            __m512 b0 = _mm512_mul_ps(fw0, vx0);
            b0 = _mm512_fmadd_ps(fw1, vx1, b0);
            acc = _mm512_fmadd_ps(b0, _mm512_set1_ps(e8m0_half_f32(e)), acc);
        };
        tail_row(p0, s0, acc0);
        tail_row(p1, s1, acc1);
        tail_row(p2, s2, acc2);
        tail_row(p3, s3, acc3);
    }

    out4[0] = _mm512_reduce_add_ps(acc0);
    out4[1] = _mm512_reduce_add_ps(acc1);
    out4[2] = _mm512_reduce_add_ps(acc2);
    out4[3] = _mm512_reduce_add_ps(acc3);
}

void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
    const int pf = nc_prefetch_distance();
    switch (cnt) {
        case 1: f32_row_multi_tok_t<1>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 2: f32_row_multi_tok_t<2>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 3: f32_row_multi_tok_t<3>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 4: f32_row_multi_tok_t<4>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 5: f32_row_multi_tok_t<5>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 6: f32_row_multi_tok_t<6>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        case 7: f32_row_multi_tok_t<7>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
        default: f32_row_multi_tok_t<8>(packed_row, scale_row, x_ptrs, K, pf, out_m); break;
    }
}

// ---- AVX-512 F32 -> Q8_1 activation quantizer (exact [-127, 127] clamp for safe VNNI negation) ----

void nc_quant_f32_to_q8_1_avx512_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    const __m256i z256 = _mm256_setzero_si256();
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (static_cast<size_t>(b) << 5);
        const __m512 v0 = _mm512_loadu_ps(xb + 0);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 am = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
        const float amax = _mm512_reduce_max_ps(am);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), z256);
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const __m512 vid = _mm512_set1_ps(127.0f / amax);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
        q0 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, q0));
        q1 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, q1));
        const int sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0), _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm512_cvtsepi32_epi8(q1));
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum_q);
    }
}

// ---- AVX-512 VNNI (vpdpbusd) MXFP4 kernels (64 weights/iter, tiled activation prepack + prefetch) ----

#if defined(NC_BUILD_AVX512_VNNI_KERNELS)

float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                         const NcCpuActQ8_1* act, int K) noexcept {
    const NcCpuActQ8_1* ptrs[1] = { act };
    float out = 0.0f;
    vnni_row_multi_direct<1>(packed_row, scale_row, ptrs, K, nc_prefetch_distance(), &out);
    return out;
}

void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base,  size_t scale_stride,
                                         const NcCpuActQ8_1* act, int K, int nrows,
                                         float* out) noexcept {
    const int prefetch_ahead = nc_prefetch_distance();
    int r = 0;
    for (; r + 3 < nrows; r += 4) {
        vnni_4rows_direct(packed_base + static_cast<size_t>(r) * packed_stride, packed_stride,
                          scale_base  + static_cast<size_t>(r) * scale_stride,  scale_stride,
                          act, K, prefetch_ahead, out + r);
    }
    const NcCpuActQ8_1* ptrs[1] = { act };
    for (; r < nrows; ++r) {
        vnni_row_multi_direct<1>(packed_base + static_cast<size_t>(r) * packed_stride,
                                 scale_base  + static_cast<size_t>(r) * scale_stride,
                                 ptrs, K, prefetch_ahead, out + r);
    }
}

void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t* packed_base, size_t packed_stride,
                                              const uint8_t* scale_base,  size_t scale_stride,
                                              const NcCpuActQ8_1* const* act_ptrs, int cnt,
                                              int K, int nrows, float* out_row_major) noexcept {
    const int n_blocks = K >> 5;
    const int n_pairs = n_blocks >> 1;
    const bool has_tail = (n_blocks & 1) != 0;
    const int tail_b = n_pairs * 2;
    const int prefetch_ahead = nc_prefetch_distance();

    if (n_pairs <= kMaxStackPairs && cnt >= 1 && cnt <= 8) {
        PackedQ8Acts acts;
        acts.init(act_ptrs, cnt, n_pairs);
        for (int r = 0; r < nrows; ++r) {
            const uint8_t* rp = packed_base + static_cast<size_t>(r) * packed_stride;
            const uint8_t* rs = scale_base  + static_cast<size_t>(r) * scale_stride;
            float* dst = out_row_major + static_cast<size_t>(r) * static_cast<size_t>(cnt);
            switch (cnt) {
                case 1: vnni_row_multi_packed<1>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 2: vnni_row_multi_packed<2>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 3: vnni_row_multi_packed<3>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 4: vnni_row_multi_packed<4>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 5: vnni_row_multi_packed<5>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 6: vnni_row_multi_packed<6>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                case 7: vnni_row_multi_packed<7>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
                default: vnni_row_multi_packed<8>(rp, rs, acts, act_ptrs, has_tail, tail_b, prefetch_ahead, dst); break;
            }
        }
        return;
    }

    for (int r = 0; r < nrows; ++r) {
        const uint8_t* rp = packed_base + static_cast<size_t>(r) * packed_stride;
        const uint8_t* rs = scale_base  + static_cast<size_t>(r) * scale_stride;
        float* dst = out_row_major + static_cast<size_t>(r) * static_cast<size_t>(cnt);
        switch (cnt) {
            case 1: vnni_row_multi_direct<1>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 2: vnni_row_multi_direct<2>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 3: vnni_row_multi_direct<3>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 4: vnni_row_multi_direct<4>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 5: vnni_row_multi_direct<5>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 6: vnni_row_multi_direct<6>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            case 7: vnni_row_multi_direct<7>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
            default: vnni_row_multi_direct<8>(rp, rs, act_ptrs, K, prefetch_ahead, dst); break;
        }
    }
}

#else

float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t*, const uint8_t*, const NcCpuActQ8_1*, int) noexcept { return 0.0f; }
void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1*, int, int, float*) noexcept {}
void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1* const*, int, int, int, float*) noexcept {}

#endif  // NC_BUILD_AVX512_VNNI_KERNELS

#else

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t*, const uint8_t*, const float*, int) noexcept { return 0.0f; }
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const float*, int, float[4]) noexcept {}
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t*, const uint8_t*, const float* const*, int, int, float*) noexcept {}
void nc_quant_f32_to_q8_1_avx512_impl(const float*, NcCpuActQ8_1*, int) noexcept {}
float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t*, const uint8_t*, const NcCpuActQ8_1*, int) noexcept { return 0.0f; }
void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1*, int, int, float*) noexcept {}
void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1* const*, int, int, int, float*) noexcept {}

#endif  // NC_BUILD_AVX512_KERNELS

}  // namespace strata::nemochonk
