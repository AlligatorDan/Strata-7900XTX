// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512F/BW/DQ/VL + VNNI translation unit for MXFP4 CPU experts.
// Compiled ONLY on x86_64 with -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512vnni -mfma -mf16c (/arch:AVX512 on MSVC).
// Zero static initializers, zero STL headers (no COMDAT wide-ISA leakage; Strata #795 / #2324).
// Every entry point here is called strictly behind runtime CPUID + XCR0 checks (nc_cpu_has_avx512 / nc_cpu_has_avx512_vnni).
#include "nc_cpu_act_q8.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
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
        u[255] = 0u;  // OCP MX E8M0 0xFF (NaN/zero sentinel) -> 0.0f consistently with GPU/CPU
    }
};
constexpr E8m0HalfBits kE8m0HalfBits{};

inline float e8m0_half_f32(uint8_t e) noexcept {
    float f;
    std::memcpy(&f, &kE8m0HalfBits.u[e], sizeof(f));
    return f;
}

inline int nc_ctz32_avx512(uint32_t x) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_ctz(x);
#else
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#endif
}

inline int nc_ctz64_avx512(uint64_t x) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_ctzll(x);
#else
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#endif
}

// Vectorized bit-exact decode of 16 OCP UE8M0 bytes -> 0.5f * 2^(e - 127) matching kE8m0HalfBits for all e in [0..255].
inline __m512 decode_16_e8m0_half_avx512(__m128i e16) noexcept {
    const __m512i e     = _mm512_cvtepu8_epi32(e16);
    const __m512i v1    = _mm512_set1_epi32(1);
    const __m512i v255  = _mm512_set1_epi32(255);
    const __mmask16 mz  = _mm512_cmpeq_epi32_mask(e, _mm512_setzero_si512()) |
                          _mm512_cmpeq_epi32_mask(e, v255);
    const __mmask16 m1  = _mm512_cmpeq_epi32_mask(e, v1);
    __m512i bits = _mm512_slli_epi32(_mm512_sub_epi32(e, v1), 23);
    bits = _mm512_mask_mov_epi32(bits, m1, _mm512_set1_epi32(0x00400000));
    bits = _mm512_maskz_mov_epi32(~mz, bits);
    return _mm512_castsi512_ps(bits);
}

inline __m512i mxfp4_signed_lut512() noexcept {
    const __m128i lut128 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    return _mm512_broadcast_i32x4(lut128);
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
// Compact scalar scales d0/d1 shrink total footprint from 64 KB -> 36 KB so the entire tile fits inside
// Zen 5's 48 KB 12-way L1d alongside weight rows!
struct PackedQ8Acts {
    int n_pairs = 0;
    int nt = 0;
    alignas(64) __m512i qs[kMaxStackPairs * 8];  // [p * nt + m] = 64 signed int8s (32 KB)
    alignas(64) float   d0[kMaxStackPairs * 8];  // [p * nt + m] = block 2*p scale (2 KB)
    alignas(64) float   d1[kMaxStackPairs * 8];  // [p * nt + m] = block 2*p+1 scale (2 KB)

    inline void init(const NcCpuActQ8_1* const* act_ptrs, int cnt, int pairs) noexcept {
        nt = cnt;
        n_pairs = pairs;
        for (int p = 0; p < pairs; ++p) {
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a0 = act_ptrs[m][2 * p];
                const NcCpuActQ8_1& a1 = act_ptrs[m][2 * p + 1];
                const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs));
                const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs));
                const int idx = p * cnt + m;
                qs[idx] = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                d0[idx] = a0.d;
                d1[idx] = a1.d;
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
        const float sw0 = e8m0_half_f32(e0);
        const float sw1 = e8m0_half_f32(e1);

        const int base = p * NT;
        for (int m = 0; m < NT; ++m) {
            const __m512i yv = acts.qs[base + m];
            const __m512i ys = _mm512_mask_sub_epi8(yv, neg, zero, yv);
            const __m512i dp = _mm512_dpbusd_epi32(zero, g, ys);
            const __m512 sc = _mm512_mask_blend_ps(
                hi8, _mm512_set1_ps(sw0 * acts.d0[base + m]), _mm512_set1_ps(sw1 * acts.d1[base + m]));
            acc[m] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(dp), acc[m]);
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

    // For small multi-token decode tiles (cnt <= 4, nrows <= 64, e.g. B=2..4 W2 K=4096 tiles),
    // skip the 36 KB stack PackedQ8Acts copy and stream directly from L1-resident act_ptrs.
    if (n_pairs <= kMaxStackPairs && cnt >= 1 && cnt <= 8 && !(cnt <= 4 && nrows <= 64 && n_pairs > 24)) {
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

namespace {

inline __m512 bf16_round_f32_avx512(__m512 v) noexcept {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_add_epi32(_mm512_add_epi32(u, lsb), _mm512_set1_epi32(0x7FFF));
    return _mm512_castsi512_ps(_mm512_and_si512(rnd, _mm512_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

// Fast 16-wide AVX-512 clamped ReLU^2: y = bf16_round(bf16_round(c * tanh(x / c))^2) for x > 0, else 0.
// Uses Cody-Waite range-reduced degree-6 exp(-2x/c) (<1 ULP) -> ~40x faster than scalar libm std::tanh!
inline __m512 clamped_relu2_avx512(__m512 x, float clamp_scale) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __mmask16 pos = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    if (pos == 0) return zero;
    const __m512 z = _mm512_max_ps(_mm512_mul_ps(x, _mm512_set1_ps(-2.0f / clamp_scale)),
                                   _mm512_set1_ps(-20.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(z, _mm512_set1_ps(1.4426950408889634f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), z);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.388888888888889e-3f), _mm512_set1_ps(8.333333333333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166666666666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666666666666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    const __m512 t = _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 tanh_u = _mm512_div_ps(_mm512_sub_ps(one, t), _mm512_add_ps(one, t));
    const __m512 c = bf16_round_f32_avx512(_mm512_maskz_mul_ps(pos, _mm512_set1_ps(clamp_scale), tanh_u));
    const __mmask16 cpos = _mm512_cmp_ps_mask(c, zero, _CMP_GT_OQ);
    return bf16_round_f32_avx512(_mm512_maskz_mul_ps(cpos, c, c));
}

// Quantize 64 contiguous floats (4x ZMM, already post-activation) directly into 1 pre-packed 64B Q8_1 slot (d0, d1, qs).
inline void quant_64_to_packed_q8(__m512 v0, __m512 v1, __m512 v2, __m512 v3,
                                  __m512i& out_qs, float& out_d0, float& out_d1) noexcept {
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    const __m256i z256 = _mm256_setzero_si256();

    auto q32 = [&](__m512 a, __m512 b, float& d_out) noexcept -> __m256i {
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
        if (amax < 1e-30f) {
            d_out = 0.0f;
            return z256;
        }
        d_out = amax * (1.0f / 127.0f);
        const __m512 vid = _mm512_set1_ps(127.0f / amax);
        __m512i q0 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, _mm512_cvtps_epi32(_mm512_mul_ps(a, vid))));
        __m512i q1 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, _mm512_cvtps_epi32(_mm512_mul_ps(b, vid))));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_cvtsepi32_epi8(q0)),
                                       _mm512_cvtsepi32_epi8(q1), 1);
    };
    const __m256i b0 = q32(v0, v1, out_d0);
    const __m256i b1 = q32(v2, v3, out_d1);
    out_qs = _mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1);
}

// 2-row-unrolled VNNI micro-kernel: shares L1d activation loads across 2 adjacent rows (2x ILP, 16 ZMM accs, 0 spills).
// Writes token-major outputs: out_r0[m] and out_r1[m] for m=0..NT-1.
template <int NT>
inline void vnni_2rows_packed(const uint8_t* p0, const uint8_t* s0,
                              const uint8_t* p1, const uint8_t* s1,
                              const __m512i* qs, const float* d0, const float* d1,
                              int n_pairs, int prefetch_ahead,
                              float* out_r0, float* out_r1) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i mag = mxfp4_mag_lut512();
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask16 hi8 = static_cast<__mmask16>(0xFF00);

    __m512 acc0[NT];
    __m512 acc1[NT];
    for (int m = 0; m < NT; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }

    for (int p = 0; p < n_pairs; ++p) {
        const size_t off = static_cast<size_t>(p) << 5;
        if (prefetch_ahead > 0 && (p & 1) == 0) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + off) + prefetch_ahead, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p1 + off) + prefetch_ahead, _MM_HINT_T0);
        }
        const uint8_t e0a = s0[2 * p], e1a = s0[2 * p + 1];
        const uint8_t e0b = s1[2 * p], e1b = s1[2 * p + 1];
        const bool live0 = ((e0a | e1a) != 0);
        const bool live1 = ((e0b | e1b) != 0);
        if (!live0 && !live1) continue;

        __m512i g0, g1;
        __mmask64 neg0 = 0, neg1 = 0;
        float sw0a = 0.0f, sw1a = 0.0f, sw0b = 0.0f, sw1b = 0.0f;
        if (live0) {
            const __m512i c0 = unpack_64_codes(p0 + off, mask0f);
            g0 = _mm512_shuffle_epi8(mag, c0);
            neg0 = _mm512_test_epi8_mask(c0, eight);
            sw0a = e8m0_half_f32(e0a);
            sw1a = e8m0_half_f32(e1a);
        }
        if (live1) {
            const __m512i c1 = unpack_64_codes(p1 + off, mask0f);
            g1 = _mm512_shuffle_epi8(mag, c1);
            neg1 = _mm512_test_epi8_mask(c1, eight);
            sw0b = e8m0_half_f32(e0b);
            sw1b = e8m0_half_f32(e1b);
        }

        const int base = p * NT;
        for (int m = 0; m < NT; ++m) {
            const __m512i yv = qs[base + m];
            const float ad0 = d0[base + m];
            const float ad1 = d1[base + m];
            if (live0) {
                const __m512i ys0 = _mm512_mask_sub_epi8(yv, neg0, zero, yv);
                const __m512i dp0 = _mm512_dpbusd_epi32(zero, g0, ys0);
                const __m512 sc0 = _mm512_mask_blend_ps(
                    hi8, _mm512_set1_ps(sw0a * ad0), _mm512_set1_ps(sw1a * ad1));
                acc0[m] = _mm512_fmadd_ps(sc0, _mm512_cvtepi32_ps(dp0), acc0[m]);
            }
            if (live1) {
                const __m512i ys1 = _mm512_mask_sub_epi8(yv, neg1, zero, yv);
                const __m512i dp1 = _mm512_dpbusd_epi32(zero, g1, ys1);
                const __m512 sc1 = _mm512_mask_blend_ps(
                    hi8, _mm512_set1_ps(sw0b * ad0), _mm512_set1_ps(sw1b * ad1));
                acc1[m] = _mm512_fmadd_ps(sc1, _mm512_cvtepi32_ps(dp1), acc1[m]);
            }
        }
    }
    for (int m = 0; m < NT; ++m) {
        out_r0[m] = _mm512_reduce_add_ps(acc0[m]);
        out_r1[m] = _mm512_reduce_add_ps(acc1[m]);
    }
}

template <int NT>
inline void vnni_2rows_dispatch_tile(const uint8_t* w_p, size_t pstride,
                                     const uint8_t* w_s, size_t sstride,
                                     const __m512i* qs, const float* d0, const float* d1,
                                     int n_pairs, int nrows, int prefetch_ahead,
                                     float* out_tok_major, int out_stride) noexcept {
    int r = 0;
    for (; r + 1 < nrows; r += 2) {
        float o0[NT], o1[NT];
        vnni_2rows_packed<NT>(
            w_p + static_cast<size_t>(r) * pstride, w_s + static_cast<size_t>(r) * sstride,
            w_p + static_cast<size_t>(r + 1) * pstride, w_s + static_cast<size_t>(r + 1) * sstride,
            qs, d0, d1, n_pairs, prefetch_ahead, o0, o1);
        for (int m = 0; m < NT; ++m) {
            out_tok_major[m * out_stride + r + 0] = o0[m];
            out_tok_major[m * out_stride + r + 1] = o1[m];
        }
    }
    if (r < nrows) {
        // Fallback single tail row (rare since H,I are multiples of 64)
        float o0[NT], o1[NT];
        vnni_2rows_packed<NT>(
            w_p + static_cast<size_t>(r) * pstride, w_s + static_cast<size_t>(r) * sstride,
            w_p + static_cast<size_t>(r) * pstride, w_s + static_cast<size_t>(r) * sstride,
            qs, d0, d1, n_pairs, prefetch_ahead, o0, o1);
        for (int m = 0; m < NT; ++m) out_tok_major[m * out_stride + r] = o0[m];
    }
}

inline void run_2rows_tile(int tc, const uint8_t* w_p, size_t pstride,
                           const uint8_t* w_s, size_t sstride,
                           const __m512i* qs, const float* d0, const float* d1,
                           int n_pairs, int nrows, int prefetch_ahead,
                           float* out_tok_major, int out_stride) noexcept {
    switch (tc) {
        case 1: vnni_2rows_dispatch_tile<1>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 2: vnni_2rows_dispatch_tile<2>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 3: vnni_2rows_dispatch_tile<3>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 4: vnni_2rows_dispatch_tile<4>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 5: vnni_2rows_dispatch_tile<5>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 6: vnni_2rows_dispatch_tile<6>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        case 7: vnni_2rows_dispatch_tile<7>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
        default: vnni_2rows_dispatch_tile<8>(w_p, pstride, w_s, sstride, qs, d0, d1, n_pairs, nrows, prefetch_ahead, out_tok_major, out_stride); break;
    }
}

constexpr int kFusedMaxChunkCap = 256;
constexpr int kFusedMaxSubCap   = kFusedMaxChunkCap / 8;
constexpr int kPanelKB          = 32;  // 32 blocks = 1024 cols -> 16 KB u8 panel + 2 KB scales (L1d resident!)

// Runtime-tunable AVX-512 fused expert token chunk cap (STRATA_NC_CPU_FUSED_CHUNK, default 160).
// Raising from 64 -> 160 keeps ~1000 KiB TLS scratch inside Zen 5's 1 MiB private L2 while eliminating
// repeated 3.19 MiB DDR5 weight sweeps + panel transposes for all cold groups <= 160 tokens!
inline int nc_fused_max_chunk() noexcept {
    static const int v = []() noexcept {
        const char* s = std::getenv("STRATA_NC_CPU_FUSED_CHUNK");
        if (!s || !s[0]) return 160;
        int x = std::atoi(s);
        if (x < 32) x = 32;
        if (x > kFusedMaxChunkCap) x = kFusedMaxChunkCap;
        x = (x & ~7);
        return (x >= 32) ? x : 32;
    }();
    return v;
}

inline size_t align64(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

// Unsigned +12 shifted E2M1 LUT: w_u8 = w_s8 + 12 in [0..24] so vpdpbusd(acc, w_u8, q_s8) needs ZERO sign-masking!
inline __m256i mxfp4_u8_plus12_lut256() noexcept {
    const __m128i lut128 = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0);
    return _mm256_broadcastsi128_si256(lut128);
}

// Compute exact integer bias -12 * sum_{k=0}^{31} q[k] for a 32-byte signed int8 Q8_1 block.
inline int32_t q8_block_bias_neg12(__m256i q) noexcept {
    const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), q);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    const __m128i t = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    const int32_t sum_q = _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
    return -12 * sum_q;
}

// Unpack two 16-byte MXFP4 blocks (rows rA and rB) into one ZMM: [wA[0..31] | wB[0..31]] as unsigned u8 (w_s8 + 12).
inline __m512i unpack_2rows_32_u8(const uint8_t* pA, const uint8_t* pB,
                                  __m256i lut256, __m256i m0f256) noexcept {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pA));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pB));
    const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    const __m256i lo  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw, m0f256));
    const __m256i hi  = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f256));
    const __m256i p_lo = _mm256_unpacklo_epi8(lo, hi);  // [wA[0..15] | wB[0..15]]
    const __m256i p_hi = _mm256_unpackhi_epi8(lo, hi);  // [wA[16..31] | wB[16..31]]
    const __m512i z0 = _mm512_inserti64x4(_mm512_castsi256_si512(p_lo), p_hi, 1);
    return _mm512_shuffle_i32x4(z0, z0, _MM_SHUFFLE(3, 1, 2, 0));
}

// Unpack & transpose 16 rows x `kb` blocks (32 cols/block) ONCE into L1d panel:
//   w_panel[b * 8 + kg] lane r (0..15) holds 4 unsigned u8 weights (w_s8 + 12) for row r, cols 4*kg..4*kg+3.
//   w_sc[b] lane r holds 0.5f * e8m0_to_f32(scale[r, k0+b]).
inline void unpack_16rows_panel_u8(const uint8_t* w_p, size_t pstride,
                                   const uint8_t* w_s, size_t sstride,
                                   int k0, int kb, int total_blocks,
                                   __m512i* w_panel, __m512* w_sc, uint8_t* w_live) noexcept {
    const __m256i lut256 = mxfp4_u8_plus12_lut256();
    const __m256i m0f256 = _mm256_set1_epi8(0x0F);

    const uint8_t* rp[16];
    const uint8_t* rs[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        rp[r] = w_p + static_cast<size_t>(r) * pstride + static_cast<size_t>(k0) * 16u;
        rs[r] = w_s + static_cast<size_t>(r) * sstride + static_cast<size_t>(k0);
    }

    const bool pf_next = (k0 + kb < total_blocks);
    for (int b = 0; b < kb; ++b) {
        alignas(64) float sc16[16];
        uint8_t or_e = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const uint8_t e = rs[r][b];
            or_e |= e;
            sc16[r] = e8m0_half_f32(e);
        }
        w_live[b] = (or_e != 0) ? 1u : 0u;
        if (or_e == 0) continue;
        w_sc[b] = _mm512_load_ps(sc16);

        const size_t boff = static_cast<size_t>(b) * 16u;
        if (pf_next && (b & 3) == 0) {
            const size_t pfoff = static_cast<size_t>(kb + b) * 16u;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                _mm_prefetch(reinterpret_cast<const char*>(rp[r] + pfoff), _MM_HINT_T0);
            }
        }

        // Pack z0..z3 = [r0..3 | r4..7], z4..z7 = [r8..11 | r12..15] -> 3-stage ZMM transpose yields exact row order 0..15!
        const __m512i z0 = unpack_2rows_32_u8(rp[0]  + boff, rp[4]  + boff, lut256, m0f256);
        const __m512i z1 = unpack_2rows_32_u8(rp[1]  + boff, rp[5]  + boff, lut256, m0f256);
        const __m512i z2 = unpack_2rows_32_u8(rp[2]  + boff, rp[6]  + boff, lut256, m0f256);
        const __m512i z3 = unpack_2rows_32_u8(rp[3]  + boff, rp[7]  + boff, lut256, m0f256);
        const __m512i z4 = unpack_2rows_32_u8(rp[8]  + boff, rp[12] + boff, lut256, m0f256);
        const __m512i z5 = unpack_2rows_32_u8(rp[9]  + boff, rp[13] + boff, lut256, m0f256);
        const __m512i z6 = unpack_2rows_32_u8(rp[10] + boff, rp[14] + boff, lut256, m0f256);
        const __m512i z7 = unpack_2rows_32_u8(rp[11] + boff, rp[15] + boff, lut256, m0f256);

        const __m512i t0 = _mm512_unpacklo_epi32(z0, z1);
        const __m512i t1 = _mm512_unpackhi_epi32(z0, z1);
        const __m512i t2 = _mm512_unpacklo_epi32(z2, z3);
        const __m512i t3 = _mm512_unpackhi_epi32(z2, z3);
        const __m512i t4 = _mm512_unpacklo_epi32(z4, z5);
        const __m512i t5 = _mm512_unpackhi_epi32(z4, z5);
        const __m512i t6 = _mm512_unpacklo_epi32(z6, z7);
        const __m512i t7 = _mm512_unpackhi_epi32(z6, z7);

        const __m512i u0 = _mm512_unpacklo_epi64(t0, t2);
        const __m512i u1 = _mm512_unpackhi_epi64(t0, t2);
        const __m512i u2 = _mm512_unpacklo_epi64(t1, t3);
        const __m512i u3 = _mm512_unpackhi_epi64(t1, t3);
        const __m512i u4 = _mm512_unpacklo_epi64(t4, t6);
        const __m512i u5 = _mm512_unpackhi_epi64(t4, t6);
        const __m512i u6 = _mm512_unpacklo_epi64(t5, t7);
        const __m512i u7 = _mm512_unpackhi_epi64(t5, t7);

        __m512i* dst = w_panel + b * 8;
        dst[0] = _mm512_shuffle_i32x4(u0, u4, _MM_SHUFFLE(2, 0, 2, 0));
        dst[1] = _mm512_shuffle_i32x4(u1, u5, _MM_SHUFFLE(2, 0, 2, 0));
        dst[2] = _mm512_shuffle_i32x4(u2, u6, _MM_SHUFFLE(2, 0, 2, 0));
        dst[3] = _mm512_shuffle_i32x4(u3, u7, _MM_SHUFFLE(2, 0, 2, 0));
        dst[4] = _mm512_shuffle_i32x4(u0, u4, _MM_SHUFFLE(3, 1, 3, 1));
        dst[5] = _mm512_shuffle_i32x4(u1, u5, _MM_SHUFFLE(3, 1, 3, 1));
        dst[6] = _mm512_shuffle_i32x4(u2, u6, _MM_SHUFFLE(3, 1, 3, 1));
        dst[7] = _mm512_shuffle_i32x4(u3, u7, _MM_SHUFFLE(3, 1, 3, 1));
    }
}

// Pure broadcast-VNNI 16-row x NT-token GEMM microkernel over L1d-resident unpacked panel:
// Inner loop is 89% pure vpdpbusd (with {1to16} embedded memory broadcast), ZERO horizontal reduction!
template <int NT>
inline void vnni_16xNT_from_panel(const __m512i* __restrict__ w_panel,
                                  const __m512*  __restrict__ w_sc,
                                  const uint8_t* __restrict__ w_live,
                                  const int32_t* __restrict__ q_dw,
                                  const float*   __restrict__ q_d,
                                  const int32_t* __restrict__ q_bias,
                                  int kb,
                                  __m512 acc_f[NT]) noexcept {
    for (int b = 0; b < kb; ++b) {
        if (!w_live[b]) continue;
        const __m512i* wp = w_panel + b * 8;
        const __m512   sc = w_sc[b];
        const int32_t* qb = q_dw + (b * NT) * 8;
        const float*   db = q_d + b * NT;
        const int32_t* bb = q_bias + b * NT;

        __m512i acc_i[NT];
        #pragma unroll
        for (int m = 0; m < NT; ++m) acc_i[m] = _mm512_set1_epi32(bb[m]);

        #pragma unroll
        for (int kg = 0; kg < 8; ++kg) {
            const __m512i wv = wp[kg];
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                acc_i[m] = _mm512_dpbusd_epi32(acc_i[m], wv, _mm512_set1_epi32(qb[m * 8 + kg]));
            }
        }

        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const __m512 s = _mm512_mul_ps(sc, _mm512_set1_ps(db[m]));
            acc_f[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_i[m]), s, acc_f[m]);
        }
    }
}

inline void run_16xNT_panel(int tc,
                            const __m512i* w_panel, const __m512* w_sc, const uint8_t* w_live,
                            const int32_t* q_dw, const float* q_d, const int32_t* q_bias,
                            int kb, __m512* acc_f) noexcept {
    switch (tc) {
        case 1: vnni_16xNT_from_panel<1>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 2: vnni_16xNT_from_panel<2>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 3: vnni_16xNT_from_panel<3>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 4: vnni_16xNT_from_panel<4>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 5: vnni_16xNT_from_panel<5>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 6: vnni_16xNT_from_panel<6>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        case 7: vnni_16xNT_from_panel<7>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
        default: vnni_16xNT_from_panel<8>(w_panel, w_sc, w_live, q_dw, q_d, q_bias, kb, acc_f); break;
    }
}

inline void quant_32_to_q8_gemm(__m512 a, __m512 b,
                                int32_t* out_dw8, float& out_d, int32_t& out_bias) noexcept {
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    if (amax < 1e-30f) {
        out_d = 0.0f;
        out_bias = 0;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_dw8), _mm256_setzero_si256());
        return;
    }
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    out_d = amax * (1.0f / 127.0f);
    const __m512 vid = _mm512_set1_ps(127.0f / amax);
    const __m512i q0 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, _mm512_cvtps_epi32(_mm512_mul_ps(a, vid))));
    const __m512i q1 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, _mm512_cvtps_epi32(_mm512_mul_ps(b, vid))));
    const __m256i qb = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_cvtsepi32_epi8(q0)),
                                               _mm512_cvtsepi32_epi8(q1), 1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_dw8), qb);
    out_bias = q8_block_bias_neg12(qb);
}

inline bool nc_vnni_panel_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* s = std::getenv("STRATA_NC_VNNI_PANEL");
        return !s || !s[0] || s[0] != '0';
    }();
    return on;
}

}  // namespace

int nc_mxfp4_expert_fused_chunk_cap() noexcept {
    return nc_fused_max_chunk();
}

size_t nc_mxfp4_expert_fused_scratch_bytes(int H, int I) noexcept {
    const size_t mc = static_cast<size_t>(nc_fused_max_chunk());
    const size_t hb = static_cast<size_t>(H >> 5);
    const size_t ib = static_cast<size_t>(I >> 5);
    const size_t w1_q_b   = align64(hb * mc * 32u);
    const size_t w1_d_b   = align64(hb * mc * sizeof(float));
    const size_t w2_q_b   = align64(ib * mc * 32u);
    const size_t w2_d_b   = align64(ib * mc * sizeof(float));
    const size_t w1_out_b = align64(mc * 4u * sizeof(__m512));
    const size_t w2_acc_b = align64(mc * sizeof(__m512));
    return 64u + w1_q_b + 2u * w1_d_b + w2_q_b + 2u * w2_d_b + w1_out_b + w2_acc_b;
}

// Fused 1-expert-per-worker AVX-512 VNNI prefill kernel:
// - Panel-transposed 16x8 broadcast-VNNI GEMM (unpacks each 16-row weight strip ONCE into L1d across all <=max_chunk tokens!)
// - Inner loop is 89% pure vpdpbusd with {1to16} embedded broadcast, zero horizontal reductions, zero DDR5 inter round-trip!
void nc_mxfp4_expert_fused_avx512_vnni_impl(const uint8_t* w1_packed, size_t w1_pstride,
                                            const uint8_t* w1_scale,  size_t w1_sstride,
                                            const uint8_t* w2_packed, size_t w2_pstride,
                                            const uint8_t* w2_scale,  size_t w2_sstride,
                                            const NcCpuActQ8_1* x_q8_all, size_t kq_per_H,
                                            const int* tok_ids, const float* tok_wts, int cnt,
                                            int H, int I, float clamp_scale,
                                            float* my_out,
                                            void* tls_scratch, size_t tls_scratch_bytes) noexcept {
    if (cnt <= 0) return;
    assert((H & 63) == 0 && (I & 63) == 0 && tls_scratch != nullptr &&
           tls_scratch_bytes >= nc_mxfp4_expert_fused_scratch_bytes(H, I));
    if ((H & 63) != 0 || (I & 63) != 0 || !tls_scratch ||
        tls_scratch_bytes < nc_mxfp4_expert_fused_scratch_bytes(H, I)) {
        return;
    }
    const int max_chunk = nc_fused_max_chunk();
    const size_t mc = static_cast<size_t>(max_chunk);
    const int hb = H >> 5;
    const int ib = I >> 5;
    const int ip = I >> 6;
    const uintptr_t base_addr = (reinterpret_cast<uintptr_t>(tls_scratch) + 63u) & ~uintptr_t(63u);
    uint8_t* ptr = reinterpret_cast<uint8_t*>(base_addr);

    if (!nc_vnni_panel_enabled() || cnt < 2) {
        // Fallback / cnt==1: legacy 2-row streaming VNNI avoids 16-row transpose overhead on 1-token cold experts
        const int hp = H >> 6;
        const int prefetch_ahead = nc_prefetch_distance();
        const size_t w1_qs_b = align64(static_cast<size_t>(hp) * mc * 64u);
        const size_t w1_d_b  = align64(static_cast<size_t>(hp) * mc * sizeof(float));
        const size_t w2_qs_b = align64(static_cast<size_t>(ip) * mc * 64u);
        const size_t w2_d_b  = align64(static_cast<size_t>(ip) * mc * sizeof(float));
        __m512i* w1_qs_all = reinterpret_cast<__m512i*>(ptr); ptr += w1_qs_b;
        float*   w1_d0_all = reinterpret_cast<float*>(ptr);   ptr += w1_d_b;
        float*   w1_d1_all = reinterpret_cast<float*>(ptr);   ptr += w1_d_b;
        __m512i* w2_qs_all = reinterpret_cast<__m512i*>(ptr); ptr += w2_qs_b;
        float*   w2_d0_all = reinterpret_cast<float*>(ptr);   ptr += w2_d_b;
        float*   w2_d1_all = reinterpret_cast<float*>(ptr);

        for (int c0 = 0; c0 < cnt; c0 += max_chunk) {
            const int B = (cnt - c0 < max_chunk) ? (cnt - c0) : max_chunk;
            const int nb = (B + 7) >> 3;
            int sb_tc[kFusedMaxSubCap], sb_w1_off[kFusedMaxSubCap], sb_w2_off[kFusedMaxSubCap];
            int w1_cur = 0, w2_cur = 0;
            for (int sb = 0; sb < nb; ++sb) {
                const int tc = ((B - sb * 8) < 8) ? (B - sb * 8) : 8;
                sb_tc[sb] = tc; sb_w1_off[sb] = w1_cur; sb_w2_off[sb] = w2_cur;
                for (int p = 0; p < hp; ++p) {
                    for (int m = 0; m < tc; ++m) {
                        const int tok = tok_ids[c0 + sb * 8 + m];
                        const NcCpuActQ8_1& a0 = x_q8_all[static_cast<size_t>(tok) * kq_per_H + 2 * p];
                        const NcCpuActQ8_1& a1 = x_q8_all[static_cast<size_t>(tok) * kq_per_H + 2 * p + 1];
                        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs));
                        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs));
                        const int idx = w1_cur + p * tc + m;
                        w1_qs_all[idx] = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                        w1_d0_all[idx] = a0.d;
                        w1_d1_all[idx] = a1.d;
                    }
                }
                w1_cur += hp * tc;
                w2_cur += ip * tc;
            }
            alignas(64) float w1_tile_out[8 * 64];
            for (int p_out = 0; p_out < ip; ++p_out) {
                const int r0 = p_out * 64;
                const uint8_t* wp = w1_packed + static_cast<size_t>(r0) * w1_pstride;
                const uint8_t* ws = w1_scale  + static_cast<size_t>(r0) * w1_sstride;
                for (int sb = 0; sb < nb; ++sb) {
                    const int tc = sb_tc[sb];
                    const int w1o = sb_w1_off[sb];
                    run_2rows_tile(tc, wp, w1_pstride, ws, w1_sstride,
                                   w1_qs_all + w1o, w1_d0_all + w1o, w1_d1_all + w1o,
                                   hp, 64, prefetch_ahead, w1_tile_out, 64);
                    const int w2o = sb_w2_off[sb] + p_out * tc;
                    for (int m = 0; m < tc; ++m) {
                        const float* tm = w1_tile_out + m * 64;
                        const __m512 y0 = clamped_relu2_avx512(_mm512_load_ps(tm + 0),  clamp_scale);
                        const __m512 y1 = clamped_relu2_avx512(_mm512_load_ps(tm + 16), clamp_scale);
                        const __m512 y2 = clamped_relu2_avx512(_mm512_load_ps(tm + 32), clamp_scale);
                        const __m512 y3 = clamped_relu2_avx512(_mm512_load_ps(tm + 48), clamp_scale);
                        quant_64_to_packed_q8(y0, y1, y2, y3,
                                              w2_qs_all[w2o + m], w2_d0_all[w2o + m], w2_d1_all[w2o + m]);
                    }
                }
            }
            alignas(64) float w2_tile_out[8 * 32];
            for (int r0 = 0; r0 < H; r0 += 32) {
                const int nrows = (H - r0 < 32) ? (H - r0) : 32;
                const uint8_t* wp = w2_packed + static_cast<size_t>(r0) * w2_pstride;
                const uint8_t* ws = w2_scale  + static_cast<size_t>(r0) * w2_sstride;
                for (int sb = 0; sb < nb; ++sb) {
                    const int tc = sb_tc[sb];
                    const int w2o = sb_w2_off[sb];
                    run_2rows_tile(tc, wp, w2_pstride, ws, w2_sstride,
                                   w2_qs_all + w2o, w2_d0_all + w2o, w2_d1_all + w2o,
                                   ip, nrows, prefetch_ahead, w2_tile_out, 32);
                    for (int m = 0; m < tc; ++m) {
                        const int tok = tok_ids[c0 + sb * 8 + m];
                        const float wt = tok_wts[c0 + sb * 8 + m];
                        float* dst = my_out + static_cast<size_t>(tok) * static_cast<size_t>(H) + r0;
                        const float* src = w2_tile_out + m * 32;
                        if (nrows == 32) {
                            const __m512 vwt = _mm512_set1_ps(wt);
                            _mm512_storeu_ps(dst + 0,  _mm512_fmadd_ps(_mm512_load_ps(src + 0),  vwt, _mm512_loadu_ps(dst + 0)));
                            _mm512_storeu_ps(dst + 16, _mm512_fmadd_ps(_mm512_load_ps(src + 16), vwt, _mm512_loadu_ps(dst + 16)));
                        } else {
                            for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                        }
                    }
                }
            }
        }
        return;
    }

    const size_t w1_q_b   = align64(static_cast<size_t>(hb) * mc * 32u);
    const size_t w1_d_b   = align64(static_cast<size_t>(hb) * mc * sizeof(float));
    const size_t w2_q_b   = align64(static_cast<size_t>(ib) * mc * 32u);
    const size_t w2_d_b   = align64(static_cast<size_t>(ib) * mc * sizeof(float));
    const size_t w1_out_b = align64(mc * 4u * sizeof(__m512));

    int32_t* w1_q_dw   = reinterpret_cast<int32_t*>(ptr); ptr += w1_q_b;
    float*   w1_q_d    = reinterpret_cast<float*>(ptr);   ptr += w1_d_b;
    int32_t* w1_q_bias = reinterpret_cast<int32_t*>(ptr); ptr += w1_d_b;
    int32_t* w2_q_dw   = reinterpret_cast<int32_t*>(ptr); ptr += w2_q_b;
    float*   w2_q_d    = reinterpret_cast<float*>(ptr);   ptr += w2_d_b;
    int32_t* w2_q_bias = reinterpret_cast<int32_t*>(ptr); ptr += w2_d_b;
    __m512*  w1_out    = reinterpret_cast<__m512*>(ptr);  ptr += w1_out_b;
    __m512*  w2_acc    = reinterpret_cast<__m512*>(ptr);

    alignas(64) __m512i w_panel[kPanelKB * 8];
    alignas(64) __m512  w_sc[kPanelKB];
    alignas(64) uint8_t w_live[kPanelKB];

    for (int c0 = 0; c0 < cnt; c0 += max_chunk) {
        const int B = (cnt - c0 < max_chunk) ? (cnt - c0) : max_chunk;
        const int nb = (B + 7) >> 3;
        int sb_tc[kFusedMaxSubCap];
        int sb_w1_off[kFusedMaxSubCap];
        int sb_w2_off[kFusedMaxSubCap];
        int w1_cur = 0, w2_cur = 0;
        for (int sb = 0; sb < nb; ++sb) {
            const int tc = ((B - sb * 8) < 8) ? (B - sb * 8) : 8;
            sb_tc[sb] = tc;
            sb_w1_off[sb] = w1_cur;
            sb_w2_off[sb] = w2_cur;
            for (int b = 0; b < hb; ++b) {
                for (int m = 0; m < tc; ++m) {
                    const int tok = tok_ids[c0 + sb * 8 + m];
                    const NcCpuActQ8_1& a = x_q8_all[static_cast<size_t>(tok) * kq_per_H + b];
                    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
                    const int idx = w1_cur + b * tc + m;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(w1_q_dw + idx * 8), qv);
                    w1_q_d[idx] = a.d;
                    w1_q_bias[idx] = q8_block_bias_neg12(qv);
                }
            }
            w1_cur += hb * tc;
            w2_cur += ib * tc;
        }

        // Phase A (W1): 64 rows = 4 x 16-row panels; each 16-row panel is unpacked ONCE into L1d across all nb sub-batches!
        for (int p_out = 0; p_out < ip; ++p_out) {
            const int r_base = p_out * 64;
            for (int q = 0; q < 4; ++q) {
                const int r0 = r_base + q * 16;
                const uint8_t* wp = w1_packed + static_cast<size_t>(r0) * w1_pstride;
                const uint8_t* ws = w1_scale  + static_cast<size_t>(r0) * w1_sstride;
                for (int k0 = 0; k0 < hb; k0 += kPanelKB) {
                    const int kb = (hb - k0 < kPanelKB) ? (hb - k0) : kPanelKB;
                    unpack_16rows_panel_u8(wp, w1_pstride, ws, w1_sstride, k0, kb, hb, w_panel, w_sc, w_live);
                    for (int sb = 0; sb < nb; ++sb) {
                        const int tc = sb_tc[sb];
                        const int b_off = sb_w1_off[sb] + k0 * tc;
                        __m512 acc[8];
                        if (k0 == 0) {
                            for (int m = 0; m < tc; ++m) acc[m] = _mm512_setzero_ps();
                        } else {
                            for (int m = 0; m < tc; ++m) acc[m] = w1_out[(sb * 8 + m) * 4 + q];
                        }
                        run_16xNT_panel(tc, w_panel, w_sc, w_live,
                                        w1_q_dw + b_off * 8, w1_q_d + b_off, w1_q_bias + b_off,
                                        kb, acc);
                        for (int m = 0; m < tc; ++m) w1_out[(sb * 8 + m) * 4 + q] = acc[m];
                    }
                }
            }
            // Clamped ReLU^2 + direct quantize of 64 contiguous outputs -> L2-resident W2 Q8_1 GEMM layout!
            for (int sb = 0; sb < nb; ++sb) {
                const int tc = sb_tc[sb];
                const int w2_b0 = sb_w2_off[sb] + (2 * p_out + 0) * tc;
                const int w2_b1 = sb_w2_off[sb] + (2 * p_out + 1) * tc;
                for (int m = 0; m < tc; ++m) {
                    const int tm = sb * 8 + m;
                    const __m512 y0 = clamped_relu2_avx512(w1_out[tm * 4 + 0], clamp_scale);
                    const __m512 y1 = clamped_relu2_avx512(w1_out[tm * 4 + 1], clamp_scale);
                    const __m512 y2 = clamped_relu2_avx512(w1_out[tm * 4 + 2], clamp_scale);
                    const __m512 y3 = clamped_relu2_avx512(w1_out[tm * 4 + 3], clamp_scale);
                    quant_32_to_q8_gemm(y0, y1, w2_q_dw + (w2_b0 + m) * 8, w2_q_d[w2_b0 + m], w2_q_bias[w2_b0 + m]);
                    quant_32_to_q8_gemm(y2, y3, w2_q_dw + (w2_b1 + m) * 8, w2_q_d[w2_b1 + m], w2_q_bias[w2_b1 + m]);
                }
            }
        }

        // Phase B (W2): 16-row panels across K-strips of 32 blocks (1024 cols); unpacked ONCE per strip across all B tokens!
        for (int r0 = 0; r0 < H; r0 += 16) {
            const uint8_t* wp = w2_packed + static_cast<size_t>(r0) * w2_pstride;
            const uint8_t* ws = w2_scale  + static_cast<size_t>(r0) * w2_sstride;
            for (int k0 = 0; k0 < ib; k0 += kPanelKB) {
                const int kb = (ib - k0 < kPanelKB) ? (ib - k0) : kPanelKB;
                unpack_16rows_panel_u8(wp, w2_pstride, ws, w2_sstride, k0, kb, ib, w_panel, w_sc, w_live);
                for (int sb = 0; sb < nb; ++sb) {
                    const int tc = sb_tc[sb];
                    const int b_off = sb_w2_off[sb] + k0 * tc;
                    __m512 acc[8];
                    if (k0 == 0) {
                        for (int m = 0; m < tc; ++m) acc[m] = _mm512_setzero_ps();
                    } else {
                        for (int m = 0; m < tc; ++m) acc[m] = w2_acc[sb * 8 + m];
                    }
                    run_16xNT_panel(tc, w_panel, w_sc, w_live,
                                    w2_q_dw + b_off * 8, w2_q_d + b_off, w2_q_bias + b_off,
                                    kb, acc);
                    for (int m = 0; m < tc; ++m) w2_acc[sb * 8 + m] = acc[m];
                }
            }
            for (int m = 0; m < B; ++m) {
                const int tok = tok_ids[c0 + m];
                const __m512 vwt = _mm512_set1_ps(tok_wts[c0 + m]);
                float* dst = my_out + static_cast<size_t>(tok) * static_cast<size_t>(H) + r0;
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(w2_acc[m], vwt, _mm512_loadu_ps(dst)));
            }
        }
    }
}

// Phase 13A: Exact ReLU^2 zero-skipping fused 1-expert-per-worker AVX-512 kernel for Split-64 column-major W2.
void nc_mxfp4_w2_colmajor_1tok_avx512_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                           const float* inter, int I, float weight, float* dst128) noexcept;

size_t nc_mxfp4_expert_fused_colmajor_scratch_bytes(int H, int I) noexcept {
    const int mc_raw = nc_fused_max_chunk();
    const size_t mc = static_cast<size_t>(mc_raw < 64 ? mc_raw : 64);
    const size_t hb = static_cast<size_t>(H >> 5);
    const size_t w1_q_b    = align64(hb * mc * 32u);
    const size_t w1_d_b    = align64(hb * mc * sizeof(float));
    const size_t w1_out_b  = align64(mc * 4u * sizeof(__m512));
    const size_t inter_b   = align64(static_cast<size_t>(I) * mc * sizeof(float));
    const size_t mask_b    = align64(static_cast<size_t>(I) * sizeof(uint64_t));
    const size_t acc_b     = align64(mc * 128u * sizeof(float));
    return 64u + w1_q_b + 2u * w1_d_b + w1_out_b + inter_b + mask_b + acc_b;
}

void nc_mxfp4_expert_fused_colmajor_avx512_impl(const uint8_t* w1_packed, size_t w1_pstride,
                                                const uint8_t* w1_scale,  size_t w1_sstride,
                                                const uint8_t* w2_packed, const uint8_t* w2_scale,
                                                const NcCpuActQ8_1* x_q8_all, size_t kq_per_H,
                                                const int* tok_ids, const float* tok_wts, int cnt,
                                                int H, int I, float clamp_scale,
                                                float* my_out,
                                                void* tls_scratch, size_t tls_scratch_bytes) noexcept {
    if (cnt <= 0) return;
    if ((H & 127) != 0 || (I & 63) != 0 || !tls_scratch ||
        tls_scratch_bytes < nc_mxfp4_expert_fused_colmajor_scratch_bytes(H, I)) {
        return;
    }
    const int mc_raw = nc_fused_max_chunk();
    const int max_chunk = (mc_raw < 64) ? mc_raw : 64;
    const size_t mc = static_cast<size_t>(max_chunk);
    const int hb = H >> 5;
    const int ib = I >> 5;
    const int ip = I >> 6;
    const int n_pieces = H >> 7;
    const uintptr_t base_addr = (reinterpret_cast<uintptr_t>(tls_scratch) + 63u) & ~uintptr_t(63u);
    uint8_t* ptr = reinterpret_cast<uint8_t*>(base_addr);

    if (!nc_vnni_panel_enabled() || cnt < 2) {
        const int hp = H >> 6;
        const int prefetch_ahead = nc_prefetch_distance();
        const size_t w1_qs_b = align64(static_cast<size_t>(hp) * 64u);
        const size_t w1_d_b  = align64(static_cast<size_t>(hp) * sizeof(float));
        __m512i* w1_qs = reinterpret_cast<__m512i*>(ptr); ptr += w1_qs_b;
        float*   w1_d0 = reinterpret_cast<float*>(ptr);   ptr += w1_d_b;
        float*   w1_d1 = reinterpret_cast<float*>(ptr);   ptr += w1_d_b;
        float*   inter = reinterpret_cast<float*>(ptr);

        const size_t piece_pstride = static_cast<size_t>(I) * 64u;
        const size_t piece_sstride = static_cast<size_t>(ib) * 128u;
        alignas(64) float w1_tile_out[64];
        for (int t = 0; t < cnt; ++t) {
            const int tok = tok_ids[t];
            for (int p = 0; p < hp; ++p) {
                const NcCpuActQ8_1& a0 = x_q8_all[static_cast<size_t>(tok) * kq_per_H + 2 * p];
                const NcCpuActQ8_1& a1 = x_q8_all[static_cast<size_t>(tok) * kq_per_H + 2 * p + 1];
                const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0.qs));
                const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1.qs));
                w1_qs[p] = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                w1_d0[p] = a0.d;
                w1_d1[p] = a1.d;
            }
            for (int p_out = 0; p_out < ip; ++p_out) {
                const int r0 = p_out * 64;
                run_2rows_tile(1, w1_packed + static_cast<size_t>(r0) * w1_pstride, w1_pstride,
                               w1_scale + static_cast<size_t>(r0) * w1_sstride, w1_sstride,
                               w1_qs, w1_d0, w1_d1, hp, 64, prefetch_ahead, w1_tile_out, 64);
                _mm512_store_ps(inter + r0 + 0,  clamped_relu2_avx512(_mm512_load_ps(w1_tile_out + 0),  clamp_scale));
                _mm512_store_ps(inter + r0 + 16, clamped_relu2_avx512(_mm512_load_ps(w1_tile_out + 16), clamp_scale));
                _mm512_store_ps(inter + r0 + 32, clamped_relu2_avx512(_mm512_load_ps(w1_tile_out + 32), clamp_scale));
                _mm512_store_ps(inter + r0 + 48, clamped_relu2_avx512(_mm512_load_ps(w1_tile_out + 48), clamp_scale));
            }
            float* dst_tok = my_out + static_cast<size_t>(tok) * static_cast<size_t>(H);
            const float wt = tok_wts[t];
            for (int pc = 0; pc < n_pieces; ++pc) {
                nc_mxfp4_w2_colmajor_1tok_avx512_impl(
                    w2_packed + static_cast<size_t>(pc) * piece_pstride,
                    w2_scale  + static_cast<size_t>(pc) * piece_sstride,
                    inter, I, wt, dst_tok + pc * 128);
            }
        }
        return;
    }

    const size_t w1_q_b   = align64(static_cast<size_t>(hb) * mc * 32u);
    const size_t w1_d_b   = align64(static_cast<size_t>(hb) * mc * sizeof(float));
    const size_t w1_out_b = align64(mc * 4u * sizeof(__m512));
    const size_t inter_b  = align64(static_cast<size_t>(I) * mc * sizeof(float));
    const size_t mask_b   = align64(static_cast<size_t>(I) * sizeof(uint64_t));

    int32_t*  w1_q_dw   = reinterpret_cast<int32_t*>(ptr);  ptr += w1_q_b;
    float*    w1_q_d    = reinterpret_cast<float*>(ptr);    ptr += w1_d_b;
    int32_t*  w1_q_bias = reinterpret_cast<int32_t*>(ptr);  ptr += w1_d_b;
    __m512*   w1_out    = reinterpret_cast<__m512*>(ptr);   ptr += w1_out_b;
    float*    inter_col = reinterpret_cast<float*>(ptr);    ptr += inter_b;
    uint64_t* col_mask  = reinterpret_cast<uint64_t*>(ptr); ptr += mask_b;
    float*    acc_buf   = reinterpret_cast<float*>(ptr);

    alignas(64) __m512i w_panel[kPanelKB * 8];
    alignas(64) __m512  w_sc[kPanelKB];
    alignas(64) uint8_t w_live[kPanelKB];

    const __m512i lut512 = mxfp4_signed_lut512();
    const __m512i mask0f512 = _mm512_set1_epi8(0x0F);
    const __m512 vzero = _mm512_setzero_ps();
    const size_t piece_pstride = static_cast<size_t>(I) * 64u;
    const size_t piece_sstride = static_cast<size_t>(ib) * 128u;

    for (int c0 = 0; c0 < cnt; c0 += max_chunk) {
        const int B = (cnt - c0 < max_chunk) ? (cnt - c0) : max_chunk;
        const int nb = (B + 7) >> 3;
        int sb_tc[kFusedMaxSubCap];
        int sb_w1_off[kFusedMaxSubCap];
        int w1_cur = 0;
        for (int sb = 0; sb < nb; ++sb) {
            const int tc = ((B - sb * 8) < 8) ? (B - sb * 8) : 8;
            sb_tc[sb] = tc;
            sb_w1_off[sb] = w1_cur;
            for (int b = 0; b < hb; ++b) {
                for (int m = 0; m < tc; ++m) {
                    const int tok = tok_ids[c0 + sb * 8 + m];
                    const NcCpuActQ8_1& a = x_q8_all[static_cast<size_t>(tok) * kq_per_H + b];
                    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
                    const int idx = w1_cur + b * tc + m;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(w1_q_dw + idx * 8), qv);
                    w1_q_d[idx] = a.d;
                    w1_q_bias[idx] = q8_block_bias_neg12(qv);
                }
            }
            w1_cur += hb * tc;
        }

        std::memset(col_mask, 0, static_cast<size_t>(I) * sizeof(uint64_t));

        for (int p_out = 0; p_out < ip; ++p_out) {
            const int r_base = p_out * 64;
            for (int q = 0; q < 4; ++q) {
                const int r0 = r_base + q * 16;
                const uint8_t* wp = w1_packed + static_cast<size_t>(r0) * w1_pstride;
                const uint8_t* ws = w1_scale  + static_cast<size_t>(r0) * w1_sstride;
                for (int k0 = 0; k0 < hb; k0 += kPanelKB) {
                    const int kb = (hb - k0 < kPanelKB) ? (hb - k0) : kPanelKB;
                    unpack_16rows_panel_u8(wp, w1_pstride, ws, w1_sstride, k0, kb, hb, w_panel, w_sc, w_live);
                    for (int sb = 0; sb < nb; ++sb) {
                        const int tc = sb_tc[sb];
                        const int b_off = sb_w1_off[sb] + k0 * tc;
                        __m512 acc[8];
                        if (k0 == 0) {
                            for (int m = 0; m < tc; ++m) acc[m] = _mm512_setzero_ps();
                        } else {
                            for (int m = 0; m < tc; ++m) acc[m] = w1_out[(sb * 8 + m) * 4 + q];
                        }
                        run_16xNT_panel(tc, w_panel, w_sc, w_live,
                                        w1_q_dw + b_off * 8, w1_q_d + b_off, w1_q_bias + b_off,
                                        kb, acc);
                        for (int m = 0; m < tc; ++m) w1_out[(sb * 8 + m) * 4 + q] = acc[m];
                    }
                }
            }
            alignas(64) float tmp[64];
            for (int m = 0; m < B; ++m) {
                const __m512 y0 = clamped_relu2_avx512(w1_out[m * 4 + 0], clamp_scale);
                const __m512 y1 = clamped_relu2_avx512(w1_out[m * 4 + 1], clamp_scale);
                const __m512 y2 = clamped_relu2_avx512(w1_out[m * 4 + 2], clamp_scale);
                const __m512 y3 = clamped_relu2_avx512(w1_out[m * 4 + 3], clamp_scale);
                const uint64_t nz64 =
                    static_cast<uint64_t>(_mm512_cmp_ps_mask(y0, vzero, _CMP_NEQ_OQ)) |
                    (static_cast<uint64_t>(_mm512_cmp_ps_mask(y1, vzero, _CMP_NEQ_OQ)) << 16) |
                    (static_cast<uint64_t>(_mm512_cmp_ps_mask(y2, vzero, _CMP_NEQ_OQ)) << 32) |
                    (static_cast<uint64_t>(_mm512_cmp_ps_mask(y3, vzero, _CMP_NEQ_OQ)) << 48);
                if (!nz64) continue;
                _mm512_store_ps(tmp + 0,  y0);
                _mm512_store_ps(tmp + 16, y1);
                _mm512_store_ps(tmp + 32, y2);
                _mm512_store_ps(tmp + 48, y3);
                const uint64_t bit_m = 1ULL << m;
                uint64_t bits = nz64;
                while (bits) {
                    const int j = nc_ctz64_avx512(bits);
                    bits &= bits - 1ULL;
                    const int col = r_base + j;
                    col_mask[col] |= bit_m;
                    inter_col[static_cast<size_t>(col) * static_cast<size_t>(B) + static_cast<size_t>(m)] = tmp[j];
                }
            }
        }

        for (int pc = 0; pc < n_pieces; ++pc) {
            const uint8_t* p_pack = w2_packed + static_cast<size_t>(pc) * piece_pstride;
            const uint8_t* p_scl  = w2_scale  + static_cast<size_t>(pc) * piece_sstride;
            std::memset(acc_buf, 0, static_cast<size_t>(B) * 128u * sizeof(float));

            for (int b = 0; b < ib; ++b) {
                const uint64_t* bm = col_mask + b * 32;
                uint64_t blk_any = 0ULL;
                for (int k = 0; k < 32; ++k) blk_any |= bm[k];
                if (!blk_any) continue;

                const uint8_t* sb = p_scl + static_cast<size_t>(b) * 128u;
                const __m512 sc0 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 0)));
                const __m512 sc1 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 16)));
                const __m512 sc2 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 32)));
                const __m512 sc3 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 48)));
                const __m512 sc4 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 64)));
                const __m512 sc5 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 80)));
                const __m512 sc6 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 96)));
                const __m512 sc7 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 112)));

                for (int k = 0; k < 32; ++k) {
                    uint64_t cm = bm[k];
                    if (!cm) continue;
                    const int col = b * 32 + k;
                    const __m512i raw = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p_pack + static_cast<size_t>(col) * 64u));
                    const __m512i ql  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(raw, mask0f512));
                    const __m512i qh  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f512));
                    const __m512 sw0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(ql))),       sc0);
                    const __m512 sw1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 1))), sc1);
                    const __m512 sw2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 2))), sc2);
                    const __m512 sw3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 3))), sc3);
                    const __m512 sw4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qh))),       sc4);
                    const __m512 sw5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 1))), sc5);
                    const __m512 sw6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 2))), sc6);
                    const __m512 sw7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 3))), sc7);

                    const float* ic = inter_col + static_cast<size_t>(col) * static_cast<size_t>(B);
                    while (cm) {
                        const int m = nc_ctz64_avx512(cm);
                        cm &= cm - 1ULL;
                        const __m512 va = _mm512_set1_ps(ic[m]);
                        float* am = acc_buf + static_cast<size_t>(m) * 128u;
                        _mm512_store_ps(am + 0,   _mm512_fmadd_ps(sw0, va, _mm512_load_ps(am + 0)));
                        _mm512_store_ps(am + 16,  _mm512_fmadd_ps(sw1, va, _mm512_load_ps(am + 16)));
                        _mm512_store_ps(am + 32,  _mm512_fmadd_ps(sw2, va, _mm512_load_ps(am + 32)));
                        _mm512_store_ps(am + 48,  _mm512_fmadd_ps(sw3, va, _mm512_load_ps(am + 48)));
                        _mm512_store_ps(am + 64,  _mm512_fmadd_ps(sw4, va, _mm512_load_ps(am + 64)));
                        _mm512_store_ps(am + 80,  _mm512_fmadd_ps(sw5, va, _mm512_load_ps(am + 80)));
                        _mm512_store_ps(am + 96,  _mm512_fmadd_ps(sw6, va, _mm512_load_ps(am + 96)));
                        _mm512_store_ps(am + 112, _mm512_fmadd_ps(sw7, va, _mm512_load_ps(am + 112)));
                    }
                }
            }

            const int r0 = pc * 128;
            for (int m = 0; m < B; ++m) {
                const int tok = tok_ids[c0 + m];
                const __m512 vwt = _mm512_set1_ps(tok_wts[c0 + m]);
                const float* am = acc_buf + static_cast<size_t>(m) * 128u;
                float* dst = my_out + static_cast<size_t>(tok) * static_cast<size_t>(H) + r0;
                _mm512_storeu_ps(dst + 0,   _mm512_fmadd_ps(_mm512_load_ps(am + 0),   vwt, _mm512_loadu_ps(dst + 0)));
                _mm512_storeu_ps(dst + 16,  _mm512_fmadd_ps(_mm512_load_ps(am + 16),  vwt, _mm512_loadu_ps(dst + 16)));
                _mm512_storeu_ps(dst + 32,  _mm512_fmadd_ps(_mm512_load_ps(am + 32),  vwt, _mm512_loadu_ps(dst + 32)));
                _mm512_storeu_ps(dst + 48,  _mm512_fmadd_ps(_mm512_load_ps(am + 48),  vwt, _mm512_loadu_ps(dst + 48)));
                _mm512_storeu_ps(dst + 64,  _mm512_fmadd_ps(_mm512_load_ps(am + 64),  vwt, _mm512_loadu_ps(dst + 64)));
                _mm512_storeu_ps(dst + 80,  _mm512_fmadd_ps(_mm512_load_ps(am + 80),  vwt, _mm512_loadu_ps(dst + 80)));
                _mm512_storeu_ps(dst + 96,  _mm512_fmadd_ps(_mm512_load_ps(am + 96),  vwt, _mm512_loadu_ps(dst + 96)));
                _mm512_storeu_ps(dst + 112, _mm512_fmadd_ps(_mm512_load_ps(am + 112), vwt, _mm512_loadu_ps(dst + 112)));
            }
        }
    }
}

void nc_f32_reduce_add_avx512_impl(float* dst, const float* base, size_t stride,
                                   int n_srcs, size_t n) noexcept {
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        __m512 a0 = _mm512_loadu_ps(dst + i + 0);
        __m512 a1 = _mm512_loadu_ps(dst + i + 16);
        __m512 a2 = _mm512_loadu_ps(dst + i + 32);
        __m512 a3 = _mm512_loadu_ps(dst + i + 48);
        for (int t = 0; t < n_srcs; ++t) {
            const float* s = base + static_cast<size_t>(t) * stride + i;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(s + 0));
            a1 = _mm512_add_ps(a1, _mm512_loadu_ps(s + 16));
            a2 = _mm512_add_ps(a2, _mm512_loadu_ps(s + 32));
            a3 = _mm512_add_ps(a3, _mm512_loadu_ps(s + 48));
        }
        _mm512_storeu_ps(dst + i + 0,  a0);
        _mm512_storeu_ps(dst + i + 16, a1);
        _mm512_storeu_ps(dst + i + 32, a2);
        _mm512_storeu_ps(dst + i + 48, a3);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 a0 = _mm512_loadu_ps(dst + i);
        for (int t = 0; t < n_srcs; ++t) {
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(base + static_cast<size_t>(t) * stride + i));
        }
        _mm512_storeu_ps(dst + i, a0);
    }
    for (; i < n; ++i) {
        float a = dst[i];
        for (int t = 0; t < n_srcs; ++t) a += base[static_cast<size_t>(t) * stride + i];
        dst[i] = a;
    }
}

#else

float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t*, const uint8_t*, const NcCpuActQ8_1*, int) noexcept { return 0.0f; }
void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1*, int, int, float*) noexcept {}
void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1* const*, int, int, int, float*) noexcept {}
int nc_mxfp4_expert_fused_chunk_cap() noexcept { return 64; }
size_t nc_mxfp4_expert_fused_scratch_bytes(int, int) noexcept { return 64u; }
void nc_mxfp4_expert_fused_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t,
                                            const NcCpuActQ8_1*, size_t, const int*, const float*, int, int, int, float, float*, void*, size_t) noexcept {}
size_t nc_mxfp4_expert_fused_colmajor_scratch_bytes(int, int) noexcept { return 64u; }
void nc_mxfp4_expert_fused_colmajor_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, const uint8_t*,
                                                const NcCpuActQ8_1*, size_t, const int*, const float*, int, int, int, float, float*, void*, size_t) noexcept {}
void nc_f32_reduce_add_avx512_impl(float* dst, const float* base, size_t stride, int n_srcs, size_t n) noexcept {
    for (int t = 0; t < n_srcs; ++t) {
        const float* s = base + static_cast<size_t>(t) * stride;
        for (size_t i = 0; i < n; ++i) dst[i] += s[i];
    }
}

#endif  // NC_BUILD_AVX512_VNNI_KERNELS

// Phase 13A: Exact ReLU^2 zero-skipping AVX-512 F32 column-major W2 decode kernels (128-row piece = 8 ZMMs).
void nc_mxfp4_w2_colmajor_1tok_avx512_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                           const float* inter, int I, float weight, float* dst128) noexcept {
    const int nb = I >> 5;
    const __m512i lut512 = mxfp4_signed_lut512();
    const __m512i mask0f512 = _mm512_set1_epi8(0x0F);
    const __m512 vzero = _mm512_setzero_ps();

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
    __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const float* xb = inter + (b << 5);
        const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(xb + 0),  vzero, _CMP_NEQ_OQ));
        const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(xb + 16), vzero, _CMP_NEQ_OQ));
        uint32_t mask = m0 | (m1 << 16);
        if (!mask) continue;

        const uint8_t* bp = w2_piece_packed + static_cast<size_t>(b) * 32u * 64u;
        const uint8_t* sb = w2_piece_scale  + static_cast<size_t>(b) * 128u;
        _mm_prefetch(reinterpret_cast<const char*>(sb), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(sb + 64), _MM_HINT_T0);
        {
            uint32_t pm = mask;
            while (pm) {
                const int k = nc_ctz32_avx512(pm);
                pm &= pm - 1u;
                _mm_prefetch(reinterpret_cast<const char*>(bp + static_cast<size_t>(k) * 64u), _MM_HINT_T0);
            }
        }

        __m512 blk0 = _mm512_setzero_ps(), blk1 = _mm512_setzero_ps();
        __m512 blk2 = _mm512_setzero_ps(), blk3 = _mm512_setzero_ps();
        __m512 blk4 = _mm512_setzero_ps(), blk5 = _mm512_setzero_ps();
        __m512 blk6 = _mm512_setzero_ps(), blk7 = _mm512_setzero_ps();

        while (mask) {
            const int k = nc_ctz32_avx512(mask);
            mask &= mask - 1u;
            const __m512 va = _mm512_set1_ps(xb[k]);
            const __m512i raw = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bp + static_cast<size_t>(k) * 64u));
            const __m512i ql  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(raw, mask0f512));
            const __m512i qh  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f512));
            blk0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(ql))),       va, blk0);
            blk1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 1))), va, blk1);
            blk2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 2))), va, blk2);
            blk3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 3))), va, blk3);
            blk4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qh))),       va, blk4);
            blk5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 1))), va, blk5);
            blk6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 2))), va, blk6);
            blk7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 3))), va, blk7);
        }

        acc0 = _mm512_fmadd_ps(blk0, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 0))),   acc0);
        acc1 = _mm512_fmadd_ps(blk1, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 16))),  acc1);
        acc2 = _mm512_fmadd_ps(blk2, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 32))),  acc2);
        acc3 = _mm512_fmadd_ps(blk3, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 48))),  acc3);
        acc4 = _mm512_fmadd_ps(blk4, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 64))),  acc4);
        acc5 = _mm512_fmadd_ps(blk5, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 80))),  acc5);
        acc6 = _mm512_fmadd_ps(blk6, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 96))),  acc6);
        acc7 = _mm512_fmadd_ps(blk7, decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 112))), acc7);
    }

    const __m512 vwt = _mm512_set1_ps(weight);
    _mm512_storeu_ps(dst128 + 0,   _mm512_fmadd_ps(acc0, vwt, _mm512_loadu_ps(dst128 + 0)));
    _mm512_storeu_ps(dst128 + 16,  _mm512_fmadd_ps(acc1, vwt, _mm512_loadu_ps(dst128 + 16)));
    _mm512_storeu_ps(dst128 + 32,  _mm512_fmadd_ps(acc2, vwt, _mm512_loadu_ps(dst128 + 32)));
    _mm512_storeu_ps(dst128 + 48,  _mm512_fmadd_ps(acc3, vwt, _mm512_loadu_ps(dst128 + 48)));
    _mm512_storeu_ps(dst128 + 64,  _mm512_fmadd_ps(acc4, vwt, _mm512_loadu_ps(dst128 + 64)));
    _mm512_storeu_ps(dst128 + 80,  _mm512_fmadd_ps(acc5, vwt, _mm512_loadu_ps(dst128 + 80)));
    _mm512_storeu_ps(dst128 + 96,  _mm512_fmadd_ps(acc6, vwt, _mm512_loadu_ps(dst128 + 96)));
    _mm512_storeu_ps(dst128 + 112, _mm512_fmadd_ps(acc7, vwt, _mm512_loadu_ps(dst128 + 112)));
}

void nc_mxfp4_w2_colmajor_multi_tok_avx512_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                                const float* const* inter_ptrs, const float* weights,
                                                const int* tok_ids, int cnt, int I, int H,
                                                int piece_row0, float* my_out) noexcept {
    if (cnt <= 0) return;
    if (cnt == 1) {
        nc_mxfp4_w2_colmajor_1tok_avx512_impl(
            w2_piece_packed, w2_piece_scale, inter_ptrs[0], I, weights[0],
            my_out + static_cast<size_t>(tok_ids[0]) * static_cast<size_t>(H) + piece_row0);
        return;
    }
    const int nb = I >> 5;
    const __m512i lut512 = mxfp4_signed_lut512();
    const __m512i mask0f512 = _mm512_set1_epi8(0x0F);
    const __m512 vzero = _mm512_setzero_ps();

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tc = (cnt - t0 < 8) ? (cnt - t0) : 8;
        if (tc == 1) {
            nc_mxfp4_w2_colmajor_1tok_avx512_impl(
                w2_piece_packed, w2_piece_scale, inter_ptrs[t0], I, weights[t0],
                my_out + static_cast<size_t>(tok_ids[t0]) * static_cast<size_t>(H) + piece_row0);
            continue;
        }
        alignas(64) float acc[8][128];
        std::memset(acc, 0, static_cast<size_t>(tc) * 128u * sizeof(float));

        for (int b = 0; b < nb; ++b) {
            uint32_t tmask[8];
            uint32_t any_mask = 0u;
            const int boff = b << 5;
            for (int m = 0; m < tc; ++m) {
                const float* xb = inter_ptrs[t0 + m] + boff;
                const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(xb + 0),  vzero, _CMP_NEQ_OQ));
                const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(xb + 16), vzero, _CMP_NEQ_OQ));
                tmask[m] = m0 | (m1 << 16);
                any_mask |= tmask[m];
            }
            if (!any_mask) continue;

            const uint8_t* bp = w2_piece_packed + static_cast<size_t>(b) * 32u * 64u;
            const uint8_t* sb = w2_piece_scale  + static_cast<size_t>(b) * 128u;
            {
                uint32_t pm = any_mask;
                while (pm) {
                    const int k = nc_ctz32_avx512(pm);
                    pm &= pm - 1u;
                    _mm_prefetch(reinterpret_cast<const char*>(bp + static_cast<size_t>(k) * 64u), _MM_HINT_T0);
                }
            }
            const __m512 sc0 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 0)));
            const __m512 sc1 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 16)));
            const __m512 sc2 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 32)));
            const __m512 sc3 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 48)));
            const __m512 sc4 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 64)));
            const __m512 sc5 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 80)));
            const __m512 sc6 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 96)));
            const __m512 sc7 = decode_16_e8m0_half_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb + 112)));

            while (any_mask) {
                const int k = nc_ctz32_avx512(any_mask);
                any_mask &= any_mask - 1u;
                const __m512i raw = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bp + static_cast<size_t>(k) * 64u));
                const __m512i ql  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(raw, mask0f512));
                const __m512i qh  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f512));
                const __m512 sw0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(ql))),       sc0);
                const __m512 sw1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 1))), sc1);
                const __m512 sw2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 2))), sc2);
                const __m512 sw3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ql, 3))), sc3);
                const __m512 sw4 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qh))),       sc4);
                const __m512 sw5 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 1))), sc5);
                const __m512 sw6 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 2))), sc6);
                const __m512 sw7 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qh, 3))), sc7);
                const uint32_t kbit = 1u << k;
                const int col = boff + k;
                for (int m = 0; m < tc; ++m) {
                    if ((tmask[m] & kbit) == 0u) continue;
                    const __m512 va = _mm512_set1_ps(inter_ptrs[t0 + m][col]);
                    float* am = acc[m];
                    _mm512_store_ps(am + 0,   _mm512_fmadd_ps(sw0, va, _mm512_load_ps(am + 0)));
                    _mm512_store_ps(am + 16,  _mm512_fmadd_ps(sw1, va, _mm512_load_ps(am + 16)));
                    _mm512_store_ps(am + 32,  _mm512_fmadd_ps(sw2, va, _mm512_load_ps(am + 32)));
                    _mm512_store_ps(am + 48,  _mm512_fmadd_ps(sw3, va, _mm512_load_ps(am + 48)));
                    _mm512_store_ps(am + 64,  _mm512_fmadd_ps(sw4, va, _mm512_load_ps(am + 64)));
                    _mm512_store_ps(am + 80,  _mm512_fmadd_ps(sw5, va, _mm512_load_ps(am + 80)));
                    _mm512_store_ps(am + 96,  _mm512_fmadd_ps(sw6, va, _mm512_load_ps(am + 96)));
                    _mm512_store_ps(am + 112, _mm512_fmadd_ps(sw7, va, _mm512_load_ps(am + 112)));
                }
            }
        }

        for (int m = 0; m < tc; ++m) {
            const __m512 vwt = _mm512_set1_ps(weights[t0 + m]);
            const float* am = acc[m];
            float* dst = my_out + static_cast<size_t>(tok_ids[t0 + m]) * static_cast<size_t>(H) + piece_row0;
            _mm512_storeu_ps(dst + 0,   _mm512_fmadd_ps(_mm512_load_ps(am + 0),   vwt, _mm512_loadu_ps(dst + 0)));
            _mm512_storeu_ps(dst + 16,  _mm512_fmadd_ps(_mm512_load_ps(am + 16),  vwt, _mm512_loadu_ps(dst + 16)));
            _mm512_storeu_ps(dst + 32,  _mm512_fmadd_ps(_mm512_load_ps(am + 32),  vwt, _mm512_loadu_ps(dst + 32)));
            _mm512_storeu_ps(dst + 48,  _mm512_fmadd_ps(_mm512_load_ps(am + 48),  vwt, _mm512_loadu_ps(dst + 48)));
            _mm512_storeu_ps(dst + 64,  _mm512_fmadd_ps(_mm512_load_ps(am + 64),  vwt, _mm512_loadu_ps(dst + 64)));
            _mm512_storeu_ps(dst + 80,  _mm512_fmadd_ps(_mm512_load_ps(am + 80),  vwt, _mm512_loadu_ps(dst + 80)));
            _mm512_storeu_ps(dst + 96,  _mm512_fmadd_ps(_mm512_load_ps(am + 96),  vwt, _mm512_loadu_ps(dst + 96)));
            _mm512_storeu_ps(dst + 112, _mm512_fmadd_ps(_mm512_load_ps(am + 112), vwt, _mm512_loadu_ps(dst + 112)));
        }
    }
}

void nc_f32_add_ptrs_avx512_impl(float* dst, const float* const* srcs,
                                 int n_srcs, size_t n) noexcept {
    if (n_srcs <= 0) return;
    size_t i = 0;
    for (; i + 63u < n; i += 64u) {
        __m512 a0 = _mm512_loadu_ps(dst + i + 0);
        __m512 a1 = _mm512_loadu_ps(dst + i + 16);
        __m512 a2 = _mm512_loadu_ps(dst + i + 32);
        __m512 a3 = _mm512_loadu_ps(dst + i + 48);
        for (int t = 0; t < n_srcs; ++t) {
            const float* s = srcs[t] + i;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(s + 0));
            a1 = _mm512_add_ps(a1, _mm512_loadu_ps(s + 16));
            a2 = _mm512_add_ps(a2, _mm512_loadu_ps(s + 32));
            a3 = _mm512_add_ps(a3, _mm512_loadu_ps(s + 48));
        }
        _mm512_storeu_ps(dst + i + 0,  a0);
        _mm512_storeu_ps(dst + i + 16, a1);
        _mm512_storeu_ps(dst + i + 32, a2);
        _mm512_storeu_ps(dst + i + 48, a3);
    }
    for (; i + 15u < n; i += 16u) {
        __m512 a0 = _mm512_loadu_ps(dst + i);
        for (int t = 0; t < n_srcs; ++t) {
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(srcs[t] + i));
        }
        _mm512_storeu_ps(dst + i, a0);
    }
    for (; i < n; ++i) {
        float a = dst[i];
        for (int t = 0; t < n_srcs; ++t) a += srcs[t][i];
        dst[i] = a;
    }
}

#else

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t*, const uint8_t*, const float*, int) noexcept { return 0.0f; }
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const float*, int, float[4]) noexcept {}
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t*, const uint8_t*, const float* const*, int, int, float*) noexcept {}
void nc_quant_f32_to_q8_1_avx512_impl(const float*, NcCpuActQ8_1*, int) noexcept {}
float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t*, const uint8_t*, const NcCpuActQ8_1*, int) noexcept { return 0.0f; }
void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1*, int, int, float*) noexcept {}
void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const NcCpuActQ8_1* const*, int, int, int, float*) noexcept {}
int nc_mxfp4_expert_fused_chunk_cap() noexcept { return 64; }
size_t nc_mxfp4_expert_fused_scratch_bytes(int, int) noexcept { return 64u; }
void nc_mxfp4_expert_fused_avx512_vnni_impl(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t,
                                            const NcCpuActQ8_1*, size_t, const int*, const float*, int, int, int, float, float*, void*, size_t) noexcept {}
void nc_mxfp4_w2_colmajor_1tok_avx512_impl(const uint8_t*, const uint8_t*, const float*, int, float, float*) noexcept {}
void nc_mxfp4_w2_colmajor_multi_tok_avx512_impl(const uint8_t*, const uint8_t*, const float* const*, const float*, const int*, int, int, int, int, float*) noexcept {}
size_t nc_mxfp4_expert_fused_colmajor_scratch_bytes(int, int) noexcept { return 64u; }
void nc_mxfp4_expert_fused_colmajor_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, const uint8_t*,
                                                const NcCpuActQ8_1*, size_t, const int*, const float*, int, int, int, float, float*, void*, size_t) noexcept {}
void nc_f32_reduce_add_avx512_impl(float* dst, const float* base, size_t stride, int n_srcs, size_t n) noexcept {
    for (int t = 0; t < n_srcs; ++t) {
        const float* s = base + static_cast<size_t>(t) * stride;
        for (size_t i = 0; i < n; ++i) dst[i] += s[i];
    }
}
void nc_f32_add_ptrs_avx512_impl(float* dst, const float* const* srcs, int n_srcs, size_t n) noexcept {
    for (int t = 0; t < n_srcs; ++t) {
        const float* s = srcs[t];
        for (size_t i = 0; i < n; ++i) dst[i] += s[i];
    }
}

#endif  // NC_BUILD_AVX512_KERNELS

}  // namespace strata::nemochonk
