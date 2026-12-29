#pragma once
// engine/src/glimmer/hip/glimmer_hip_quant.cuh
// Cleanroom AMD HIP declarations for quantized GEMV, fused FFN SwiGLU, QKVg, and tiled dequant (all 25 types).

#define STRATA_GLIMMER_HIP_NEED_BLAS 1
#include "glimmer_hip_compat.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::glimmer {

// Direct Q8_1 (36 B/32-elem: half2(d, sum) + int8[32]) activation quantizer for arbitrary T.
void glimmer_quantize_q8_1(const float* x_f32, void* x_q8_1, int K, int T, cudaStream_t stream);

// Direct Q8_1 Wave32 DP4A GEMV for T=1..8 (and arbitrary T via tiling), supporting all 22 quantized GGUF types.
bool glimmer_gemv_q8_1(int qtype, const void* W, const void* X_q8_1, float* Y_f32,
                       int K, int N, int T, cudaStream_t stream);

// Fused heterogeneous FFN SwiGLU GEMV: Y_act = SiLU(X * W_gate^T) * (X * W_up^T).
bool glimmer_gemv_ffn_swiglu_q8_1(int qtype_gate, const void* W_gate,
                                  int qtype_up, const void* W_up,
                                  const void* X_q8_1, float* Y_act,
                                  int K, int N, int T, cudaStream_t stream);

// Fused FFN SwiGLU GEMV + direct Q8_1 quantization into Y_q8_1_out.
bool glimmer_gemv_ffn_swiglu_to_q8_1(int qtype_gate, const void* W_gate,
                                     int qtype_up, const void* W_up,
                                     const void* X_q8_1, float* Y_f32_tmp,
                                     void* Y_q8_1_out,
                                     int K, int N, int T, cudaStream_t stream);

// Fused dual-output Q8_1 GEMV for same-qtype projection pairs.
bool glimmer_gemv_pair_q8_1(int qtype, const void* W0, const void* W1,
                            const void* X_q8_1, float* Y0_f32, float* Y1_f32,
                            int K, int N0, int N1, int T, cudaStream_t stream);

// Fused triple-output Q+KV+Gate Q8_1 GEMV.
bool glimmer_gemv_qkvg_q8_1(int qtype_q, const void* W_q, int N_q, float* Y_q,
                            int qtype_kv, const void* W_kv, int N_kv, float* Y_kv,
                            int qtype_g, const void* W_g, int N_g, float* Y_g,
                            const void* X_q8_1, int K, int T, cudaStream_t stream);

// Row-range tiled prefill unpackers (all 25 float & quantized types including Q2_0(42) and NVFP4(40)).
bool glimmer_dequant_tile_bf16(int qtype, const void* W, __nv_bfloat16* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp16(int qtype, const void* W, __half* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_f32(int qtype, const void* W, float* dst,
                              int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp8_e4m3(int qtype, const void* W, uint8_t* dst_fp8,
                                   float* dst_scale_or_null, int row0, int n_rows,
                                   int K, float fixed_scale, cudaStream_t stream);

// BF16 widening helpers (bit-shift FP32 conversions).
void glimmer_widen_bf16_tile_f16(const uint16_t* src_bf16, __half* dst_f16,
                                 int64_t n, cudaStream_t stream);

void glimmer_widen_bf16_tile_f32(const uint16_t* src_bf16, float* dst_f32,
                                 int64_t n, cudaStream_t stream);

// Internal 100% mathematically lossless zero-LUT repacked weight qtypes (256-elem superblocks):
//   50 = RP_Q2       (80 B/256): exact lossless unpack of IQ1_S (19) and IQ1_M (29)
//   51 = RP_Q3      (108 B/256): exact lossless unpack of IQ2_XXS (16), IQ2_XS (17), IQ2_S (22)
//   52 = RP_Q4_IQ3S (136 B/256): exact lossless unpack of IQ3_S (21)
//   53 = RP_Q4_IQ3X (136 B/256): exact lossless unpack of IQ3_XXS (18)
// Phase 2 lossless 16-row separated-header tile formats (all < 64, 16B-aligned buffer_load_b128, 0/negative bloat):
//   54 = RP_T16_Q2       (78 B/row,  1248 B/tile): -2 B/sb vs RP_Q2
//   55 = RP_T16_Q3      (106 B/row,  1696 B/tile): -2 B/sb vs RP_Q3
//   56 = RP_T16_IQ3S    (134 B/row,  2144 B/tile): -2 B/sb vs RP_Q4_IQ3S
//   57 = RP_T16_IQ3XXS  (134 B/row,  2144 B/tile): -2 B/sb vs RP_Q4_IQ3XXS
//   58 = RP_T16_Q3K     (110 B/row,  1760 B/tile):  0 B delta vs Q3_K
//   59 = RP_T16_Q2K      (84 B/row,  1344 B/tile):  0 B delta vs Q2_K
//   60 = RP_T16_Q4K     (144 B/row,  2304 B/tile):  0 B delta vs Q4_K
//   61 = RP_T16_IQ4XS   (136 B/row,  2176 B/tile):  0 B delta vs IQ4_XS
//   62 = RP_Q8_T16       (34 B/32w,   544 B/tile):  0 B delta vs Q8_0 (Phase 1)
inline constexpr int kQtRpQ2         = 50;
inline constexpr int kQtRpQ3         = 51;
inline constexpr int kQtRpQ4Iq3s     = 52;
inline constexpr int kQtRpQ4Iq3xxs   = 53;
inline constexpr int kQtRpT16Q2      = 54;
inline constexpr int kQtRpT16Q3      = 55;
inline constexpr int kQtRpT16Iq3s    = 56;
inline constexpr int kQtRpT16Iq3xxs  = 57;
inline constexpr int kQtRpT16Q3K     = 58;
inline constexpr int kQtRpT16Q2K     = 59;
inline constexpr int kQtRpT16Q4K     = 60;
inline constexpr int kQtRpT16Iq4xs   = 61;
inline constexpr int kQtRpQ8T16      = 62;

inline constexpr bool glimmer_is_tile_repack_qtype(int qt) noexcept {
    return qt >= kQtRpT16Q2 && qt <= kQtRpT16Iq4xs;
}

inline constexpr int glimmer_canonical_logical_qtype(int qtype) noexcept {
    switch (qtype) {
        case 19: case 29: case kQtRpQ2:         case kQtRpT16Q2:     return kQtRpQ2;
        case 16: case 17: case 22: case kQtRpQ3: case kQtRpT16Q3:    return kQtRpQ3;
        case 21: case kQtRpQ4Iq3s:              case kQtRpT16Iq3s:   return kQtRpQ4Iq3s;
        case 18: case kQtRpQ4Iq3xxs:            case kQtRpT16Iq3xxs: return kQtRpQ4Iq3xxs;
        case 11:                                case kQtRpT16Q3K:    return 11;
        case 10:                                case kQtRpT16Q2K:    return 10;
        case 12:                                case kQtRpT16Q4K:    return 12;
        case 23:                                case kQtRpT16Iq4xs:  return 23;
        case 8:                                 case kQtRpQ8T16:     return 8;
        default:                                return qtype;
    }
}

inline int glimmer_repack_target_qtype(int src_qtype) noexcept {
    switch (src_qtype) {
        case 19: case 29: return kQtRpQ2;
        case 16: case 17: case 22: return kQtRpQ3;
        case 21: return kQtRpQ4Iq3s;
        case 18: return kQtRpQ4Iq3xxs;
        default: return 0;
    }
}

inline int glimmer_tile_repack_target_qtype(int src_qtype) noexcept {
    switch (src_qtype) {
        case 19: case 29: case kQtRpQ2:         return kQtRpT16Q2;
        case 16: case 17: case 22: case kQtRpQ3: return kQtRpT16Q3;
        case 21: case kQtRpQ4Iq3s:              return kQtRpT16Iq3s;
        case 18: case kQtRpQ4Iq3xxs:            return kQtRpT16Iq3xxs;
        case 11:                                return kQtRpT16Q3K;
        case 10:                                return kQtRpT16Q2K;
        case 12:                                return kQtRpT16Q4K;
        case 23:                                return kQtRpT16Iq4xs;
        default:                                return 0;
    }
}

inline constexpr int glimmer_t16_tile_bytes(int qtype) noexcept {
    switch (qtype) {
        case kQtRpT16Q2:     return 1248;
        case kQtRpT16Q3:     return 1696;
        case kQtRpT16Iq3s:   return 2144;
        case kQtRpT16Iq3xxs: return 2144;
        case kQtRpT16Q3K:    return 1760;
        case kQtRpT16Q2K:    return 1344;
        case kQtRpT16Q4K:    return 2304;
        case kQtRpT16Iq4xs:  return 2176;
        default:             return 0;
    }
}

inline size_t glimmer_repack_row_bytes(int qtype, int K) noexcept {
    if (K <= 0) return 0u;
    if (qtype == kQtRpQ8T16) {
        return ((K & 31) != 0) ? 0u : static_cast<size_t>(K >> 5) * 34u;
    }
    if ((K & 255) != 0) return 0u;
    const size_t nsb = static_cast<size_t>(K >> 8);
    switch (qtype) {
        case kQtRpQ2:         return nsb * 80u;
        case kQtRpQ3:         return nsb * 108u;
        case kQtRpQ4Iq3s:     return nsb * 136u;
        case kQtRpQ4Iq3xxs:   return nsb * 136u;
        case kQtRpT16Q2:      return nsb * 78u;
        case kQtRpT16Q3:      return nsb * 106u;
        case kQtRpT16Iq3s:    return nsb * 134u;
        case kQtRpT16Iq3xxs:  return nsb * 134u;
        case kQtRpT16Q3K:     return nsb * 110u;
        case kQtRpT16Q2K:     return nsb * 84u;
        case kQtRpT16Q4K:     return nsb * 144u;
        case kQtRpT16Iq4xs:   return nsb * 136u;
        default:              return 0u;
    }
}

inline size_t glimmer_q8_t16_bytes(int K, int N) noexcept {
    if (K <= 0 || N <= 0 || (K & 31) != 0 || (N & 15) != 0) return 0u;
    return static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 5) * 544u;
}

inline size_t glimmer_t16_bytes(int dst_qtype, int K, int N) noexcept {
    if (K <= 0 || N <= 0 || (K & 255) != 0 || (N & 15) != 0) return 0u;
    const int tb = glimmer_t16_tile_bytes(dst_qtype);
    if (tb <= 0) return 0u;
    return static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * static_cast<size_t>(tb);
}

// GPU load-time lossless IQ* -> zero-LUT block repacker (100% bit-exact, < 0.1s for full 30B model).
bool glimmer_repack_iq_gpu(int src_qtype, const void* src_W, int dst_qtype, void* dst_W,
                           int K, int N, cudaStream_t stream);

// GPU lossless 0-byte-delta Q8_0 (8) -> RP_Q8_T16 (62) 16-row tile repacker (requires K%32==0, N%16==0, 16B aligned dst).
bool glimmer_repack_q8_t16_gpu(const void* src_W, void* dst_W, int K, int N, cudaStream_t stream);

// GPU lossless Phase 2 16-row tile repacker for all 8 RP_T16_* formats (54..61) from raw GGUF or RP_Q* sources.
// Requires K%256==0, N%16==0, 16B-aligned dst_W.
bool glimmer_repack_t16_gpu(int src_qtype, const void* src_W, int dst_qtype, void* dst_W,
                            int K, int N, cudaStream_t stream);

}  // namespace strata::glimmer
