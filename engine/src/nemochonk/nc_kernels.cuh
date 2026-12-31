// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Checked cuBLAS/hipBLAS helpers: catch pre-existing sticky errors, fail fast on BLAS errors,
// and on Windows HIP absorb only a stale hipErrorInvalidValue left behind by a successful GEMM
// (matching engine/src/prefill/gemm.cu:169-184).
inline void nc_cublas_check_before(const char* what, int M, int N, int K) {
    cudaError_t pre = cudaGetLastError();
    if (pre != cudaSuccess) {
        std::fprintf(stderr, "[nc] ERROR: pre-GEMM sticky CUDA/HIP error before %s (M=%d N=%d K=%d): %s\n",
                     what, M, N, K, cudaGetErrorString(pre));
        std::exit(1);
    }
}

inline void nc_cublas_check_after(cublasStatus_t st, const char* what, int M, int N, int K) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] ERROR: %s failed (M=%d N=%d K=%d): cublasStatus=%d\n",
                     what, M, N, K, static_cast<int>(st));
        std::exit(1);
    }
#if defined(__HIPCC__) && defined(_WIN32)
    hipError_t sticky = hipGetLastError();
    if (sticky != hipSuccess && sticky != hipErrorInvalidValue) {
        std::fprintf(stderr, "[nc] ERROR: %s left HIP error (M=%d N=%d K=%d): %s\n",
                     what, M, N, K, hipGetErrorString(sticky));
        std::exit(1);
    }
#endif
}

// Runtime SM capability query (cached per device): true on sm_80+ (Ampere/Ada/Hopper/Blackwell), false on sm_75 (Turing)
bool nc_device_has_bf16_tc(int dev_id);
bool nc_hip_has_gfx11_wmma(int dev_id);
int  nc_device_sm_version(int dev_id);

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr,
                          int8_t* out_xq = nullptr, float* out_xsc = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// Fused WideResidual write + next read + RMSNorm (+ optional T<=6 Q8_1 epilogue), bit-exact with unfused pair
void nc_wide_write_read_rmsnorm(float* streams, const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param, const float* d_ret_param,
                                float max_forget,
                                const float* d_read_param, const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int H, int R, float eps, cudaStream_t stream,
                                bool prebaked = false, uint8_t* out_act_q8 = nullptr);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                     uint8_t* out_act_q8 = nullptr);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

// Fused (a + b) -> RMSNorm -> BF16 (+ optional T<=6 Q8_1 epilogue); single read of mapped host `b` when H<=1024
void nc_add_rmsnorm_f32_to_bf16(const float* a, const float* b, const __nv_bfloat16* w,
                                __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                                uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr, float* zero_buf = nullptr);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_3_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_dual_f32_bf16(const __nv_bfloat16* A,
                                  const __nv_bfloat16* W0, float* C0, int N0,
                                  const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                                  int M, int K, cudaStream_t stream);

void nc_bf16_linear_tri_bf16(const __nv_bfloat16* A,
                             const __nv_bfloat16* W0, __nv_bfloat16* C0, int N0,
                             const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                             const __nv_bfloat16* W2, __nv_bfloat16* C2, int N2,
                             int M, int K, cudaStream_t stream);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N         = 0;
    int            K         = 0;
    bool           is_fp8    = false;     // kept in sync with qtype == FP8_B32 for unit tests
    bool           planar_q8 = false;     // Q8_0 repacked to 16B-aligned planar layout: int8 qs[N*K] + fp16 d[N*(K/32)]
};

// Repack standard Q8_0 [N, K/32 * 34B] -> row-local planar Q8_0 (0 extra bytes, requires K % 256 == 0):
// Each row is [int8 qs[K], fp16 d[K/32]] = (K/32)*34B (16B-aligned AND odd-17 stride -> zero 4KB DRAM bank camping!)
inline void nc_repack_q8_0_to_planar_host(const uint8_t* src, uint8_t* dst, int N, int K) noexcept {
    const size_t nb = (size_t)(K >> 5);
    const size_t row_b = nb * 34u;
    for (int r = 0; r < N; ++r) {
        const uint8_t* srow = src + (size_t)r * row_b;
        uint8_t* d_qs = dst + (size_t)r * row_b;
        uint8_t* d_d  = d_qs + (size_t)K;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* sb = srow + b * 34u;
            std::memcpy(d_d + b * 2u, sb, 2u);
            std::memcpy(d_qs + b * 32u, sb + 2u, 32u);
        }
    }
}

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_q8_0_planar_to_bf16(const uint8_t* src, __nv_bfloat16* dst,
                                    int N, int K, cudaStream_t stream);

void nc_dequant_q8_0_planar_to_f16(const uint8_t* src, __half* dst,
                                   int N, int K, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// Fused planar Q8_0 decode GEMV + ClampedReLU^2 + Q8_1 epilogue (M <= 8, returns true if handled)
bool nc_kquant_linear_relu2_q8(const uint8_t* A_act_img, const NcLinearWeight& W,
                               uint8_t* out_act_q8, int M, float clamp_scale,
                               cudaStream_t stream, __nv_bfloat16* opt_out_bf16 = nullptr);

// Sticky per-thread error reporting for nc_kquant_linear / nc_kquant_linear_f32 (e.g. undersized scratch).
void nc_kquant_clear_error() noexcept;
bool nc_kquant_take_last_error(char* buf, size_t buf_sz) noexcept;

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false);

struct NcGdpBatchPtrs {
    __nv_bfloat16* q_st[6] = {};
    __nv_bfloat16* k_st[6] = {};
    __nv_bfloat16* v_st[6] = {};
    float*         ssm[6]  = {};
    __nv_bfloat16* q_hist[6] = {};
    __nv_bfloat16* k_hist[6] = {};
    __nv_bfloat16* v_hist[6] = {};
    float*         ssm_hist[6] = {};
};

void nc_gdp_conv1d_silu_qkv_batch(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, const __nv_bfloat16* q_w, int dq,
                                  const __nv_bfloat16* k_in, __nv_bfloat16* k_out, const __nv_bfloat16* k_w, int dk,
                                  const __nv_bfloat16* v_in, __nv_bfloat16* v_out, const __nv_bfloat16* v_w, int dv,
                                  const NcGdpBatchPtrs& ptrs, int B, cudaStream_t stream,
                                  int V = 1, bool record_hist = false);

void nc_gdp_recurrence_batch(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                             const float* A_log, const float* dt_bias,
                             const NcGdpBatchPtrs& ptrs, __nv_bfloat16* out,
                             int B, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound,
                             cudaStream_t stream, bool neg_exp_a_prebaked = false, bool hh_outer = false,
                             int V = 1, bool record_hist = false);

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false);

size_t nc_gdp_prenorm_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_recurrence_prenorm(void* workspace, size_t workspace_bytes,
                               const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                               const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                               const float* A_log, const float* dt_bias,
                               float* ssm_state, __nv_bfloat16* out,
                               int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                               bool neg_exp_a_prebaked = false, bool hh_outer = false);

size_t nc_gdp_wmma_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wmma_wy_prefill(void* workspace, size_t workspace_bytes,
                            const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                            const float* A_log, const float* dt_bias,
                            float* ssm_state, __nv_bfloat16* out,
                            int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                            bool neg_exp_a_prebaked = false, bool hh_outer = false);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// Single-launch fused decode GDP (conv1d+SiLU + 3xHH Wave32 recurrence + gated RMSNorm + Q8_1 epilogue)
// Requires dk==128, dv==64, n_hh==3, T<=8 (bit-exact with unfused 3-kernel path).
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
                         __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr,
                         __nv_bfloat16* v_hist = nullptr, float* ssm_hist = nullptr,
                         bool neg_exp_a_prebaked = false, bool hh_outer = false,
                         uint8_t* out_act_q8 = nullptr);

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
                               bool neg_exp_a_prebaked = false, bool hh_outer = false,
                               uint8_t* out_act_q8 = nullptr);

struct GdpRollbackEntry {
    __nv_bfloat16* q_dst;
    const __nv_bfloat16* q_hist;
    __nv_bfloat16* k_dst;
    const __nv_bfloat16* k_hist;
    __nv_bfloat16* v_dst;
    const __nv_bfloat16* v_hist;
    float* ssm_dst;
    const float* ssm_hist;
};

void nc_gdp_rollback_batched(const GdpRollbackEntry* d_entries, int n_layers, int accepted,
                             size_t q_elems, size_t k_elems, size_t v_elems, size_t ssm_elems,
                             cudaStream_t stream);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    FP8  = 3,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::FP8:  return (size_t)head_dim;  // E4M3 codes (plus separate 4 B/row scale plane)
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::FP8:  return "fp8";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

enum class NcIdxKvType : uint8_t {
    BF16 = 0, // [max_ctx, idx_dim] BF16 (256 B/tok at idx_dim=128)
    Q8_0 = 1, // Planar per-32-block symmetric Int8: int8 [max_ctx, idx_dim] + __half [max_ctx, idx_dim/32] (136 B/tok at idx_dim=128)
};

inline size_t nc_idx_kv_row_bytes(int idx_dim, NcIdxKvType t) {
    return (t == NcIdxKvType::Q8_0)
        ? ((size_t)idx_dim + (size_t)(idx_dim / 32) * sizeof(uint16_t))
        : ((size_t)idx_dim * sizeof(uint16_t));
}

inline const char* nc_idx_kv_type_name(NcIdxKvType t) {
    return (t == NcIdxKvType::Q8_0) ? "q8_0" : "bf16";
}

inline size_t nc_dsa_topk_scratch_row_u32(int max_kv) noexcept {
    // Round up to a multiple of 4 uint32s (16 bytes) so every row is uint4-aligned for CUDA & HIP.
    const size_t raw = (size_t)4100u + (size_t)(max_kv > 0 ? max_kv : 0);
    return (raw + 3u) & ~size_t(3u);
}

// 4K-token 1-pointer paged DSA KV layout (for unified Logical VRAM Arena):
// Each page stores [K | V | idx_k | idx_k_scale] for 4096 tokens at fixed 256B-aligned offsets.
// When page_ptrs == nullptr, every DSA kernel executes the exact contiguous legacy path (0 overhead).
struct NcDsaPageLayout {
    static constexpr int PAGE_SHIFT = 12;
    static constexpr int PAGE_TOKS  = 1 << PAGE_SHIFT; // 4096
    static constexpr int PAGE_MASK  = PAGE_TOKS - 1;
    uint8_t* const* page_ptrs = nullptr;
    size_t          off_v     = 0;
    size_t          off_ik    = 0;
    size_t          off_isc   = 0;
};

inline void nc_dsa_compute_page_layout(int head_dim, int idx_dim, NcKvType kv_type, NcIdxKvType idx_kv_type,
                                       size_t& off_v, size_t& off_ik, size_t& off_isc, size_t& page_bytes) noexcept {
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t k_b   = align256((size_t)NcDsaPageLayout::PAGE_TOKS * nc_kv_row_bytes(head_dim, kv_type));
    const size_t v_b   = k_b;
    const size_t ik_b  = align256((size_t)NcDsaPageLayout::PAGE_TOKS *
                                  ((idx_kv_type == NcIdxKvType::Q8_0)
                                       ? (size_t)idx_dim
                                       : ((size_t)idx_dim * sizeof(uint16_t))));
    const size_t isc_b = (idx_kv_type == NcIdxKvType::Q8_0)
        ? align256((size_t)NcDsaPageLayout::PAGE_TOKS * (size_t)(idx_dim >> 5) * sizeof(uint16_t))
        : 0u;
    off_v      = k_b;
    off_ik     = off_v + v_b;
    off_isc    = off_ik + ik_b;
    page_bytes = off_isc + isc_b;
}

struct NcDsaBatchArgs {
    void*           k_cache[8]     = {};
    void*           v_cache[8]     = {};
    void*           idx_k_cache[8] = {};
    __half*         idx_k_scale[8] = {};
    uint8_t* const* page_ptrs[8]   = {};
    size_t          off_v          = 0;
    size_t          off_ik         = 0;
    size_t          off_isc        = 0;
    int32_t         pos[8]         = {};
};

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16,
                        NcDsaPageLayout page_layout = {});

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, void* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           __half* idx_k_scale = nullptr,
                           NcIdxKvType idx_kv_type = NcIdxKvType::BF16,
                           NcDsaPageLayout page_layout = {});

void nc_dsa_kv_idx_append_batch(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                const __nv_bfloat16* k_idx,
                                const NcDsaBatchArgs& args, int B,
                                int head_dim, int idx_dim, cudaStream_t stream,
                                NcKvType kv_type = NcKvType::BF16,
                                NcIdxKvType idx_kv_type = NcIdxKvType::BF16);

// Copy 1 DSA KV + indexer-K row on-device in 1 launch (used for bounded MTP ring commit of accepted drafts)
void nc_dsa_kv_copy_row(void* k_cache, void* v_cache, void* idx_k_cache, __half* idx_k_scale,
                        int dst_row, int src_row, int head_dim, int idx_dim,
                        cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16,
                        NcIdxKvType idx_kv_type = NcIdxKvType::BF16);

// force_mode: 0 = auto, 1 = force 1-block/row k_dsa_radix_topk, 2 = force 96-CU 12-bit mini-batch (bench/test)
void nc_dsa_topk_from_scores(const float* scores, int score_stride,
                             int32_t* topk_out, int pos_start, int T, int topk,
                             cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                             size_t topk_scratch_stride = 0, int topk_scratch_slots = 0,
                             int force_mode = 0);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const void* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false, size_t topk_scratch_stride = 0,
                         const __half* idx_k_scale = nullptr,
                         NcIdxKvType idx_kv_type = NcIdxKvType::BF16,
                         int topk_scratch_slots = 0,
                         NcDsaPageLayout page_layout = {});

void nc_dsa_indexer_topk_batch(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                               const NcDsaBatchArgs& args, int B,
                               float* score_scratch, int32_t* topk_out,
                               int idx_heads, int idx_dim, int topk,
                               cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                               size_t topk_scratch_stride = 0,
                               NcIdxKvType idx_kv_type = NcIdxKvType::BF16);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      NcDsaPageLayout page_layout = {});

inline void nc_mqa_attention(const __nv_bfloat16* q,
                             const void* k_cache, const void* v_cache,
                             const int32_t* sparse_idx, int topk,
                             __nv_bfloat16* out,
                             float* split_out_scratch, float* split_ml_scratch,
                             int pos_start, int T, int n_heads, int head_dim,
                             cudaStream_t stream,
                             uint8_t* out_act_q8,
                             NcKvType kv_type,
                             bool /*use_tc_prefill*/) {
    nc_mqa_attention(q, k_cache, v_cache, sparse_idx, topk, out,
                     split_out_scratch, split_ml_scratch, pos_start, T,
                     n_heads, head_dim, stream, out_act_q8, kv_type, NcDsaPageLayout{});
}

void nc_mqa_attention_batch(const __nv_bfloat16* q,
                            const NcDsaBatchArgs& args, int B,
                            const int32_t* sparse_idx, int topk,
                            __nv_bfloat16* out,
                            float* split_out_scratch, float* split_ml_scratch,
                            int n_heads, int head_dim,
                            cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr,
                            NcKvType kv_type = NcKvType::BF16);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream,
                        const int32_t* allowed_slots = nullptr);

void nc_mxfp4_w2_colmajor_to_rowmajor(
    const uint8_t* src_w2_cm, const uint8_t* src_s2_cm,
    uint8_t* dst_w2_rm, uint8_t* dst_s2_rm,
    int latent_dim, int inter_dim, cudaStream_t stream);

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
    cudaStream_t stream, int T = 1, bool w2_colmajor = false);

struct NcMxfp4BatchedArgs {
    static constexpr int MAX_TASKS = 16;
    const uint8_t* w1_ptrs[MAX_TASKS];
    const uint8_t* s1_ptrs[MAX_TASKS];
    const uint8_t* w2_ptrs[MAX_TASKS];
    const uint8_t* s2_ptrs[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

void nc_copy_u4(void* dst, const void* src, int n_u4, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool w2_colmajor = false);

void nc_mxfp4_experts_gpu_batched_val(
    const __nv_bfloat16* latent_in,
    const NcMxfp4BatchedArgs& args,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool w2_colmajor = false);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false,
    int inter_tok_base = 0,
    const int32_t* d_n_groups = nullptr,
    float* w2_part_out = nullptr,
    bool w2_colmajor = false);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
// Provably open-interval (0, 1) float32 uniform from 23 random bits:
// maps [0, 2^23 - 1] -> odd integers [1, 2^24 - 1] * 2^-24, exact in binary32 (never 0.0f or 1.0f).
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline float nc_u23_to_open_u01(uint32_t bits23) noexcept {
    return static_cast<float>(((bits23 & 0x7FFFFFu) << 1) | 1u) * (1.0f / 16777216.0f);
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_argmax_f32_batched(const float* logits, int V, int B, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
// Phase 13D: single-pass online softmax argmax + top-1 probability p_max (d_out_id[0]=id, d_out_val[0]=p_max).
// Uses d_out_id[1..32] and d_out_val[1..64] as scratch (requires >=33 ints in d_out_id and >=65 floats in d_out_val).
void nc_argmax_conf_f32(const float* logits, int V, float inv_temp,
                        int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

// ---- Single-Submission Queue-Ahead GPU<->CPU Decode Mailbox (zero per-layer host syncs) ----
struct alignas(64) NcMailLayerReq {
    static constexpr int MAX_T     = 8;
    static constexpr int MAX_K     = 16;
    static constexpr int MAX_PAIRS = MAX_T * MAX_K;
    static constexpr int MAX_L     = 1024;

    int32_t T;
    int32_t K;
    int32_t n_cold;
    int32_t n_hot;
    int32_t all_ids[MAX_PAIRS];
    int32_t cold_tok[MAX_PAIRS];
    int32_t cold_exp[MAX_PAIRS];
    float   cold_wt[MAX_PAIRS];
    float   latent[MAX_T * MAX_L];
    alignas(64) uint32_t req_seq;
};

struct alignas(64) NcMailLayerResp {
    static constexpr int MAX_T = NcMailLayerReq::MAX_T;
    static constexpr int MAX_L = NcMailLayerReq::MAX_L;

    float cpu_out[MAX_T * MAX_L];
    alignas(64) uint32_t resp_seq;
};

struct alignas(64) NcMailControl {
    alignas(64) uint32_t abort_flag;
    alignas(64) uint32_t timed_out_layer;
};

struct NcSlotUpdateBatch {
    static constexpr int MAX_UPDATES = 8;
    int32_t expert[MAX_UPDATES];
    int32_t slot[MAX_UPDATES];
    int32_t count;
};

// Per-token canonical-order task index map for zero-atomicAdd deterministic W2 reduction in decode mailbox
struct NcMailTokHot {
    int32_t cnt[NcMailLayerReq::MAX_T];
    int32_t task[NcMailLayerReq::MAX_T][NcMailLayerReq::MAX_K];
};

void nc_update_slot_table_batch(int32_t* d_expert_to_slot, int E,
                                const NcSlotUpdateBatch& upd, cudaStream_t stream);

void nc_moe_mail_publish(const int32_t* d_topk_ids, const float* d_topk_wts,
                         const int32_t* d_expert_to_slot, const uint8_t* d_expert_pool,
                         size_t slot_stride, size_t off_s1, size_t off_w2, size_t off_s2,
                         const __nv_bfloat16* d_latent_in, float* d_latent_accum,
                         GpuExpertGroup* d_hot_groups, int32_t* d_hot_toks, float* d_hot_wts,
                         int32_t* d_hot_ngrp, int32_t* d_n_cold,
                         NcMailLayerReq* d_req,
                         int T, int E, int K, int L, uint32_t step_seq,
                         cudaStream_t stream,
                         NcMailTokHot* d_tok_hot = nullptr);

// Fused router Top-K + hot/cold partition + coherent mailbox publish (1 launch, E <= 512, T <= 8, K <= 16)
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
                                         NcMailTokHot* d_tok_hot = nullptr);

void nc_moe_mb_wait_and_rmsnorm(const float* d_latent_accum,
                                const int32_t* d_n_cold,
                                const NcMailLayerResp* d_resp,
                                NcMailControl* d_ctrl,
                                int layer_idx, uint32_t step_seq,
                                const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int L, float eps,
                                cudaStream_t stream,
                                uint8_t* out_act_q8 = nullptr,
                                uint64_t timeout_ns = 1500000000ULL,
                                const float* d_w2_part = nullptr,
                                const NcMailTokHot* d_tok_hot = nullptr);

// Single-launch compute-queue BF16 row gather/scatter (eliminates D2D SDMA queue switches on WDDM)
struct NcCopyRows8 {
    int32_t src_row[8] = {};
    int32_t dst_row[8] = {};
};
void nc_copy_rows_bf16(const __nv_bfloat16* src_base, __nv_bfloat16* dst_base,
                       NcCopyRows8 map, int count, int H, cudaStream_t stream);

// sp-mega: conv1d+SiLU + recurrence + gated o-norm of one decode token (T = 1) in one launch (CUDA only; stub on HIP)
void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream);

// MTP verify rollback: every descriptor copies `bytes` from `hist + accepted * bytes` to `dst`
struct NcRollbackDesc {
    void* dst;
    const void* hist;
    unsigned long long bytes;
};
void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream);

// sp-trunk: fused T == 1 and T == 1..8 kernels of the MoE routed branch (nc_trunk_fused.inc)
void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused_m(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int M, int N, float eps, cudaStream_t stream);

}  // namespace strata::nemochonk
