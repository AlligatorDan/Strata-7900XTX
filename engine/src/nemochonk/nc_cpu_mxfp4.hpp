// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX-512 / AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_cpu_act_q8.hpp"
#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
};

enum class Mxfp4IsaMode : uint8_t {
    Fallback      = 0,  // ARM64 NEON or portable scalar
    AVX2          = 1,  // AVX2 + FMA + F16C (exact F32)
    AVX512_F32    = 2,  // AVX-512F/BW/DQ/VL (exact F32 + software prefetch)
    AVX512_VNNI   = 3,  // AVX-512F/BW/DQ/VL + VNNI vpdpbusd (Q8_1 activations + software prefetch)
    AVX512_HYBRID = 4,  // Exact AVX-512 F32 for T=1 decode (cos=1.0), AVX-512 VNNI vpdpbusd for grouped cnt>=2 prefill
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..N) tokens in one DDR5 pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    bool w2_colmajor = false;            // Split-64 piece-blocked column-major MXFP4 W2 for exact ReLU^2 zero-skipping
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    int count = 0;                       // 1..N tokens hitting this expert
    int token_idx[8] = {};               // inline fast path for count <= 8
    float weight[8]  = {};
    const int*   ext_token_idx = nullptr; // optional flat storage when count > 8
    const float* ext_weight    = nullptr;

    inline const int*   tokens()  const noexcept { return ext_token_idx ? ext_token_idx : token_idx; }
    inline const float* weights() const noexcept { return ext_weight    ? ext_weight    : weight; }
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
    bool           w2_colmajor = false;
};

// Active CPU ISA name ("avx512-vnni", "avx512-f32", "avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;
bool nc_cpu_has_avx512() noexcept;
bool nc_cpu_has_avx512_vnni() noexcept;
Mxfp4IsaMode nc_select_mxfp4_isa() noexcept;
int nc_physical_cpu_count();

// Logical CPUs this process may run on: its affinity mask on Linux (a container cpuset, taskset, numactl),
// std::thread::hardware_concurrency() elsewhere. Always >= 1.
int nc_usable_cpu_count();
// Default CpuMxfp4Pool size when --cpu-threads is not given. The pool's workers spin while they wait for work,
// so this must not oversubscribe the CPUs counted by nc_usable_cpu_count(). Always >= 1.
int nc_auto_cpu_threads();

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }
    Mxfp4IsaMode isa_mode() const { return mxfp4_mode_; }
    bool pinned() const { return pin_enabled_; }
    void pin_current_thread_as_worker0() const noexcept;
    void pin_current_thread_as_host() const noexcept;
    int  host_pin_cpu() const noexcept { return host_cpu_; }
    void set_profile_timing(bool on) { profile_timing_ = on; }
    void set_dirty_merge_override(int mode) { dirty_merge_override_ = mode; } // -1=env/auto, 0=off, 1=on
    bool last_used_dirty_merge() const { return use_dirty_tls_; }
    double last_compute_ms() const { return last_compute_ms_; }
    double last_merge_ms() const { return last_merge_ms_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    int phys_cpus_ = 1;
    int decode_workers_ = 1;
    int active_threads_ = 1;
    bool use_avx2_ = false;
    Mxfp4IsaMode mxfp4_mode_ = Mxfp4IsaMode::Fallback;
    bool pin_enabled_ = false;
    int host_cpu_ = -1;
    std::vector<int> pin_cpus_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint64_t> smt_epoch_{0};
    alignas(64) std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<int> smt_sleeping_{0};
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    std::mutex smt_mu_;
    std::condition_variable smt_cv_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    bool has_mxfp4_groups_ = false;
    bool use_vnni_mxfp4_1tok_ = false;
    bool use_vnni_mxfp4_multi_ = false;
    bool all_w2_colmajor_ = false;
    bool has_w2_colmajor_ = false;
    int  dirty_merge_override_ = -1;
    int  cur_total_group_toks_ = 0;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<int> grp_inter_off_;
    std::vector<int> grp_order_;
    std::vector<float> inter_buf_;
    std::vector<float> tls_out_;
    std::vector<uint64_t> tls_dirty_;
    size_t tls_dirty_words_ = 0;
    bool use_dirty_tls_ = false;
    std::vector<uint8_t> tls_fused_scratch_;
    size_t tls_fused_stride_ = 0;
    bool use_fused_vnni_ = false;
    alignas(64) std::atomic<int> phase_{0};
    alignas(64) std::atomic<int> next_work_{0};
    bool profile_timing_ = false;
    double last_compute_ms_ = 0.0;
    double last_merge_ms_ = 0.0;

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    std::atomic<int> async_sleeping_{0};
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_mxfp4_w2_colmajor_1tok_avx2_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                         const float* inter, int I, float weight, float* dst128) noexcept;
void nc_mxfp4_w2_colmajor_multi_tok_avx2_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                              const float* const* inter_ptrs, const float* weights,
                                              const int* tok_ids, int cnt, int I, int H,
                                              int piece_row0, float* my_out) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
#endif

// Internal AVX-512F/BW/DQ/VL + VNNI hooks (compiled in nc_cpu_mxfp4_avx512.cpp, called strictly behind runtime CPUID checks)
#if defined(NC_HAVE_AVX512_TU)
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base,  size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_quant_f32_to_q8_1_avx512_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
float nc_mxfp4_dot_q8_1_avx512_vnni_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                         const NcCpuActQ8_1* act, int K) noexcept;
void nc_mxfp4_tile_1tok_avx512_vnni_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base,  size_t scale_stride,
                                         const NcCpuActQ8_1* act, int K, int nrows,
                                         float* out) noexcept;
void nc_mxfp4_tile_multi_tok_avx512_vnni_impl(const uint8_t* packed_base, size_t packed_stride,
                                              const uint8_t* scale_base,  size_t scale_stride,
                                              const NcCpuActQ8_1* const* act_ptrs, int cnt,
                                              int K, int nrows, float* out_row_major) noexcept;
size_t nc_mxfp4_expert_fused_scratch_bytes(int H, int I) noexcept;
int nc_mxfp4_expert_fused_chunk_cap() noexcept;
void nc_mxfp4_expert_fused_avx512_vnni_impl(const uint8_t* w1_packed, size_t w1_pstride,
                                            const uint8_t* w1_scale,  size_t w1_sstride,
                                            const uint8_t* w2_packed, size_t w2_pstride,
                                            const uint8_t* w2_scale,  size_t w2_sstride,
                                            const NcCpuActQ8_1* x_q8_all, size_t kq_per_H,
                                            const int* tok_ids, const float* tok_wts, int cnt,
                                            int H, int I, float clamp_scale,
                                            float* my_out,
                                            void* tls_scratch, size_t tls_scratch_bytes) noexcept;
void nc_mxfp4_w2_colmajor_1tok_avx512_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                           const float* inter, int I, float weight, float* dst128) noexcept;
void nc_mxfp4_w2_colmajor_multi_tok_avx512_impl(const uint8_t* w2_piece_packed, const uint8_t* w2_piece_scale,
                                                const float* const* inter_ptrs, const float* weights,
                                                const int* tok_ids, int cnt, int I, int H,
                                                int piece_row0, float* my_out) noexcept;
size_t nc_mxfp4_expert_fused_colmajor_scratch_bytes(int H, int I) noexcept;
void nc_mxfp4_expert_fused_colmajor_avx512_impl(const uint8_t* w1_packed, size_t w1_pstride,
                                                const uint8_t* w1_scale,  size_t w1_sstride,
                                                const uint8_t* w2_packed, const uint8_t* w2_scale,
                                                const NcCpuActQ8_1* x_q8_all, size_t kq_per_H,
                                                const int* tok_ids, const float* tok_wts, int cnt,
                                                int H, int I, float clamp_scale,
                                                float* my_out,
                                                void* tls_scratch, size_t tls_scratch_bytes) noexcept;
void nc_f32_reduce_add_avx512_impl(float* dst, const float* base, size_t stride,
                                   int n_srcs, size_t n) noexcept;
void nc_f32_add_ptrs_avx512_impl(float* dst, const float* const* srcs,
                                 int n_srcs, size_t n) noexcept;
#else
inline int nc_mxfp4_expert_fused_chunk_cap() noexcept { return 64; }
#endif

}  // namespace strata::nemochonk
