// engine/src/glimmer/glimmer_engine.cu - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU CUDA engine

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_flash_attn.cuh"
#include "glimmer_hip_kernels.cuh"
#include "glimmer_hip_prompt_attn_rdna2.cuh"
#include "glimmer_hip_quant.cuh"
#include "glimmer_hip_wmma.cuh"
#include "glimmer_rdna2_i8.cuh"
#include "nc_elastic_hip.hpp"

#include "../glimmer_cpu_ffn.hpp"
#include "../glimmer_cpu_selector.hpp"
#include "../glimmer_engine.hpp"
#include "../glimmer_host_pool.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_planner.hpp"
#include "../glimmer_protocol.hpp"
#include "../glimmer_suffix.hpp"
#include "../glimmer_vision.hpp"
#include "../nc_image_ids.hpp"
#include "../snapshot_thinning.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ---- HIP Elastic VMM wrapper (uses hip/nc_elastic_hip.hpp with safe static fallback) ----

struct VmmBuffer {
    strata::nemochonk::NcVmmRange range;
    uintptr_t base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    int dev = 0;

    bool init(int device, size_t total_bytes, size_t init_bytes) {
        release();
        dev = device;
        if (hipSetDevice(dev) != hipSuccess) return false;
        const uint64_t g = strata::nemochonk::nc_vmm_granularity(dev);
        if (g == 0) return false;
        gran = static_cast<size_t>(g);
        if (!range.reserve(dev, static_cast<uint64_t>(total_bytes))) return false;
        base = reinterpret_cast<uintptr_t>(range.base());
        reserved_bytes = static_cast<size_t>(range.chunks()) * gran;
        mapped_bytes = 0;
        if (init_bytes > 0 && !ensure_mapped(init_bytes)) {
            release();
            return false;
        }
        return true;
    }


    bool ensure_mapped(size_t need_bytes) {
        if (need_bytes <= mapped_bytes) return true;
        if (base == 0 || gran == 0) return false;
        const size_t clamped = std::min(need_bytes, reserved_bytes);
        const int64_t want_chunks = static_cast<int64_t>((clamped + gran - 1) / gran);
        const int64_t cur_chunks = range.mapped_prefix();
        if (want_chunks <= cur_chunks) {
            mapped_bytes = static_cast<size_t>(cur_chunks) * gran;
            return true;
        }
        if (hipSetDevice(dev) != hipSuccess) return false;
        if (!range.map_range(cur_chunks, want_chunks, []() -> uint64_t { return 0; })) {
            return false;
        }
        mapped_bytes = static_cast<size_t>(range.mapped_bytes());
        return true;
    }


    void release() {
        range.release();
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
        gran = 0;
    }

    ~VmmBuffer() { release(); }
    VmmBuffer() = default;
    VmmBuffer(const VmmBuffer&) = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;
    VmmBuffer(VmmBuffer&& o) noexcept
        : range(std::move(o.range)), base(o.base), reserved_bytes(o.reserved_bytes),
          mapped_bytes(o.mapped_bytes), gran(o.gran), dev(o.dev) {
        o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0;
    }
    VmmBuffer& operator=(VmmBuffer&& o) noexcept {
        if (this != &o) {
            release();
            range = std::move(o.range);
            base = o.base; reserved_bytes = o.reserved_bytes;
            mapped_bytes = o.mapped_bytes; gran = o.gran; dev = o.dev;
            o.base = 0; o.reserved_bytes = 0; o.mapped_bytes = 0; o.gran = 0;
        }
        return *this;
    }
};

// ---- Small RAII CUDA Helpers ----

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    void* d_ptr_ = nullptr;
    size_t count_ = 0;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable, bool try_map = false) {
        reset();
        if (count == 0) return;
        if (try_map) {
            const unsigned mflags = flags | cudaHostAllocMapped;
            if (cudaHostAlloc(&ptr, count * sizeof(T), mflags) == cudaSuccess && ptr != nullptr) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, ptr, 0) == cudaSuccess && dp != nullptr) {
                    d_ptr_ = dp;
                } else {
                    (void)cudaGetLastError();
                }
                count_ = count;
                return;
            }
            (void)cudaGetLastError();
            ptr = nullptr;
        }
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
        count_ = count;
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            d_ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr; }
    void* dev_ptr() const { return d_ptr_; }
    size_t count() const { return count_; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

// ---- Cleanroom Type & KV Format Converters ----

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline kernels::KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return kernels::KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return kernels::KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return kernels::KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return kernels::KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return kernels::KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return kernels::KvCacheFmt::NvFp4;
        default:            return kernels::KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(__half);
    }
}

inline int width_to_graph_idx(int W) noexcept {
    switch (W) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

inline int batch_bucket_idx(int B_pad) noexcept {
    switch (B_pad) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

// ---- Small Device Utility Kernels ----

__global__ void k_scale_f32(float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void k_scale_f32_dev(float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
}

__global__ void k_interleave_kv_rows(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kv_out, int T, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || c >= kv_dim) return;
    const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
    const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
    kv_out[dst_row + c] = k[src_off];
    kv_out[dst_row + kv_dim + c] = v[src_off];
}

__global__ void __launch_bounds__(256) k_fp8_amax_reduce(
    const float* __restrict__ x, int64_t n, uint32_t* __restrict__ d_amax_u32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            // IEEE-754 non-negative floats are strictly monotonic under uint32 atomicMax.
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

enum class ActBufFormat { Invalid, Fp16, Bf16, Fp8, NvFp4, MxFp8, NvFp4Lt };
enum class LogitMode { None, LastRaw, AllRaw, AllRawUnscaled, LastGreedyArgmax, AllGreedyArgmax, TailNRaw };

struct DeviceWorkspace {
    static constexpr size_t kTileDeqPanelBytes = 16ull * 1024ull * 1024ull; // baseline 16 MiB x 2 = 32 MiB
    static constexpr size_t kLtWsBytes = 8ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 64;

    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool is_uma = false;
    bool has_wmma = false;
    GlimmerArchClass arch_class = GlimmerArchClass::Unknown;
    bool rdna2_prefill = false;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    CudaEventGuard ev_tok_h2d;
    CudaEventGuard ev_df_tap_h2d;
    // Zero-BLAS cleanroom HIP backend (native Wave32 WMMA + tiled dense GEMMs).

    // Dynamic tile dequantization pool (32 MiB double-buffered)
    uint8_t* tile_deq_buf = nullptr;
    size_t tile_deq_pool_bytes = 2ull * kTileDeqPanelBytes;
    size_t tile_deq_panel_bytes = kTileDeqPanelBytes;
    uint32_t* d_amax_u32 = nullptr;
    float* d_act_scale = nullptr;
    int32_t* d_tok_ids = nullptr; // [max(kMaxChunk, 64)] token IDs for zero-copy GPU embedding gather

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (holds stacked K+V [max_t, 512] or draft K [max_t, 1024])
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    size_t arena_b_bytes = 0;   // total byte capacity of Arena B (holds branch [0..T*H*4) + disjoint BF16 FFN act)
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    void*  ffn_q8_1 = nullptr;  // [3, (I+31)/32] dedicated non-aliasing Q8_1 buffer for T=1..3 fused SwiGLU->down
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr; // [max_logit_rows]
    kernels::DraftCand* topk_part = nullptr; // 2-stage argmax & topk16 scratch
    uint8_t* topk_part_cnt = nullptr;        // [rows * splits] valid candidate counts
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // shared activation scratch: Q8_1 / FP16 / BF16 / FP8
    __half* x_f16 = nullptr;
    bool q8_1_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool nvfp4_act_has_dyn_scale = false;

    // Hybrid CPU+GPU FFN overlapped execution resources (allocated only if any layer on this device is split)
    bool has_hybrid_ffn = false;
    cudaStream_t copy_out_stream = nullptr;
    cudaStream_t copy_in_stream = nullptr;
    cudaStream_t ram_kv_stream = nullptr;
    CudaEventGuard ev_ram_kv_src;
    CudaEventGuard ev_ram_kv_done[2];
    CudaEventGuard ev_x_ready;
    CudaEventGuard ev_d2h_done;
    CudaEventGuard ev_h2d_done;
    CudaEventGuard ev_h2d_slot_done[2];
    CudaEventGuard ev_cpu_y_consumed[2];
    bool slot_h2d_pending[2] = {false, false};
    bool slot_y_consumed_pending[2] = {false, false};
    float* d_y_cpu[2] = {nullptr, nullptr}; // 2 private non-aliased [kMaxChunk, H] device slots
    PinnedBuf<float> h_ffn_x[2];
    PinnedBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;

    // DFlash-2 tap & scratch buffers (only on draft / tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [taps_rows, 5 * H]
    int taps_rows = 0;
    float* df_ctx = nullptr;    // aliases Arena B
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, selector_rank]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15]
    float* df_cand_q = nullptr; // [15, 16] or [max_df_k_tot, 16]
    float* df_cand_scores = nullptr; // [15, 16] or [max_df_k_tot, 16] post-bilinear selector scores
    float* d_cal_acc = nullptr; // [kMaxSoloVerify * 8] online calibration expected acceptance
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16]
    int32_t* df_anchor = nullptr; // [1] or [max_df_batch]
    kernels::DraftSampleState* df_sample_state = nullptr; // [1] or [max_df_batch]
    int* df_d_kv_len = nullptr; // [1]
    // Sprint C: Lossless 16-node DFlash-2 tree speculation buffers (single-GPU draft/tail device)
    kernels::DflashTreeMeta* d_tree_meta = nullptr;
    float* d_tree_cand_q = nullptr;      // [16, 16]
    float* d_tree_cand_scores = nullptr; // [16, 16] post-bilinear scores for Tree-16 online_cal
    int32_t* d_tree_node_next = nullptr; // [16]
    int32_t* d_tree_node_tok = nullptr;  // [16]
    kernels::DflashTreeVerifyOut* d_tree_verify_out = nullptr;
    kernels::TreeKvLayerDesc* d_tree_kv_layers = nullptr; // [n_layers]
    int32_t* d_df_graft = nullptr; // [5]: {count, tok0..tok3} for GLIMMER_DFLASH_GRAFT=1
    int* df_d_min_pos = nullptr; // [1] lower bound on valid draft KV positions (#11186)

    // Solo KV caches per layer on this device (when !paged_batch_active)
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;

    // Paged batching KV pools (single GPU, when paged_batch_active)
    std::vector<void*> batch_swa_k;      // [n_layers] non-null for SWA layers: [parallel_slots * batch_swa_cap]
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;   // [n_global_layers] [total_phys_pages * 64]
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;    // [parallel_slots * max_pages_per_slot]
    int32_t* d_slot_ids = nullptr;       // [64] fixed decode batch slot ids
    int32_t* d_slot_pos = nullptr;       // [64] fixed decode batch slot positions
    int32_t* d_group_slots = nullptr;    // [64] grouped WMMA paged attention slot ids
    int32_t* d_group_pos0 = nullptr;     // [64] grouped WMMA paged attention starting pos
    int32_t* d_group_row0 = nullptr;     // [64] grouped WMMA paged attention starting Q row
    int32_t* d_group_len = nullptr;      // [64] grouped WMMA paged attention row count (1..4)
    int32_t* d_df_row_slots = nullptr;   // [max(128, kMaxChunk)] batched DFlash per-row slot id
    int32_t* d_df_row_pos = nullptr;     // [max(128, kMaxChunk)] batched DFlash per-row abs pos
    int32_t* d_df_batch_slots = nullptr; // [16] batched DFlash per-slot id
    int32_t* d_df_batch_kv_len = nullptr;// [16] batched DFlash per-slot kv_len
    int32_t* d_df_tap_src_rows = nullptr;// [64] compacted tap row indices
    int32_t* d_prefill_slot_ids = nullptr; // [kMaxChunk] paged prefill slot ids
    int32_t* d_prefill_slot_pos = nullptr; // [kMaxChunk] paged prefill positions
    int32_t* d_batch_argmax = nullptr;   // [64] fixed decode argmax output

    // Split-KV + TC16 Split-K scratch
    float* kv_part_o = nullptr;
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;
    int32_t* splitk_counters = nullptr; // [1024] zero-initialized lock-free self-resetting Split-K counters
    void* pa_scratch = nullptr;          // STRATA_GLIMMER_PA_RDNA2: q of one chunk, rounded

    // Draft KV ring buffers
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        const bool any_gpu = (stream || copy_out_stream || copy_in_stream || ram_kv_stream ||
                              ev_emb_h2d || ev_tok_h2d || ev_df_tap_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty());
        if (any_gpu) cudaSetDevice(dev);

        ev_emb_h2d.reset();
        ev_tok_h2d.reset();
        ev_df_tap_h2d.reset();
        ev_ram_kv_src.reset();
        ev_ram_kv_done[0].reset();
        ev_ram_kv_done[1].reset();
        ev_x_ready.reset();
        ev_d2h_done.reset();
        ev_h2d_done.reset();
        ev_h2d_slot_done[0].reset();
        ev_h2d_slot_done[1].reset();
        ev_cpu_y_consumed[0].reset();
        ev_cpu_y_consumed[1].reset();
        h_ffn_x[0].reset();
        h_ffn_x[1].reset();
        h_ffn_y[0].reset();
        h_ffn_y[1].reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (ram_kv_stream) { cudaStreamDestroy(ram_kv_stream); ram_kv_stream = nullptr; }
        if (copy_out_stream) { cudaStreamDestroy(copy_out_stream); copy_out_stream = nullptr; }
        if (copy_in_stream) { cudaStreamDestroy(copy_in_stream); copy_in_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(vocab));

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Pre-scan GGUF tensor byte counts so plan_glimmer_placement() gets exact per-layer sizes before GPU upload.
void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float); // norm vectors
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

// Phase 4A: Strictly causal per-session/per-slot Online Full-Information DFlash temp_scale calibrator.
// Observes Rao-Blackwellized expected acceptance E[accept](theta) = sum_c min(p(c), q_theta(c)) strictly from
// COMPLETED prior rounds (never current round), preserving exact 0-KLD target distribution p.
struct DflashOnlineCalState {
    static constexpr int kN = kernels::kOnlineCalN;
    float ewma[kN] = {};
    float weight = 0.0f;
    int best_idx = 4;

    void reset(float init_scale = 1.0f) {
        best_idx = 4;
        float best_d = 1e9f;
        for (int k = 0; k < kN; ++k) {
            ewma[k] = 0.0f;
            const float d = std::fabs(kernels::online_cal_scale(k) - init_scale);
            if (d < best_d) { best_d = d; best_idx = k; }
        }
        weight = 0.0f;
    }

    float current_scale(float fallback) const {
        return (weight >= 2.0f) ? kernels::online_cal_scale(best_idx) : fallback;
    }

    void observe_rows(const float* cal_rows, int n_valid_rows) {
        if (!cal_rows || n_valid_rows <= 0) return;
        constexpr float kDecay = 0.88f;
        constexpr float kHyst = 0.004f;
        bool any = false;
        for (int r = 0; r < n_valid_rows; ++r) {
            const float* cr = cal_rows + static_cast<size_t>(r) * kN;
            if (!(cr[0] >= 0.0f && std::isfinite(cr[0]))) continue;
            weight = weight * kDecay + 1.0f;
            for (int k = 0; k < kN; ++k) {
                const float v = (std::isfinite(cr[k]) && cr[k] >= 0.0f) ? cr[k] : 0.0f;
                ewma[k] = ewma[k] * kDecay + v;
            }
            any = true;
        }
        if (!any || weight < 2.0f) return;
        int argmax_k = best_idx;
        const float cur_score = ewma[best_idx] / weight;
        float max_score = cur_score;
        for (int k = 0; k < kN; ++k) {
            const float sc = ewma[k] / weight;
            if (sc > max_score) {
                max_score = sc;
                argmax_k = k;
            }
        }
        if (argmax_k != best_idx && max_score > cur_score + kHyst) {
            best_idx = argmax_k;
        }
    }
};

inline bool env_batch_df_adapt() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("GLIMMER_BATCH_DF_ADAPT");
        return e && e[0] == '1';
    }();
    return enabled;
}

struct BatchSlotRuntime {
    bool parked = false;             // #11028: part-read prompt parked via BYIELD (all_tokens[0..pos) in KV, no active request)
    bool active = false;
    bool retained = false;           // idle yet retains intact Global KV + SWA + optional DFlash ring for Turn 2+
    bool ephemeral = false;          // what the slot holds now must not be kept
    bool next_ephemeral = false;     // set by the next request before it is admitted
    bool prefilling = false;         // mid-admission (protected from eviction during interleaved batch_step)
    uint64_t retained_seq = 0;       // LRU clock for evicting oldest retained idle slot under page pressure
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    uint64_t ze_seed = 42ULL;
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens; // prompt + generated tokens held in this slot
    int64_t swa_oldest = 0;          // earliest token still intact in this slot's SWA ring
    SuffixDrafter suffix;            // per-slot 128K SAM suffix drafter (0 extra VRAM)
    bool suffix_ready = false;
    int df_pos = 0;                  // per-slot DFlash-2 KV ring position
    int64_t df_oldest = 0;           // earliest token still intact in this slot's DFlash-2 ring
    bool df_ready = false;
    DflashOnlineCalState online_cal{}; // Phase 4A: per-slot causal temp_scale calibrator
};

struct SwaRadixSnapshot {
    std::vector<int32_t> tokens;     // exact prefix tokens [0 .. snap_pos - 1], snap_pos is a multiple of 64
    int snap_pos = 0;
    int swa_count = 0;               // number of trailing SWA positions saved [snap_pos - swa_count .. snap_pos - 1]
    int df_count = 0;                // number of trailing DFlash positions saved (0 if not captured)
    bool has_df_ring = false;
    bool hot = false;                // refreshed on capture/hit/restore when GLIMMER_SNAPSHOT_PROTECT_HOT=1
    bool is_boundary = false;        // shared-prefix / 16K mid-prefill boundary checkpoint
    int source_slot = -1;
    uint64_t lru_seq = 0;
    std::vector<uint8_t> swa_bytes;  // packed per-SWA-layer K then V spans (<= 41.4 MiB for 2048 tok Q8_0)
    std::vector<uint8_t> df_bytes;   // packed per-DFlash-layer K then V spans (<= 40.0 MiB for 2048 tok FP16)
};

// Tier-1 host RAM swapped global KV page (all n_global_layers K+V packed contiguously, 260 KiB/page at Q4_1).
struct RamKvPage {
    KvPageHashKey key{};
    int32_t logical_page_idx = 0;
    uint64_t lru_seq = 0;
    std::vector<uint8_t> bytes;
};

} // namespace

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;   // Wide-64 linear suffix max verify width
    static constexpr int kGraphWidthCount = 7;  // W in {1, 2, 4, 8, 16, 32, 64}
    static constexpr int kBatchBucketCount = 7; // B in {1, 2, 4, 8, 16, 32, 64}

    GlimmerEngineOptions options;
    GlimmerModelData model;
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    kernels::KvCacheFmt global_kv_fmt = kernels::KvCacheFmt::Fp16;
    kernels::KvCacheFmt swa_kv_fmt = kernels::KvCacheFmt::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;
    struct MultimodalGenContext {
        const std::vector<int32_t>* full_cache_ids = nullptr;
        int pre_reused_tokens = 0;
        bool allow_dflash = true;
    };
    MultimodalGenContext mm_gen_ctx{};

    int kMaxChunk = 256;
    int kv_splits_t1 = 64;
    int kv_splits_t16 = 32;
    int kv_splits_swa = 8; // GLIMMER_KV_SPLITS_SWA: opt-in SWA Split-KV split count (1..64, default 8)
    bool kv_splits_t16_explicit = false;
    bool kv_splits_swa_explicit = false;
    bool use_fast_exp2 = false;
    bool disable_tc16 = false;
    bool use_batch_sync_consolidate = false;
    bool use_gpu_sample = false;
    int attn_wmma_split_mode = 0; // 0=off, 1=global T=2..16, 2=global+SWA T=2..16
    int suffix_min_dflash = 4;    // min suffix draft width to preempt DFlash-2
    uint32_t gpu_sample_step = 0;
    bool use_fp8_prefill = false;
    bool use_nvfp4_prefill = true;
    bool use_suffix = true;
    bool use_ze_spec = false;
    bool dflash_stochastic = true;      // GLIMMER_DFLASH_STOCHASTIC: 1=stochastic Leviathan draft (default), 0=one-hot argmax
    float dflash_temp_scale = 1.0f;     // GLIMMER_DFLASH_TEMP_SCALE: draft temperature multiplier (100% lossless via cand_q)
    bool dflash_online_cal = false;     // GLIMMER_DFLASH_ONLINE_CAL: 1=causal online full-info temp_scale calibration (opt-in)
    bool use_dflash_tree = false;       // GLIMMER_DFLASH_TREE: opt-in 16-node best-first tree speculation (0-KLD greedy & T>0)
    bool use_dflash_graft = false;      // GLIMMER_DFLASH_GRAFT: opt-in root-only SAM -> Tree-16 sibling grafting (0-KLD)
    int dflash_tree_max_sib = 4;        // GLIMMER_DFLASH_TREE_MAX_SIB: max deterministic siblings per node (0..7)
    float dflash_tree_temp_inv = 1.0f;  // GLIMMER_DFLASH_TREE_TEMP / GLIMMER_DFLASH_TREE_TAU: inverse temp for greedy tree reach softmax
    float dflash_tree_alpha = 0.55f;    // GLIMMER_DFLASH_TREE_ALPHA: stochastic primary acceptance floor calibration
    float dflash_tree_beta0 = 1.0f;     // GLIMMER_DFLASH_TREE_BETA0: #12041 depth-0 bilinear weight (opt-in, default 1.0)
    float dflash_tree_beta_deep = 1.0f; // GLIMMER_DFLASH_TREE_BETA_DEEP: #12041 depth>=1 bilinear weight (opt-in, default 1.0)
    bool dflash_tree_adapt = false;     // GLIMMER_DFLASH_TREE_ADAPT: Phase 3 opt-in residual-mass sibling ranking (0-KLD)
    float dflash_tree_sharp = 1.0f;     // GLIMMER_DFLASH_TREE_SHARP: Phase 3 opt-in proposal sharpening multiplier [0.15,2.0] (0-KLD)
    bool use_dflash_tree_batch1 = false;// GLIMMER_DFLASH_TREE_BATCH1: Phase 3 opt-in paged BGEN B=1 Tree-16 (0-KLD)
    bool all_swa_kv_stacked = false;    // true when every SWA layer uses stacked wkv (for contiguous solo tree RoPE)
    DflashOnlineCalState solo_online_cal{};
    bool verify_split_top64 = true;     // GLIMMER_VERIFY_SPLIT: 1=2-stage split-vocab Top-64 Leviathan (default), 0=1-stage
    bool solo_zero_sync = true;         // GLIMMER_SOLO_ZERO_SYNC: 1=keep df_ids on GPU between draft & verify (default), 0=sync
    bool batch_zero_sync = true;        // GLIMMER_BATCH_ZERO_SYNC: 1=1-sync full-step Batch-4 draft+verify super-graph (default)
    bool use_win_poll_wait = false;     // GLIMMER_WIN_POLL_WAIT: opt-in mapped-memory _mm_pause() polled wait (default 0)
    bool use_small_copy = false;        // GLIMMER_SMALL_COPY: opt-in compute-stream k_small_copy_4 for tiny H2D/D2H (default 0)
    bool can_map_host_mem = false;
    PinnedBuf<uint32_t> h_poll_fence;
    uint32_t poll_fence_seq = 0u;
    PinnedBuf<int32_t> h_df_pos_pair;
    PinnedBuf<int32_t> h_df_graft;
    PinnedBuf<int32_t> h_solo_pos;
    bool attn_split_w16 = true;         // GLIMMER_ATTN_SPLIT_W16: 0=off, 1=paged solo/B=2 (default), 2=paged+contiguous
    bool kv_splits_align = false;       // GLIMMER_KV_SPLITS_ALIGN: 1=align global T=16 splits to min(64, w.sm_count) (48 on 7900 XTX), opt-in A/B
    bool fuse_lm_topk = false;          // GLIMMER_FUSE_LM_TOPK: opt-in persistent fused LM-head->TopK1/16/64 (default 0)
    int draft_offer_k = 15;
    // Fixed before graph capture. Zero keeps the full 15-row selector.
    int short_host_rows = 0;
    bool fast_draft_taps = false;
    int tc16_bm_mode = 0;
    bool prof_ops = false;
    bool prof_rounds = false;
    const bool ref_f32_mode = (std::getenv("GLIMMER_REF_F32") != nullptr &&
                               std::atoi(std::getenv("GLIMMER_REF_F32")) != 0);
    int logit_tail_n = 1;
    std::string spec_trace_path;
    int prof_op_t_override = 0;  // GLIMMER_PROFILE_T: 0=auto, -1=any T, >0=specific T
    bool prof_prefill = false;   // GLIMMER_PROFILE_PREFILL=1: run prof_ops during prefill too
    const bool tap_pinned = (std::getenv("GLIMMER_TAP_PINNED") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_TAP_PINNED")) != 0);
    const bool enable_kv_flash_fp32 = (std::getenv("GLIMMER_KV_FLASH_FP32") != nullptr &&
                                       std::atoi(std::getenv("GLIMMER_KV_FLASH_FP32")) != 0);
    const bool enable_sm61_dp4a = (std::getenv("GLIMMER_SM61_DP4A") != nullptr &&
                                   std::atoi(std::getenv("GLIMMER_SM61_DP4A")) != 0);
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }

    SuffixDrafter suffix;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching state
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> 0..n_global_layers-1 or -1 for SWA
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    SharedKvPageCore kv_pool;
    TieredKvTracker tiered_kv;
    uint64_t batch_fence = 1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    PinnedBuf<int32_t> h_slot_ids;
    PinnedBuf<int32_t> h_slot_pos;
    PinnedBuf<int32_t> h_group_slots;
    PinnedBuf<int32_t> h_group_pos0;
    PinnedBuf<int32_t> h_group_row0;
    PinnedBuf<int32_t> h_group_len;
    PinnedBuf<int32_t> h_batch_tokens;
    kernels::BatchSpecVerifyParam* d_spec_params = nullptr;
    int32_t* d_spec_accept = nullptr;
    PinnedBuf<kernels::BatchSpecVerifyParam> h_spec_params;
    PinnedBuf<int32_t> h_spec_accept;
    kernels::BatchZeroSyncMeta* d_bzs_meta = nullptr;
    kernels::BatchZeroSyncOut* d_bzs_out = nullptr;
    PinnedBuf<kernels::BatchZeroSyncMeta> h_bzs_meta;
    PinnedBuf<kernels::BatchZeroSyncOut> h_bzs_out;
    int paged_wmma_split_mode = 2;   // GLIMMER_PAGED_WMMA_SPLIT: 0=off, 1=global, 2=global+SWA
    int batch_draft_mode = 0;        // GLIMMER_BATCH_DRAFT: 0=off, 1=suffix, 2=dflash+suffix
    int batch_spec_max_t = 16;       // GLIMMER_BATCH_SPEC_MAX_T: max total verify rows (16 or 32)
    int batch_dflash_k_override = 0; // GLIMMER_BATCH_DFLASH_K: optional explicit offer_k (1..15)
    int batch_df_m_override = 0;     // GLIMMER_BATCH_DF_M: optional DFlash block size M (even in 2..16)
    bool radix_reuse_enabled = true; // GLIMMER_RADIX_REUSE: retain completed slots + Radix/SWA snapshots (default ON)
    int max_swa_snapshots = 16;      // GLIMMER_SWA_SNAPSHOTS: host RAM LRU snapshots for prompt-end & post-eviction Radix hits
    int snapshot_stride = 0;         // GLIMMER_SWA_SNAPSHOT_STRIDE: thin a conversation's snapshots (0 = off)
    uint64_t snapshots_thinned = 0;
    uint64_t evict_hysteresis = 0;   // GLIMMER_EVICT_HYSTERESIS: idle-slot eviction hysteresis window (LRU ticks)
    bool snapshot_protect_hot = false; // GLIMMER_SNAPSHOT_PROTECT_HOT: protect hot/boundary SWA snapshots from LRU eviction
    bool swa_checkpoint_enabled = false; // GLIMMER_SWA_CHECKPOINT: auto mid-prefill 16K/LCP host-RAM SWA checkpoints
    int ram_kv_mib_env = 0;          // GLIMMER_RAM_KV_MIB: opt-in Tier-1 host RAM global KV page swap budget (MiB)
    int ram_kv_stage_mib_env = 0;    // GLIMMER_RAM_KV_STAGE_MIB: opt-in double-buffered portable pinned staging ring (0..64 MiB)
    bool ram_kv_async_env = false;   // GLIMMER_RAM_KV_ASYNC: dedicated non-blocking DMA stream for RAM-KV staging
    size_t ram_kv_stage_half_bytes = 0;
    PinnedBuf<uint8_t> ram_kv_stage[2];
    bool ram_kv_stage_busy[2] = {false, false};
    uint64_t ram_kv_budget_bytes = 0;
    uint64_t ram_kv_used_bytes = 0;
    uint64_t ram_kv_lru_clock = 0;
    uint64_t ram_kv_spills = 0;
    uint64_t ram_kv_restores = 0;
    uint64_t ram_kv_evictions = 0;
    size_t ram_kv_layer_page_bytes = 0;
    size_t ram_kv_page_total_bytes = 0;
    std::unordered_map<KvPageHashKey, RamKvPage, KvPageHashKeyHasher> ram_kv_map;
    std::vector<std::vector<uint8_t>> ram_kv_freelist;
    uint64_t retained_lru_clock = 0;
    uint64_t snapshot_lru_clock = 0;
    std::vector<SwaRadixSnapshot> swa_snapshots;
    uint64_t retained_slot_hits = 0;
    uint64_t snapshot_radix_hits = 0;
    uint64_t total_reused_prompt_tokens = 0;
    int df_kv_slots_alloc = 1;       // number of per-slot DFlash-2 KV rings allocated
    size_t df_slot_stride_elems = 0; // elements per slot per layer in df_cache_k/v
    PinnedBuf<int32_t> h_df_row_slots;
    PinnedBuf<int32_t> h_df_row_pos;
    PinnedBuf<int32_t> h_df_batch_slots;
    PinnedBuf<int32_t> h_df_batch_kv_len;
    PinnedBuf<int32_t> h_df_tap_src_rows;
    PinnedBuf<int32_t> h_df_tap_slots;
    PinnedBuf<int32_t> h_df_tap_pos;
    bool h_df_tap_busy = false;
    PinnedBuf<int32_t> h_df_anchors;
    uint64_t batch_spec_rounds = 0;
    uint64_t batch_spec_emitted = 0;
    uint64_t batch_spec_offered = 0;
    uint64_t batch_spec_accepted = 0;
    uint64_t batch_spec_dflash_rounds = 0;
    uint64_t batch_spec_suffix_rounds = 0;
    double batch_prof_draft_s = 0.0;
    double batch_prof_target_s = 0.0;
    double batch_prof_taps_s = 0.0;
    bool iq_repack_done = false;
    bool q8_t16_repack_done = false;
    bool tile_repack_done = false;
    bool tile_repack_enabled = true;  // GLIMMER_TILE_REPACK: Phase 2 16-row tile-repacked WMMA/DP4A/prefill suite (default ON; =0 rollback)

    // Host selector pinned staging (~17 KiB D2H + ~1 KiB H2D)
    PinnedBuf<kernels::DraftCand> h_df_cands;
    PinnedBuf<uint8_t> h_df_cand_cnt;
    PinnedBuf<float> h_df_gate;
    PinnedBuf<int32_t> h_df_ids_sel;
    PinnedBuf<float> h_df_cand_q_sel;

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[12];         // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft, 8=draft_lm, 9=draft_sel, 10=dequant_tile, 11=dense_gemm
    OpStat qtype_stats[64];      // indexed by qtype (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;
    CudaEventGuard ev_pf0;
    CudaEventGuard ev_pf1;
    bool prof_t_matches(int T) const noexcept {
        return prof_op_t_filter < 0 || T == prof_op_t_filter;
    }

    // Compact modulo ring capacities (no power-of-2 4096 rounding)
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;
    int solo_cur_pos0 = -1; // host pos0 hint for ungraphed solo prefill (0-ULP FA2 v2 SWA dispatch; -1 when graphed)

    // Universal exact 2-stage bit-plane LM head (on tail device model.num_gpus - 1)
    bool use_bitplane_head = false;

    // Zero-copy host-mapped token_embd table for GPU batched embedding gather
    void* d_emb_table = nullptr;
    bool emb_table_registered = false;
    PinnedBuf<int32_t> h_tok_ids;
    bool h_tok_busy = false;

    DeviceWorkspace ws[2];
    PinnedBuf<float> h_emb;
    PinnedBuf<float> h_batch_logits;
    size_t h_batch_logits_cap = 0;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    PinnedBuf<float> h_cal_acc;
    PinnedBuf<int32_t> h_df_ids_async;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    float* d_pen_rep = nullptr;
    float* d_pen_freq = nullptr;
    float* d_pen_pres = nullptr;
    size_t pen_cap = 0;
    int pen_param_cap = 0;
    kernels::BatchSampleParam* d_sample_params = nullptr;
    int sample_param_cap = 0;
    PinnedBuf<kernels::BatchSampleParam> h_sample_params;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;
    std::vector<float> h_pen_rep;
    std::vector<float> h_pen_freq;
    std::vector<float> h_pen_pres;

    // Solo prompt prefix cache state
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0;
    bool kv_corrupted = false;

    // Priority-ordered lossless VRAM-headroom IQ* -> zero-LUT repacking registry (with dynamic KV-growth eviction)
    std::string target_gguf_path;
    struct RepackEntry {
        GpuMatrix* mat = nullptr;
        std::string tensor_name;
        int device = 0;
        int orig_qtype = 0;
        int repacked_qtype = 0;
        size_t orig_bytes = 0;
        size_t repacked_bytes = 0;
        int priority = 0;
    };
    std::vector<RepackEntry> repacked_entries;
    int test_evict_repack_mib = 0;
    int test_evict_repack_count = 0;
    bool test_evict_repack_done = false;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    // #11615: 2-slot host-RAM SWA tail checkpoints (0 B VRAM) so rollbacks past target_swa_ring_cap
    // restore the live SWA window instead of wiping the entire prefix cache to 0.
    struct SwaHostCheckpoint {
        SwaCheckpointRange range{};
        size_t row_bytes = 0;
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
        void clear() { range = {}; row_bytes = 0; k_data.clear(); v_data.clear(); }
        bool covers(int matched, int sw_win) const noexcept {
            return !k_data.empty() && !v_data.empty() && range.covers(matched, sw_win);
        }
    };
    SwaHostCheckpoint swa_ckpt[2];
    bool swa_ckpt_allowed = false;

    void clear_swa_checkpoints() {
        swa_ckpt[0].clear();
        swa_ckpt[1].clear();
    }

    bool can_restore_swa_checkpoint(int raw_matched) const noexcept {
        if (!swa_ckpt_allowed || paged_batch_active || raw_matched <= 0) return false;
        return swa_ckpt[1].covers(raw_matched, target_sw_win) ||
               swa_ckpt[0].covers(raw_matched, target_sw_win);
    }

    void save_swa_checkpoint(int slot, int anchor_pos) {
        if (!swa_ckpt_allowed || paged_batch_active || slot < 0 || slot > 1) return;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx || target_sw_win <= 0 || anchor_pos < target_sw_win) return;
        const int rows = std::min(anchor_pos, ring_cap);
        const int oldest = anchor_pos - rows;
        if (oldest < static_cast<int>(target_swa_oldest)) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        int n_swa = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) ++n_swa;
        }
        if (n_swa <= 0 || rb == 0) return;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        auto& ck = swa_ckpt[slot];
        const size_t layer_bytes = static_cast<size_t>(rows) * rb;
        const size_t total_bytes = static_cast<size_t>(n_swa) * layer_bytes;
        try {
            ck.k_data.resize(total_bytes);
            ck.v_data.resize(total_bytes);
        } catch (...) {
            ck.clear();
            return;
        }
        const int s0 = oldest % ring_cap;
        const int n1 = std::min(rows, ring_cap - s0);
        const int n2 = rows - n1;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
            const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
            uint8_t* hk = ck.k_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            uint8_t* hv = ck.v_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * rb,
                                          static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * rb, dk,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * rb, dv,
                                              static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost));
            }
            ++sw_i;
        }
        ck.row_bytes = rb;
        ck.range = SwaCheckpointRange{anchor_pos, oldest};
    }

    bool restore_swa_checkpoint_for(int matched) {
        if (!swa_ckpt_allowed || paged_batch_active || matched <= 0) return false;
        const SwaHostCheckpoint* ck = nullptr;
        if (swa_ckpt[1].covers(matched, target_sw_win)) ck = &swa_ckpt[1];
        else if (swa_ckpt[0].covers(matched, target_sw_win)) ck = &swa_ckpt[0];
        if (!ck) return false;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx) return false;
        const int earliest = std::max(0, matched + 1 - target_sw_win);
        const int rows = matched - earliest;
        if (rows <= 0) return true;
        const int ck_rows = ck->range.anchor_pos - ck->range.oldest_pos;
        const int src_off = earliest - ck->range.oldest_pos;
        const size_t rb = ck->row_bytes;
        const size_t layer_bytes = static_cast<size_t>(ck_rows) * rb;
        const int d0 = earliest % ring_cap;
        const int n1 = std::min(rows, ring_cap - d0);
        const int n2 = rows - n1;
        const auto& cfg = model.cfg;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                              : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
            uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                              : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
            const uint8_t* hk = ck->k_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            const uint8_t* hv = ck->v_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * rb, hk,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * rb, hv,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
            }
            ++sw_i;
        }
        target_swa_oldest = earliest;
        return true;
    }

    // Dual-GPU synchronization & staging
    PinnedBuf<float> h_stage_res;
    bool p2p_ok = false;
    CudaEventGuard ev_tap[2];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;
    CudaEventGuard ev_stage_h2d[2];
    int stage_h2d_dev = -1;
    bool stage_h2d_pending = false;

    // CUDA Graphs: solo per-width W in {1, 2, 4, 8, 16, 32, 64}, draft, and batched decode B in {1, 2, 4, 8, 16, 32, 64}
    // State: 0 = cold (eager warmup to populate cuBLASLt caches), 1 = warm (capture+launch), 2 = captured/attempted.
    cudaGraphExec_t graph_greedy_no_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_taps_state[kGraphWidthCount] = {};
    cudaGraph_t graph_verify16_raw = nullptr;
    cudaGraphExec_t graph_raw_no_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraph_t graph_draft_raw = nullptr;
    uint8_t graph_draft_state = 0;
    cudaGraph_t graph_tap_ingest16_raw = nullptr;
    bool graph_tap_ingest16_tried = false;
    bool cond_loop_tried = false;
    cudaGraphExec_t graph_batch_greedy[kBatchBucketCount] = {};
    uint8_t graph_batch_greedy_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_raw[kBatchBucketCount] = {};
    uint8_t graph_batch_raw_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_spec_greedy[20] = {};
    uint8_t graph_batch_spec_greedy_state[20] = {};
    cudaGraphExec_t graph_batch_spec_raw[20] = {};
    uint8_t graph_batch_spec_raw_state[20] = {};
    cudaGraphExec_t graph_batch_spec_raw_unsc[20] = {};
    uint8_t graph_batch_spec_raw_unsc_state[20] = {};
    struct BatchZsGraphEntry {
        cudaGraphExec_t exec = nullptr;
        uint8_t state = 0;
        uint64_t last_used = 0;
        int B_df = 0;
        int offer_k = 0;
        int M = 0;
        int verify_rows = 16;
        int n_groups_exec = 0;
        int max_group_len = 0;
        int uni_topk = 0;
        bool use_allrows = false;
        bool all_greedy = false;
        bool any_stoch = false;
        bool precomputed_top64 = false;
        bool use_adapt = false;
        bool use_cal = false;
    };
    static constexpr int kBatchZsGraphCap = 16;
    BatchZsGraphEntry graph_batch_full_zs[kBatchZsGraphCap] = {};
    uint64_t batch_zs_graph_use_seq = 0;
    cudaGraphExec_t graph_df_tap_ingest16 = nullptr;
    uint8_t graph_df_tap_ingest16_state = 0;
    cudaGraphExec_t graph_draft_batch[8] = {};
    uint8_t graph_draft_batch_state[8] = {};
    int graph_draft_batch_k[8] = {};
    int graph_draft_batch_m[8] = {};
    cudaGraphExec_t graph_greedy_taps_df = nullptr;
    uint8_t graph_greedy_taps_df_state = 0;
    cudaGraphExec_t graph_raw_taps_df = nullptr;
    uint8_t graph_raw_taps_df_state = 0;
    cudaGraphExec_t graph_raw_taps_df_unsc = nullptr;
    uint8_t graph_raw_taps_df_unsc_state = 0;
    cudaGraphExec_t graph_paged_solo_greedy[kGraphWidthCount] = {};
    uint8_t graph_paged_solo_greedy_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_paged_solo_raw[kGraphWidthCount] = {};
    uint8_t graph_paged_solo_raw_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_paged_solo_raw_unsc[kGraphWidthCount] = {};
    uint8_t graph_paged_solo_raw_unsc_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_unsc_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_unsc_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_paged_solo_greedy_df = nullptr;
    uint8_t graph_paged_solo_greedy_df_state = 0;
    cudaGraphExec_t graph_paged_solo_raw_df = nullptr;
    uint8_t graph_paged_solo_raw_df_state = 0;
    cudaGraphExec_t graph_paged_solo_raw_df_unsc = nullptr;
    uint8_t graph_paged_solo_raw_df_unsc_state = 0;
    // Sprint C: Dedicated HIP Graphs for 16-node tree speculation (draft + contiguous/paged target verify)
    cudaGraphExec_t graph_draft_tree = nullptr;
    uint8_t graph_draft_tree_state = 0;
    cudaGraphExec_t graph_greedy_taps_tree = nullptr;
    uint8_t graph_greedy_taps_tree_state = 0;
    cudaGraphExec_t graph_raw_taps_tree = nullptr;
    uint8_t graph_raw_taps_tree_state = 0;
    cudaGraphExec_t graph_raw_unsc_taps_tree = nullptr;
    uint8_t graph_raw_unsc_taps_tree_state = 0;
    cudaGraphExec_t graph_paged_solo_greedy_tree = nullptr;
    uint8_t graph_paged_solo_greedy_tree_state = 0;
    cudaGraphExec_t graph_paged_solo_raw_tree = nullptr;
    uint8_t graph_paged_solo_raw_tree_state = 0;
    cudaGraphExec_t graph_paged_solo_raw_unsc_tree = nullptr;
    uint8_t graph_paged_solo_raw_unsc_tree_state = 0;
    cudaGraphExec_t graph_batch_b1_tree[2] = {}; // [0]=greedy, [1]=stochastic paged BGEN B=1 Tree-16
    uint8_t graph_batch_b1_tree_state[2] = {};
    cudaGraphExec_t graph_taps[kMaxDraft] = {};
    uint8_t graph_taps_state[kMaxDraft] = {};
    PinnedBuf<int32_t> h_df_anchor;
    PinnedBuf<kernels::DraftSampleState> h_df_sample_state;
    PinnedBuf<kernels::DflashTreeVerifyOut> h_tree_verify_out;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) {
                // Drain in-flight GPU stream work on exception unwind so async mapped H2D/D2H
                // buffers cannot be overwritten or read by a subsequent request while in flight.
                for (int d = 0; d < impl->model.num_gpus; ++d) {
                    if (impl->ws[d].stream) {
                        (void)cudaSetDevice(d);
                        (void)cudaStreamSynchronize(impl->ws[d].stream);
                    }
                }
                (void)cudaGetLastError();
                impl->invalidate_cache();
            }
        }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        clear_swa_checkpoints();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const noexcept {
        return w.has_wmma && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace&) const noexcept {
        return false;
    }

    bool can_gpu_embed() const noexcept {
        const int qt = model.tok_embd.qtype;
        return d_emb_table != nullptr && (qt == 0 || qt == 1 || qt == 8 || qt == 30) &&
               (qt != 8 || (model.cfg.n_embd >= 32 && (model.cfg.n_embd & 31) == 0));
    }

    bool will_use_nvfp4_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_mxfp8_lt(const DeviceWorkspace&, const GpuMatrix&, int, bool) const noexcept {
        return false;
    }

    bool will_use_fp4_tc(const DeviceWorkspace&, const GpuMatrix&, int) const noexcept {
        return false;
    }

    bool will_use_q8_1_proj(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                            bool is_batched_decode) const noexcept {
        if (ref_f32_mode) return false;
        if (is_float_qtype(mat.qtype) || ((mat.n_in & 31) != 0)) return false;
        if (mat.nvfp4_prepacked) return T <= 7;
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_fp4_tc(w, mat, T)) return false;
        return (T <= 16) || use_wide_dp4a(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)));
    }

    // Wide DP4A covers verify and short tails. T>64 stays on the tiled INT8 prefill kernel.
    static bool use_wide_dp4a(const DeviceWorkspace& w, int T) noexcept {
        return w.rdna2_prefill && T <= 64;
    }

    static bool tiled_i8(const DeviceWorkspace& w, const GpuMatrix& m, int T, bool batched) {
        return w.rdna2_prefill && !batched && T > 64 &&
               rdna2::prompt::supported(m.qtype, m.n_in, m.n_out);
    }

    bool layer_attn_all_q8_1(const DeviceWorkspace& w, int l, int T, bool is_batched_decode) const noexcept {
        if (ref_f32_mode) return false;
        const auto& lw = model.layers[l];
        const int kv_dim = model.cfg.n_kv * model.cfg.head_dim;
        const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);
        if (!will_use_q8_1_proj(w, lw.wq, T, is_batched_decode)) return false;
        if (!will_use_q8_1_proj(w, lw.wgate, T, is_batched_decode)) return false;
        if (kv_stacked) return will_use_q8_1_proj(w, lw.wkv, T, is_batched_decode);
        return will_use_q8_1_proj(w, lw.wk, T, is_batched_decode) &&
               will_use_q8_1_proj(w, lw.wv, T, is_batched_decode);
    }

    bool layer_ffn_all_q8_1(const DeviceWorkspace& w, int l, int T, bool is_batched_decode) const noexcept {
        if (ref_f32_mode) return false;
        const auto& lw = model.layers[l];
        if (lw.host_ffn.active()) return false;
        return will_use_q8_1_proj(w, lw.wffn_gate, T, is_batched_decode) &&
               will_use_q8_1_proj(w, lw.wffn_up, T, is_batched_decode);
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        if (use_win_poll_wait || use_small_copy) {
            const cudaError_t q = cudaEventQuery(ws[h_emb_busy_dev].ev_emb_h2d.get());
            if (q == cudaSuccess) { h_emb_busy = false; return; }
            if (q != cudaErrorNotReady) GLIMMER_CUDA_CHECK(q);
        }
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        h_emb_busy = false;
    }

    void wait_h_tok() {
        if (!h_tok_busy) return;
        if (use_win_poll_wait || use_small_copy) {
            const cudaError_t q = cudaEventQuery(ws[0].ev_tok_h2d.get());
            if (q == cudaSuccess) { h_tok_busy = false; return; }
            if (q != cudaErrorNotReady) GLIMMER_CUDA_CHECK(q);
        }
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_tok_h2d.get()));
        h_tok_busy = false;
    }

    void wait_h_df_tap() {
        if (!h_df_tap_busy) return;
        if (use_win_poll_wait || use_small_copy) {
            const cudaError_t q = cudaEventQuery(ws[model.draft_device].ev_df_tap_h2d.get());
            if (q == cudaSuccess) { h_df_tap_busy = false; return; }
            if (q != cudaErrorNotReady) GLIMMER_CUDA_CHECK(q);
        }
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[model.draft_device].ev_df_tap_h2d.get()));
        h_df_tap_busy = false;
    }

    // Drain active GPU streams and clear async H2D busy flags when unwinding on exception so
    // pinned staging buffers and host/device state remain consistent for subsequent requests.
    struct StreamDrainOnUnwind {
        Impl* self = nullptr;
        int uncaught0 = 0;
        explicit StreamDrainOnUnwind(Impl* s) noexcept
            : self(s), uncaught0(std::uncaught_exceptions()) {}
        ~StreamDrainOnUnwind() noexcept {
            if (!self || std::uncaught_exceptions() <= uncaught0) return;
            for (int d = 0; d < self->model.num_gpus; ++d) {
                (void)cudaSetDevice(d);
                if (self->ws[d].stream) (void)cudaStreamSynchronize(self->ws[d].stream);
                if (self->ws[d].ram_kv_stream) (void)cudaStreamSynchronize(self->ws[d].ram_kv_stream);
            }
            self->h_tok_busy = false;
            self->h_emb_busy = false;
            self->h_df_tap_busy = false;
            self->ram_kv_stage_busy[0] = false;
            self->ram_kv_stage_busy[1] = false;
            (void)cudaGetLastError();
        }
    };

    static uint32_t atomic_load_u32_acq(uint32_t* p) noexcept {
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
        static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);
        return std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire);
#else
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
    }

    static void atomic_store_u32_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
        static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);
        std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release);
#else
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
    }

    static bool stream_is_capturing(cudaStream_t stream) noexcept {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) {
            return cap != cudaStreamCaptureStatusNone;
        }
        (void)cudaGetLastError();
        return false;
    }

    bool can_small_copy() const noexcept {
        return use_small_copy && model.num_gpus == 1 && can_map_host_mem;
    }

    bool can_poll_wait() const noexcept {
        return use_win_poll_wait && model.num_gpus == 1 && h_poll_fence.dev_ptr() != nullptr;
    }

    uint32_t next_poll_fence_val() noexcept {
        if (++poll_fence_seq == 0u) poll_fence_seq = 1u;
        return poll_fence_seq;
    }

    void poll_fence_wait(cudaStream_t stream, uint32_t target) {
        uint32_t* fp = h_poll_fence.get();
        auto fallback_sync_verify = [&]() {
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint32_t got = atomic_load_u32_acq(fp);
            if (got != target) {
                throw std::runtime_error(
                    "poll_fence_wait: fence mismatch after stream sync (got=" +
                    std::to_string(got) + " expected=" + std::to_string(target) + ")");
            }
        };
        // Flush WDDM/ROCclr user-mode command buffer immediately.
        const cudaError_t q0 = cudaStreamQuery(stream);
        if (q0 == cudaSuccess) {
            if (atomic_load_u32_acq(fp) == target) return;
            fallback_sync_verify();
            return;
        }
        if (q0 != cudaErrorNotReady) {
            GLIMMER_CUDA_CHECK(q0);
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0u;
        while (atomic_load_u32_acq(fp) != target) {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
            if ((++spins & 131071u) == 0u) {
                const cudaError_t q = cudaStreamQuery(stream);
                if (q == cudaSuccess) {
                    if (atomic_load_u32_acq(fp) == target) return;
                    fallback_sync_verify();
                    return;
                }
                if (q != cudaErrorNotReady) {
                    GLIMMER_CUDA_CHECK(q);
                }
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(100)) {
                    // Long-running work (e.g. >100 ms prefill): stop spinning CPU, block cleanly and verify fence.
                    fallback_sync_verify();
                    return;
                }
            }
        }
    }

    void wait_stream_fast(cudaStream_t stream) {
        if (can_poll_wait() && !stream_is_capturing(stream)) {
            const uint32_t target = next_poll_fence_val();
            kernels::k_signal_fence<<<1, 1, 0, stream>>>(
                static_cast<uint32_t*>(h_poll_fence.dev_ptr()), target);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            poll_fence_wait(stream, target);
        } else {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    void small_copy_h2d_async(cudaStream_t stream,
                              kernels::SmallCopyOp op0,
                              kernels::SmallCopyOp op1 = {},
                              kernels::SmallCopyOp op2 = {},
                              kernels::SmallCopyOp op3 = {},
                              int n_ops = 1) {
        std::atomic_thread_fence(std::memory_order_release);
        kernels::launch_small_copy_4(op0, op1, op2, op3, n_ops, nullptr, 0u, /*flush_sys=*/false, stream);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
    }

    void small_copy_d2h_async(cudaStream_t stream,
                              kernels::SmallCopyOp op0,
                              kernels::SmallCopyOp op1 = {},
                              kernels::SmallCopyOp op2 = {},
                              kernels::SmallCopyOp op3 = {},
                              int n_ops = 1) {
        kernels::launch_small_copy_4(op0, op1, op2, op3, n_ops, nullptr, 0u, /*flush_sys=*/true, stream);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
    }

    void small_copy_sync(cudaStream_t stream,
                         kernels::SmallCopyOp op0,
                         kernels::SmallCopyOp op1 = {},
                         kernels::SmallCopyOp op2 = {},
                         kernels::SmallCopyOp op3 = {},
                         int n_ops = 1) {
        if (can_poll_wait() && !stream_is_capturing(stream)) {
            const uint32_t target = next_poll_fence_val();
            kernels::launch_small_copy_4(
                op0, op1, op2, op3, n_ops,
                static_cast<uint32_t*>(h_poll_fence.dev_ptr()), target, /*flush_sys=*/true, stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            poll_fence_wait(stream, target);
        } else {
            kernels::launch_small_copy_4(op0, op1, op2, op3, n_ops, nullptr, 0u, /*flush_sys=*/true, stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    int active_target_swa_ring_cap() const noexcept {
        return paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
    }

    void note_target_kv_write(int pos0, int T) {
        const int cap = active_target_swa_ring_cap();
        if (cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, uint8_t& state, Fn&& body,
                              cudaGraph_t* out_raw_graph = nullptr,
                              bool warmup_first = false) {
        if (ref_f32_mode || prof_ops_active) return false;
        if (state == 0 && warmup_first) {
            // Run 1 eager pass first so cuBLASLt heuristic caches & lazy modules initialize outside capture.
            state = 1;
            body();
            return true;
        }
        if (state < 2) {
            state = 2;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    if (inst_err != cudaSuccess) {
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d instantiate failed err=%d\n", dev, int(inst_err));
                        }
                        cudaGetLastError();
                        cudaGraphDestroy(g);
                        exec = nullptr;
                    } else if (exec) {
                        // On Windows WDDM HIP, hipGraphUpload may return hipErrorNotSupported;
                        // hipGraphLaunch uploads lazily on first launch, so NEVER destroy exec if upload fails!
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                        }
                        if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                            std::fprintf(stderr, "[glimmer][graph] dev=%d CAPTURED ok (upload=%d)\n", dev, int(up_err));
                        }
                        if (out_raw_graph != nullptr) {
                            if (*out_raw_graph) cudaGraphDestroy(*out_raw_graph);
                            *out_raw_graph = g;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    } else {
                        cudaGraphDestroy(g);
                    }
                } else {
                    const auto end_err = cudaGetLastError();
                    if (std::getenv("GLIMMER_GRAPH_DEBUG")) {
                        std::fprintf(stderr, "[glimmer][graph] dev=%d endCapture failed err=%d\n", dev, int(end_err));
                    }
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    explicit Impl(const GlimmerEngineOptions& opts)
        : options(opts),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          use_kv_split(std::getenv("GLIMMER_KV_SPLIT") == nullptr ||
                       std::atoi(std::getenv("GLIMMER_KV_SPLIT")) != 0),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          use_fast_exp2(opts.fast_exp2 ||
                        (std::getenv("GLIMMER_FAST_EXP2") != nullptr &&
                         std::atoi(std::getenv("GLIMMER_FAST_EXP2")) != 0)),
          disable_tc16(opts.disable_tc16 ||
                       (std::getenv("GLIMMER_NO_TC16") != nullptr &&
                        std::atoi(std::getenv("GLIMMER_NO_TC16")) != 0)),
          use_batch_sync_consolidate(std::getenv("GLIMMER_BATCH_SYNC_CONSOLIDATE") != nullptr &&
                                     std::atoi(std::getenv("GLIMMER_BATCH_SYNC_CONSOLIDATE")) != 0),
          use_gpu_sample(std::getenv("GLIMMER_GPU_SAMPLE") != nullptr &&
                         std::atoi(std::getenv("GLIMMER_GPU_SAMPLE")) != 0),
          attn_wmma_split_mode(std::getenv("GLIMMER_ATTN_WMMA_SPLIT") != nullptr
                                   ? std::atoi(std::getenv("GLIMMER_ATTN_WMMA_SPLIT"))
                                   : 0),
          suffix_min_dflash((std::getenv("GLIMMER_SUFFIX_MIN_DFLASH") != nullptr &&
                             std::atoi(std::getenv("GLIMMER_SUFFIX_MIN_DFLASH")) > 0)
                                ? std::atoi(std::getenv("GLIMMER_SUFFIX_MIN_DFLASH"))
                                : 4),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 7 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          prof_ops(opts.profile_ops ||
                   (std::getenv("GLIMMER_PROFILE_OPS") != nullptr &&
                    std::atoi(std::getenv("GLIMMER_PROFILE_OPS")) != 0)),
          prof_rounds(opts.profile_rounds || (std::getenv("GLIMMER_PROFILE") != nullptr)) {

        if (opts.gpus != 1 && opts.gpus != 2) {
            throw std::runtime_error("strata-glimmer supports --gpus 1 or 2");
        }
        if (parallel_slots > 1 && opts.gpus > 1) {
            throw std::runtime_error("Multi-request continuous batching (--parallel > 1) requires --gpus 1");
        }
        // Match T=1 and T=16 Global KV split count (32) on <= 32K contexts for tighter greedy parity.
        kv_splits_t1 = (max_ctx <= 32768) ? 32 : 64;
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T1"); e && *e) {
            kv_splits_t1 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_T16"); e && *e) {
            kv_splits_t16 = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
            kv_splits_t16_explicit = true;
        }
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_SWA"); e && *e) {
            kv_splits_swa = std::max(1, std::min(DeviceWorkspace::kMaxKvSplits, std::atoi(e)));
            kv_splits_swa_explicit = true;
        }
        if (const char* e = std::getenv("GLIMMER_SPEC_MODE");
            e && (std::strcmp(e, "ze") == 0 || std::strcmp(e, "ZE") == 0)) {
            use_ze_spec = true;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_STOCHASTIC"); e && *e) {
            dflash_stochastic = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TEMP_SCALE"); e && *e) {
            const float sc = static_cast<float>(std::atof(e));
            if (std::isfinite(sc) && sc > 0.05f && sc <= 10.0f) dflash_temp_scale = sc;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_ONLINE_CAL"); e && *e) {
            dflash_online_cal = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE"); e && *e) {
            use_dflash_tree = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_GRAFT"); e && *e) {
            use_dflash_graft = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_MAX_SIB"); e && *e) {
            dflash_tree_max_sib = std::clamp(std::atoi(e), 0, kernels::kTreeMaxSibs);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_TEMP"); e && *e) {
            const float tv = static_cast<float>(std::atof(e));
            if (std::isfinite(tv) && tv >= 0.05f && tv <= 10.0f) dflash_tree_temp_inv = 1.0f / tv;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_TAU"); e && *e) {
            const float tv = static_cast<float>(std::atof(e));
            if (std::isfinite(tv) && tv >= 0.05f && tv <= 10.0f) dflash_tree_temp_inv = 1.0f / tv;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_BETA0"); e && *e) {
            const float bv = static_cast<float>(std::atof(e));
            if (std::isfinite(bv) && bv >= 0.0f && bv <= 4.0f) dflash_tree_beta0 = bv;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_BETA_DEEP"); e && *e) {
            const float bv = static_cast<float>(std::atof(e));
            if (std::isfinite(bv) && bv >= 0.0f && bv <= 4.0f) dflash_tree_beta_deep = bv;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_ALPHA"); e && *e) {
            const float av = static_cast<float>(std::atof(e));
            if (std::isfinite(av) && av >= 0.05f && av <= 0.95f) dflash_tree_alpha = av;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_ADAPT"); e && *e) {
            dflash_tree_adapt = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_SHARP"); e && *e) {
            const float sv = static_cast<float>(std::atof(e));
            if (std::isfinite(sv) && sv >= 0.15f && sv <= 2.0f) dflash_tree_sharp = sv;
        }
        if (const char* e = std::getenv("GLIMMER_DFLASH_TREE_BATCH1"); e && *e) {
            use_dflash_tree_batch1 = (std::atoi(e) != 0);
        }
        solo_online_cal.reset(dflash_temp_scale);
        if (const char* e = std::getenv("GLIMMER_VERIFY_SPLIT"); e && *e) {
            verify_split_top64 = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_SOLO_ZERO_SYNC"); e && *e) {
            solo_zero_sync = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_BATCH_ZERO_SYNC"); e && *e) {
            batch_zero_sync = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_WIN_POLL_WAIT"); e && *e) {
            use_win_poll_wait = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_SMALL_COPY"); e && *e) {
            use_small_copy = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_ATTN_SPLIT_W16"); e && *e) {
            attn_split_w16 = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_KV_SPLITS_ALIGN"); e && *e) {
            kv_splits_align = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_FUSE_LM_TOPK"); e && *e) {
            fuse_lm_topk = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_TC16_BM"); e && *e) {
            const int v = std::atoi(e);
            if (v == 16 || v == 32 || v == 64) tc16_bm_mode = v;
        }
        if (const char* e = std::getenv("GLIMMER_PAGED_WMMA_SPLIT"); e && *e) {
            paged_wmma_split_mode = std::clamp(std::atoi(e), 0, 2);
        }
        if (const char* e = std::getenv("GLIMMER_BATCH_DRAFT"); e && *e) {
            if (std::strcmp(e, "suffix") == 0 || std::strcmp(e, "SUFFIX") == 0) batch_draft_mode = 1;
            else if (std::strcmp(e, "dflash") == 0 || std::strcmp(e, "DFLASH") == 0) batch_draft_mode = 2;
            else batch_draft_mode = std::clamp(std::atoi(e), 0, 2);
        }
        if (const char* e = std::getenv("GLIMMER_BATCH_SPEC_MAX_T"); e && *e) {
            const int v = std::atoi(e);
            if (v == 16 || v == 32) batch_spec_max_t = v;
        }
        if (const char* e = std::getenv("GLIMMER_BATCH_DFLASH_K"); e && *e) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 15) batch_dflash_k_override = v;
        }
        if (const char* e = std::getenv("GLIMMER_BATCH_DF_M"); e && *e) {
            const int v = std::atoi(e);
            if (v >= 2 && v <= 16) batch_df_m_override = (v + 1) & ~1;
        }
        if (const char* e = std::getenv("GLIMMER_RADIX_REUSE"); e && *e) {
            radix_reuse_enabled = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_SWA_SNAPSHOTS"); e && *e) {
            max_swa_snapshots = std::clamp(std::atoi(e), 0, 128);
        }
        if (const char* e = std::getenv("GLIMMER_EVICT_HYSTERESIS"); e && *e) {
            evict_hysteresis = static_cast<uint64_t>(std::max(0, std::atoi(e)));
        }
        if (const char* e = std::getenv("GLIMMER_SWA_SNAPSHOT_STRIDE"); e && *e) {
            snapshot_stride = std::max(0, std::atoi(e));
        }
        if (const char* e = std::getenv("GLIMMER_SNAPSHOT_PROTECT_HOT"); e && *e) {
            snapshot_protect_hot = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_SWA_CHECKPOINT"); e && *e) {
            swa_checkpoint_enabled = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_RAM_KV_MIB"); e && *e) {
            ram_kv_mib_env = std::max(0, std::atoi(e));
        }
        if (const char* e = std::getenv("GLIMMER_RAM_KV_STAGE_MIB"); e && *e) {
            ram_kv_stage_mib_env = std::clamp(std::atoi(e), 0, 64);
        }
        if (const char* e = std::getenv("GLIMMER_RAM_KV_ASYNC"); e && *e) {
            ram_kv_async_env = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_TILE_REPACK"); e && *e) {
            tile_repack_enabled = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("GLIMMER_TEST_EVICT_REPACK_MIB"); e && *e) {
            test_evict_repack_mib = std::max(0, std::atoi(e));
        }
        if (const char* e = std::getenv("GLIMMER_TEST_EVICT_REPACK_COUNT"); e && *e) {
            test_evict_repack_count = std::max(0, std::atoi(e));
        }
        spec_trace_path = opts.spec_trace_path;
        if (spec_trace_path.empty()) {
            if (const char* e = std::getenv("GLIMMER_DUMP_SPEC_TRACE"); e && *e) {
                spec_trace_path = e;
            }
        }
        if (const char* e = std::getenv("GLIMMER_PROFILE_T"); e && *e) {
            prof_op_t_override = std::atoi(e);
        }
        if (const char* e = std::getenv("GLIMMER_PROFILE_PREFILL"); e && *e) {
            prof_prefill = (std::atoi(e) != 0);
            if (prof_prefill) prof_ops = true;
        }
        if (ref_f32_mode) {
            std::fprintf(stderr, "[glimmer] GLIMMER_REF_F32=1 active: exact FP32 dequant + FP32 GEMM + FP32 scalar attention\n");
        }

        // 1. Probe CUDA devices & Host RAM for whole-PC placement planning.
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " CUDA device(s) available");
        }

        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;

        for (int d = 0; d < opts.gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            size_t free_b = 0, total_b = 0;
            GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const bool is_uma_dev = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            if (d == 0) {
                preq.sm_major = prop.major;
                preq.sm_minor = prop.minor;
                preq.sm_count = prop.multiProcessorCount;
                preq.is_uma = is_uma_dev;
                preq.arch_override = classify_hip_arch(prop.gcnArchName, is_uma_dev);
            }
            const uint64_t res_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), is_uma_dev, preq.is_windows);
            const uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + res_b);
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        const GlimmerPlacementPlan plan = plan_glimmer_placement(preq);

        // 2. Resolve final runtime options (honoring explicit user overrides over Auto).
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        if (opts.swa_kv_mode != KvMode::Auto) {
            swa_kv_mode = opts.swa_kv_mode;
        } else {
            // Honor planner auto SWA KV format (Q8_0 automatically at C >= 32 or high-C VRAM pressure).
            swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        }
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        // Prefill chunk size (honor planner dynamic chunk 256/1024/2048/4096; always >= 64 for C64).
        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 4096);
        } else if (const char* e = std::getenv("GLIMMER_PREFILL_CHUNK"); e && *e) {
            kMaxChunk = std::clamp(std::atoi(e), 64, 8192);
        } else {
            const int min_auto_chunk = (parallel_slots > 1 && parallel_slots < 16) ? 256 : 64;
            kMaxChunk = std::clamp(plan.prefill_chunk, min_auto_chunk, 4096);
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));

        // Suffix Lookahead policy (default ON standalone & chained unless explicitly disabled).
        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            const char* es = std::getenv("GLIMMER_SUFFIX");
            use_suffix = (es == nullptr || std::atoi(es) != 0);
        }

        use_fp8_prefill = false;
        use_nvfp4_prefill = false;

        // Host-RAM DFlash-2 selector & CPU FFN load options.
        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            for (int l = 0; l < kGlimmerLayers; ++l) load_opts.cpu_ffn_groups[l] = g;
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }

        const int split_override = (opts.split_layer > 0)
                                       ? opts.split_layer
                                       : ((opts.gpus == 2) ? plan.split_layer : 0);

        // 3. Load optional CPU vision encoder & image caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            const char* vs_env = std::getenv("GLIMMER_VISION_STREAM");
            const bool vision_stream_opt = (vs_env != nullptr && std::atoi(vs_env) != 0);
            const bool vision_gpu = (plan.vision_mode == GlimmerVisionMode::GpuLazy) ||
                                    (opts.vision_mode == VisionDeviceMode::Auto && vision_stream_opt);
            vision->set_use_gpu(vision_gpu);
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on %s: %s (image_size=%d, proj_dim=%d)\n",
                         vision_gpu ? "GPU (zero-BLAS BF16 HIP, CPU fallback)" : "CPU/RAM (0 VRAM)",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }

        // 4. Load target (+ optional DFlash-2 draft) weights with placement options.
        // Direct-on-load lossless IQ* -> RP_Q* repacking through ONE reusable GPU staging buffer:
        // avoids 222 post-load hipMalloc+hipFree cycles (~5-6 GiB WDDM suballocator heap retention!).
        void* d_direct_stage[2] = {nullptr, nullptr};
        size_t d_direct_stage_cap[2] = {0, 0};
        int direct_repack_count = 0;
        size_t direct_repack_delta_total = 0;
        int direct_tile_count = 0;
        int64_t direct_tile_delta_signed = 0;
        struct DirectRepackRec {
            void* d_ptr = nullptr;
            std::string name;
            int device = 0;
            int orig_qtype = 0;
            int repacked_qtype = 0;
            size_t orig_bytes = 0;
            size_t repacked_bytes = 0;
        };
        std::vector<DirectRepackRec> direct_repack_recs;
        const double direct_repack_t0 = now_sec();
        struct DirectStageCleanup {
            void** ptrs;
            ~DirectStageCleanup() {
                for (int d = 0; d < 2; ++d) {
                    if (ptrs[d]) {
                        (void)cudaSetDevice(d);
                        (void)cudaFree(ptrs[d]);
                        ptrs[d] = nullptr;
                    }
                }
                (void)cudaSetDevice(0);
            }
        } direct_stage_cleanup{d_direct_stage};

        const char* env_iq_off = std::getenv("GLIMMER_IQ_REPACK");
        const bool iq_repack_off = (env_iq_off && env_iq_off[0] == '0');
        const bool want_direct_repack = !ref_f32_mode && !iq_repack_off && !preq.is_uma && opts.gpus == 1;
        const bool want_direct_tile =
            !ref_f32_mode && tile_repack_enabled && !preq.is_uma && opts.gpus == 1 && hip_wmma::device_has_wmma(0);
        size_t direct_repack_budget = 0;
        if (want_direct_repack || want_direct_tile) {
            size_t free0 = 0, tot0 = 0;
            if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free0, &tot0) == cudaSuccess) {
                const size_t global_row_b = kv_row_bytes_for_mode(global_kv_mode, 2, 128);
                const int64_t ctx_pages = (max_ctx + 63) / 64;
                const uint64_t kv_min_b = static_cast<uint64_t>(13) * 2ull * 64ull *
                                          static_cast<uint64_t>(global_row_b) * static_cast<uint64_t>(ctx_pages);
                const uint64_t base_need =
                    preq.total_active_bytes + preq.draft_bytes +
                    (load_opts.host_selector ? 0ull : preq.selector_bytes) +
                    kv_min_b + (1152ull << 20);  // workspaces + SWA + DFlash KV + staging headroom
                if (free0 > base_need) {
                    direct_repack_budget = free0 - static_cast<size_t>(base_need);
                }
            }
        }
        if (want_direct_tile || (want_direct_repack && direct_repack_budget >= (64ull << 20))) {
            load_opts.direct_repack_fn = [&](int dev, const std::string& name, int src_qt,
                                             int n_in, int n_out, const uint8_t* raw_data, size_t raw_bytes,
                                             void*& out_d_ptr, int& out_qt, size_t& out_bytes) -> bool {
                if (dev != 0 || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return false;
                auto ensure_stage = [&](size_t bytes_needed) -> bool {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
                    if (bytes_needed > d_direct_stage_cap[dev]) {
                        if (d_direct_stage[dev]) {
                            GLIMMER_CUDA_CHECK(cudaFree(d_direct_stage[dev]));
                            d_direct_stage[dev] = nullptr;
                            d_direct_stage_cap[dev] = 0;
                        }
                        const size_t alloc_cap = std::max(bytes_needed, static_cast<size_t>(96ull << 20));
                        if (cudaMalloc(&d_direct_stage[dev], alloc_cap) != cudaSuccess || !d_direct_stage[dev]) {
                            (void)cudaGetLastError();
                            return false;
                        }
                        d_direct_stage_cap[dev] = alloc_cap;
                    }
                    return true;
                };

                // Phase 2: 1-pass direct load -> RP_T16_* (54..61) for target + draft matrices (excl. output/token_embd).
                if (want_direct_tile && (n_out & 15) == 0 &&
                    name != "output.weight" && name != "token_embd.weight") {
                    const int dst_t16 = glimmer_tile_repack_target_qtype(src_qt);
                    if (dst_t16 != 0 && !(iq_repack_off && glimmer_repack_target_qtype(src_qt) != 0)) {
                        const size_t new_b = glimmer_t16_bytes(dst_t16, n_in, n_out);
                        if (new_b > 0u) {
                            const size_t delta_b = (new_b > raw_bytes) ? (new_b - raw_bytes) : 0u;
                            if (delta_b == 0u || delta_b <= direct_repack_budget) {
                                if (!ensure_stage(raw_bytes)) return false;
                                void* dst_ptr = nullptr;
                                if (cudaMalloc(&dst_ptr, new_b) != cudaSuccess || !dst_ptr) {
                                    (void)cudaGetLastError();
                                    return false;
                                }
                                GLIMMER_CUDA_CHECK(cudaMemcpy(d_direct_stage[dev], raw_data, raw_bytes, cudaMemcpyHostToDevice));
                                if (!glimmer_repack_t16_gpu(src_qt, d_direct_stage[dev], dst_t16, dst_ptr, n_in, n_out, nullptr)) {
                                    (void)cudaGetLastError();
                                    (void)cudaFree(dst_ptr);
                                    return false;
                                }
                                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                                direct_repack_budget = (direct_repack_budget >= delta_b) ? (direct_repack_budget - delta_b) : 0u;
                                direct_tile_delta_signed += static_cast<int64_t>(new_b) - static_cast<int64_t>(raw_bytes);
                                ++direct_tile_count;
                                if (new_b > raw_bytes) {
                                    direct_repack_recs.push_back(DirectRepackRec{
                                        dst_ptr, name, dev, src_qt, dst_t16, raw_bytes, new_b});
                                }
                                out_d_ptr = dst_ptr;
                                out_qt = dst_t16;
                                out_bytes = new_b;
                                return true;
                            }
                        }
                    }
                }

                if (!want_direct_repack) return false;
                const int dst_qt = glimmer_repack_target_qtype(src_qt);
                if (dst_qt == 0) return false;
                const size_t rb = glimmer_repack_row_bytes(dst_qt, n_in);
                if (rb == 0) return false;
                const size_t new_b = rb * static_cast<size_t>(n_out);
                const size_t delta_b = (new_b > raw_bytes) ? (new_b - raw_bytes) : 0u;
                if (delta_b > direct_repack_budget) return false;

                if (!ensure_stage(raw_bytes)) return false;
                void* dst_ptr = nullptr;
                if (cudaMalloc(&dst_ptr, new_b) != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    return false;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(d_direct_stage[dev], raw_data, raw_bytes, cudaMemcpyHostToDevice));
                if (!glimmer_repack_iq_gpu(src_qt, d_direct_stage[dev], dst_qt, dst_ptr, n_in, n_out, nullptr)) {
                    (void)cudaGetLastError();
                    (void)cudaFree(dst_ptr);
                    return false;
                }
                GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                direct_repack_budget = (direct_repack_budget >= delta_b) ? (direct_repack_budget - delta_b) : 0u;
                direct_repack_delta_total += delta_b;
                ++direct_repack_count;
                if (new_b > raw_bytes) {
                    direct_repack_recs.push_back(DirectRepackRec{
                        dst_ptr, name, dev, src_qt, dst_qt, raw_bytes, new_b});
                }
                out_d_ptr = dst_ptr;
                out_qt = dst_qt;
                out_bytes = new_b;
                return true;
            };
        }

        model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);
        target_gguf_path = opts.target_gguf;
        // Register positive-growth direct-loaded target repacks in repacked_entries so elastic KV / WDDM
        // eviction can reclaim their expansion cleanly (excludes draft, output/embd, stacked wkv, and <=0-delta mats).
        size_t direct_evictable_bytes = 0u;
        int direct_evictable_count = 0;
        if (!direct_repack_recs.empty()) {
            std::unordered_map<const void*, size_t> rec_by_ptr;
            rec_by_ptr.reserve(direct_repack_recs.size() * 2u);
            for (size_t i = 0; i < direct_repack_recs.size(); ++i) {
                rec_by_ptr[direct_repack_recs[i].d_ptr] = i;
            }
            auto reg_direct = [&](GpuMatrix& m, int cat_prio) {
                if (!m.d_ptr || !m.owns_mem) return;
                const auto it = rec_by_ptr.find(m.d_ptr);
                if (it == rec_by_ptr.end()) return;
                const auto& r = direct_repack_recs[it->second];
                if (m.device != r.device || m.qtype != r.repacked_qtype ||
                    m.bytes != r.repacked_bytes || r.repacked_bytes <= r.orig_bytes) {
                    return;
                }
                repacked_entries.push_back(RepackEntry{
                    &m, r.name, r.device, r.orig_qtype, r.repacked_qtype,
                    r.orig_bytes, r.repacked_bytes, cat_prio + iq_repack_qtype_prio(r.orig_qtype)});
                direct_evictable_bytes += (r.repacked_bytes - r.orig_bytes);
                ++direct_evictable_count;
            };
            for (int l = 0; l < model.cfg.n_layers; ++l) {
                auto& lw = model.layers[static_cast<size_t>(l)];
                if (!lw.host_ffn.active()) {
                    reg_direct(lw.wffn_gate, 1000);
                    reg_direct(lw.wffn_up,   1000);
                    reg_direct(lw.wffn_down, 1000);
                }
                reg_direct(lw.wq,    200);
                reg_direct(lw.wgate, 200);
                reg_direct(lw.wo,    200);
                if (!lw.wkv.d_ptr) {
                    reg_direct(lw.wk, 200);
                    reg_direct(lw.wv, 200);
                }
            }
            std::stable_sort(repacked_entries.begin(), repacked_entries.end(),
                             [](const RepackEntry& a, const RepackEntry& b) {
                                 return a.priority > b.priority;
                             });
        }
        // Free the single reusable staging buffer immediately so KV pool sees full free VRAM.
        for (int d = 0; d < 2; ++d) {
            if (d_direct_stage[d]) {
                (void)cudaSetDevice(d);
                (void)cudaFree(d_direct_stage[d]);
                d_direct_stage[d] = nullptr;
                d_direct_stage_cap[d] = 0;
            }
        }
        (void)cudaSetDevice(0);
        if (direct_tile_count > 0 || direct_repack_count > 0) {
            size_t f_now = 0, t_now = 0;
            (void)cudaMemGetInfo(&f_now, &t_now);
            if (direct_tile_count > 0) {
                std::fprintf(stderr,
                             "[glimmer] direct_tile_repack: repacked=%d mats (%+.2fGiB vs raw, evictable=%d/%.2fGiB, %.3fs, 0 hipFree churn, free=%.2fGiB)\n",
                             direct_tile_count,
                             static_cast<double>(direct_tile_delta_signed) / (1024.0 * 1024.0 * 1024.0),
                             direct_evictable_count,
                             static_cast<double>(direct_evictable_bytes) / (1024.0 * 1024.0 * 1024.0),
                             now_sec() - direct_repack_t0,
                             static_cast<double>(f_now) / (1024.0 * 1024.0 * 1024.0));
            }
            if (direct_repack_count > 0) {
                std::fprintf(stderr,
                             "[glimmer] direct_iq_repack: repacked=%d mats (+%.2fGiB, evictable=%d/%.2fGiB, %.3fs, 0 hipFree churn, free=%.2fGiB)\n",
                             direct_repack_count,
                             static_cast<double>(direct_repack_delta_total) / (1024.0 * 1024.0 * 1024.0),
                             direct_evictable_count,
                             static_cast<double>(direct_evictable_bytes) / (1024.0 * 1024.0 * 1024.0),
                             now_sec() - direct_repack_t0,
                             static_cast<double>(f_now) / (1024.0 * 1024.0 * 1024.0));
            }
        }

        // 5. Validate loaded model dimensions & contracts.
        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.qtype >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.qtype), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }

        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0 || dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer invalid draft sliding_window or target_layers");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16 ||
                dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer invalid draft selector/mask parameters");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
            if (model.df_sel_pred.qtype != 30 || model.df_sel_succ.qtype != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (qtype=30) draft selector tables");
            }
            if (model.selector_on_host) {
                if (!model.h_sel_pred || !model.h_sel_succ) {
                    throw std::runtime_error("strata-glimmer host_selector active but pinned selector tables null");
                }
                host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                h_df_cands.alloc(32u * 16u);
                h_df_cand_cnt.alloc(32u);
                h_df_gate.alloc(32u * static_cast<size_t>(dc.selector_rank));
                h_df_ids_sel.alloc(static_cast<size_t>(kMaxDraft));
                h_df_cand_q_sel.alloc(32u * 16u);
            } else {
                // Phase G3.3B: small pinned buffer (4 KiB) for optional T=1.0 confidence-weighted draft allocation.
                h_df_cands.alloc(32u * 16u);
            }
        }

        // 6. Inspect CPU FFN splits & spin up HostFfnPool if any layer is split.
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[2] = {0, 0};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr,
                         "[glimmer] hybrid CPU+GPU FFN active: %d layers split (%d groups, %.1f MiB RAM, %d CPU workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / (1024.0 * 1024.0), n_workers);
        }

        // 7. Compute compact modulo SWA & draft KV ring capacities (NO power-of-2 4096 rounding!).
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        const bool ample_swa_headroom = (!has_cpu_ffn && kMaxChunk >= 256 && target_sw_win >= 256);
        swa_ckpt_allowed = (parallel_slots == 1 && host_ram.usable_budget_bytes >= 8ull * kGiB);
        const int swa_slack = (ample_swa_headroom && parallel_slots == 1) ? std::max(max_write_t, 2048) : max_write_t;
        compute_compact_ring_caps(max_ctx, target_sw_win, swa_slack,
                                  target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            // Draft KV ring needs sliding_window + 32 (2080) solo, up to +2048 under ample VRAM slack,
            // or +1024 (3072) in batched DFlash-2 so prefix-reusing slots can clone intact 2048-tok DFlash rings.
            const int df_pad = (parallel_slots > 1 && model.num_gpus == 1 && batch_draft_mode >= 2)
                                   ? 1024
                                   : ((ample_swa_headroom && parallel_slots == 1 && draft_sw_win >= 256)
                                          ? std::max(2 * kMaxDraft, std::min(2048, swa_slack))
                                          : (2 * kMaxDraft));
            compute_compact_ring_caps(max_ctx, draft_sw_win, df_pad,
                                      draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        // Classify global vs SWA layers.
        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) {
                global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
            }
        }

        paged_batch_active = (parallel_slots > 1 && model.num_gpus == 1);
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            int default_bchunk = (parallel_slots >= 16) ? 64 : 256;
            if (parallel_slots <= 4 && kMaxChunk >= 1024 && swa_kv_mode != KvMode::Fp16) {
                default_bchunk = 1024;
            } else if (parallel_slots <= 4 && kMaxChunk >= 512) {
                default_bchunk = 512;
            }
            if (const char* e = std::getenv("GLIMMER_BATCH_PREFILL_CHUNK"); e && *e) {
                default_bchunk = std::clamp(std::atoi(e), 64, kMaxChunk);
            }
            batch_prefill_chunk = std::min(kMaxChunk, default_bchunk);
            const int batch_swa_slack = (ample_swa_headroom && parallel_slots <= 4)
                                            ? std::max(batch_prefill_chunk, 2048)
                                            : batch_prefill_chunk;
            batch_swa_cap = (target_sw_win > 0 && target_sw_win + batch_swa_slack < max_ctx)
                                ? (target_sw_win + batch_swa_slack)
                                : max_ctx;
            max_pages_per_slot = (max_ctx + 63) / 64;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) throw std::runtime_error("strata-glimmer max_k overflow");
        max_k = (max_k + 31) & ~31;

        // 8. Dual-GPU peer access & events.
        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            ev_tap[0].create(0, cudaEventDisableTiming);
            ev_tap[1].create(1, cudaEventDisableTiming);
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            ev_stage_h2d[0].create(0, cudaEventDisableTiming);
            ev_stage_h2d[1].create(1, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_stage_res.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        }

        // 9. Allocate per-device workspaces, 32 MiB double-buffered tile unpack pool, and KV caches.
        const int tail_dev = model.num_gpus - 1;
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        max_logit_rows = std::max({solo_logit_cap, paged_batch_active ? batch_bucket(parallel_slots) : 0,
                                   paged_batch_active ? batch_spec_max_t : 0});
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            w.sm_major = prop.major;
            w.sm_minor = prop.minor;
            w.sm_count = prop.multiProcessorCount;
            w.has_wmma = hip_compat::gcn_has_wmma(prop.gcnArchName);
            const bool is_uma_w = (prop.integrated != 0) || hip_compat::gcn_is_rdna35(prop.gcnArchName);
            w.arch_class = classify_hip_arch(prop.gcnArchName, is_uma_w);
            w.is_uma = is_uma_w;
            w.is_uma = (prop.integrated != 0);
            const bool is_linux_rdna2 =
#if defined(__linux__)
                (prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0);
#else
                false;
#endif
            const char* fast = std::getenv("GLIMMER_RDNA2_PREFILL");
            const bool rdna2_opt_out = (fast && (std::strcmp(fast, "0") == 0 || std::strcmp(fast, "off") == 0));
            const bool rdna2_opt_in = (fast && std::strcmp(fast, "1") == 0);
            w.rdna2_prefill = (is_linux_rdna2 && !rdna2_opt_out) ||
                              (rdna2_opt_in && prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0);
            if (w.rdna2_prefill && model.df_cfg.enabled && model.num_gpus == 1 && parallel_slots == 1 &&
                model.selector_on_host && (draft_offer_k == 4 || draft_offer_k == 8)) {
                short_host_rows = draft_offer_k;
            }
            const char* taps = std::getenv("GLIMMER_FAST_TAPS");
            const bool taps_opt_out = (taps && (std::strcmp(taps, "0") == 0 || std::strcmp(taps, "off") == 0));
            if (w.rdna2_prefill && !taps_opt_out && model.num_gpus == 1 &&
                model.df_cfg.enabled && model.df_fc.qtype == 12 && model.df_fc.n_in % 256 == 0 &&
                model.df_fc.n_out % 64 == 0) {
                fast_draft_taps = true;
                std::fprintf(stderr, "[glimmer] rdna2 (%s): tiled Q4_K DFlash prefill active\n", prop.gcnArchName);
            }
            if (w.rdna2_prefill) {
                std::fprintf(stderr, "[glimmer] GLIMMER_RDNA2_PREFILL: device %d (%s) uses tiled INT8 prompt projections (default-ON)\n", d, prop.gcnArchName);
                std::fprintf(stderr, "[glimmer] rdna2 (%s): wide DP4A for T<=64 on device %d\n", prop.gcnArchName, d);
            }
            if (short_host_rows) {
                std::fprintf(stderr, "[glimmer] rdna2 (%s): short host draft rows=%d\n", prop.gcnArchName, short_host_rows);
            }

            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            w.ev_tok_h2d.create(d, cudaEventDisableTiming);
            w.ev_df_tap_h2d.create(d, cudaEventDisableTiming);
            // Cleanroom AMD HIP backend uses native Wave32 WMMA + tiled dense GEMMs (0 rocBLAS/hipBLAS/hipBLASLt!).


            // Single-panel tile dequantization pool: 88 MiB default on >= 19 GiB discrete GPUs (fits 3x L3-resident FFN tiles
            // 6912/6912/6144 & 2304/2304/2048, 58.5 MiB fused wq+wkv, and 82.875 MiB single-transfer SWA snapshots inside 96 MiB
            // Infinity Cache while still saving 40 MiB vs 128 MiB ping-pong; override via GLIMMER_PREFILL_TILE_MIB=32..96).
            const size_t hip_default_tile_pool = [&]() -> size_t {
                if (!w.is_uma && prop.totalGlobalMem >= (19ull << 30)) {
                    if (const char* e = std::getenv("GLIMMER_PREFILL_TILE_MIB"); e && *e) {
                        const int mib = std::clamp(std::atoi(e), 32, 96);
                        return static_cast<size_t>(mib) << 20;
                    }
                    return 88ull << 20;
                }
                return 2ull * DeviceWorkspace::kTileDeqPanelBytes;
            }();
            w.tile_deq_pool_bytes = std::max<size_t>(
                hip_default_tile_pool,
                static_cast<size_t>(plan.tile_deq_pool_bytes));
            w.tile_deq_panel_bytes = w.tile_deq_pool_bytes;
            w.tile_deq_buf = w.alloc<uint8_t>(w.tile_deq_pool_bytes);
            w.d_amax_u32   = w.alloc<uint32_t>(1);
            w.d_act_scale  = w.alloc<float>(1);
            if (d == 0) {
                w.d_tok_ids = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
            }

            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            // Lifetime-aliased activation arenas (Arena A: Q/K/V/gate/attn_out & FFN gate/act; Arena B: branch & FFN up)
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.arena_b_bytes = arena_b_floats * sizeof(float);
            w.ffn_u     = arena_b;

            if (model.num_gpus == 2 && d != model.draft_device && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            }

            // Shared activation quant buffer (Q8_1 / FP16 / BF16)
            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const size_t act_scratch = std::max<size_t>(
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(__half));
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            w.q8_1  = shared_act;
            w.x_f16 = reinterpret_cast<__half*>(shared_act);
            const size_t ffn_q8_dim = static_cast<size_t>(std::max(I, model.df_cfg.enabled ? model.df_cfg.n_ff : 0));
            w.ffn_q8_1 = w.alloc<uint8_t>(32u * ((ffn_q8_dim + 31u) / 32u) * 36u);

            // Hybrid CPU+GPU FFN per-device double-buffered copy streams & private d_y_cpu[2]
            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_out_stream, cudaStreamNonBlocking));
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_in_stream, cudaStreamNonBlocking));
                w.ev_x_ready.create(d, cudaEventDisableTiming);
                w.ev_d2h_done.create(d, cudaEventDisableTiming);
                w.ev_h2d_done.create(d, cudaEventDisableTiming);
                for (int s = 0; s < 2; ++s) {
                    w.ev_h2d_slot_done[s].create(d, cudaEventDisableTiming);
                    w.ev_cpu_y_consumed[s].create(d, cudaEventDisableTiming);
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV + TC16 Split-K scratch
            w.splitk_counters = w.alloc<int32_t>(static_cast<size_t>(hip_wmma::detail::kMaxSplitKCounters));
            GLIMMER_CUDA_CHECK(cudaMemset(
                w.splitk_counters, 0,
                static_cast<size_t>(hip_wmma::detail::kMaxSplitKCounters) * sizeof(int32_t)));
            if (use_kv_split && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.n_head) *
                                    static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                w.kv_part_o_floats = n_ml * static_cast<size_t>(cfg.head_dim);
                w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
                // STRATA_GLIMMER_PA_RDNA2=1 (opt-in, gfx103x, FP16 or q8_0 K/V): the one-wave dot2 attention, for prompt chunks and for decode steps
                if (const char* e = std::getenv("STRATA_GLIMMER_PA_RDNA2"); e && std::atoi(e) != 0 && hip_pa::device_ok()) {
                    w.pa_scratch = w.alloc<char>(hip_pa::scratch_bytes(std::max(kMaxChunk, kMaxDraft), cfg.n_kv));
                    std::fprintf(stderr, "[glimmer] STRATA_GLIMMER_PA_RDNA2: device %d uses the RDNA2 dot2 attention (global K/V %s, window K/V %s)\n",
                                 d, kv_mode_name(global_kv_mode), kv_mode_name(swa_kv_mode));
                }
            }

            // Logits, argmax, topk16, and DFlash-2 scratch
            const bool is_tail  = (d == model.num_gpus - 1);
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const bool batched_df = (is_draft && paged_batch_active && batch_draft_mode >= 2);
            const int max_df_batch = batched_df ? std::min(parallel_slots, 8) : 1;
            const int max_df_rows = max_df_batch * kMaxDraft;
            const int max_df_k_tot = batched_df ? 32 : 15;
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            if (is_tail || is_draft) {
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size));
                const size_t topk_elems = std::max<size_t>({
                    static_cast<size_t>(max_df_k_tot) * 16u * 16u,
                    short_host_rows ? size_t(short_host_rows) * 32u * 16u : 15u * 16u * 16u,
                    static_cast<size_t>(max_arg_rows) * 32u,
                    static_cast<size_t>(max_arg_rows) * 8u * 64u});
                w.topk_part = w.alloc<kernels::DraftCand>(topk_elems);
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                w.d_cal_acc  = w.alloc<float>(static_cast<size_t>(max_arg_rows) * kernels::kOnlineCalN);
                if (model.df_cfg.enabled && !is_draft) {
                    w.df_cands  = w.alloc<kernels::DraftCand>(15u * 16u);
                    w.df_cand_q = w.alloc<float>(15u * 16u);
                    w.df_cand_scores = w.alloc<float>(15u * 16u);
                    w.df_ids    = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                    w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                }
            }
            if (is_draft) {
                w.topk_part_cnt = w.alloc<uint8_t>(std::max<size_t>(
                    static_cast<size_t>(max_df_k_tot) * 16u,
                    short_host_rows ? size_t(short_host_rows) * 32u : 15u * 16u));
                const auto& dc = model.df_cfg;
                w.taps_rows = std::max(kMaxChunk, batched_df ? 2 * batch_bucket(parallel_slots) : kMaxChunk);
                w.taps     = w.alloc<float>(static_cast<size_t>(w.taps_rows) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch; // aliases Arena B
                w.df_delta = w.alloc<float>(static_cast<size_t>(max_df_rows) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(max_df_rows) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(max_df_rows) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(max_df_rows) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(static_cast<size_t>(max_df_k_tot) * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<kernels::DraftCand>(static_cast<size_t>(max_df_k_tot) * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(static_cast<size_t>(max_df_k_tot));
                w.df_cand_q = w.alloc<float>(static_cast<size_t>(max_df_k_tot) * 16u);
                w.df_cand_scores = w.alloc<float>(static_cast<size_t>(max_df_k_tot) * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxSoloVerify, max_df_batch * 16)));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(static_cast<size_t>(max_df_batch));
                w.df_sample_state = w.alloc<kernels::DraftSampleState>(static_cast<size_t>(max_df_batch));
                w.df_d_kv_len = w.alloc<int>(1);
                if (model.num_gpus == 1) {
                    w.d_tree_meta = w.alloc<kernels::DflashTreeMeta>(1);
                    w.d_tree_cand_q = w.alloc<float>(static_cast<size_t>(kernels::kTreeMaxNodes) * 16u);
                    w.d_tree_cand_scores = w.alloc<float>(static_cast<size_t>(kernels::kTreeMaxNodes) * 16u);
                    w.d_tree_node_next = w.alloc<int32_t>(static_cast<size_t>(kernels::kTreeMaxNodes));
                    w.d_tree_node_tok = w.alloc<int32_t>(static_cast<size_t>(kernels::kTreeMaxNodes));
                    w.d_tree_verify_out = w.alloc<kernels::DflashTreeVerifyOut>(1);
                    w.d_tree_kv_layers = w.alloc<kernels::TreeKvLayerDesc>(static_cast<size_t>(cfg.n_layers));
                    w.d_df_graft = w.alloc<int32_t>(5);
                    GLIMMER_CUDA_CHECK(cudaMemset(w.d_df_graft, 0, 5u * sizeof(int32_t)));
                }
                w.df_d_min_pos = w.alloc<int>(1);
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_min_pos, 0);
                df_kv_slots_alloc = batched_df ? parallel_slots : 1;
                df_slot_stride_elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                       static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = static_cast<size_t>(df_kv_slots_alloc) * df_slot_stride_elems;
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                }
                if (batched_df) {
                    const size_t df_row_cap = static_cast<size_t>(std::max(128, kMaxChunk));
                    w.d_df_row_slots = w.alloc<int32_t>(df_row_cap);
                    w.d_df_row_pos = w.alloc<int32_t>(df_row_cap);
                    w.d_df_batch_slots = w.alloc<int32_t>(16);
                    w.d_df_batch_kv_len = w.alloc<int32_t>(16);
                    w.d_df_tap_src_rows = w.alloc<int32_t>(64);
                }
            }

            // Allocate KV caches: either Paged Multi-Request pools (parallel_slots > 1) or Solo pools (C1).
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t swa_row_bytes    = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);

            if (paged_batch_active) {
                const uint64_t bytes_per_page_all =
                    static_cast<uint64_t>(std::max(1, n_global_layers)) * 2ull * 64ull *
                    static_cast<uint64_t>(global_row_bytes);
                int n_swa_layers = 0;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) ++n_swa_layers;
                }
                const uint64_t swa_bytes_per_slot =
                    static_cast<uint64_t>(n_swa_layers) * 2ull *
                    static_cast<uint64_t>(batch_swa_cap) * static_cast<uint64_t>(swa_row_bytes);
                // Windows WDDM shared spill guard: cap parallel_slots & paged_pages strictly below
                // dedicated DXGI local VRAM budget so high --parallel/--ctx never spills to shared RAM.
                {
                    size_t pre_free_b = 0, pre_total_b = 0;
                    GLIMMER_CUDA_CHECK(cudaMemGetInfo(&pre_free_b, &pre_total_b));
                    uint64_t wddm_budget = 0, wddm_usage = 0;
                    if (!w.is_uma && hip_compat::query_wddm_local_vram(pre_total_b, wddm_budget, wddm_usage)) {
                        const uint64_t wddm_guard = std::max<uint64_t>(
                            plan.vram_safety_reserve_bytes,
                            std::max<uint64_t>(2048ull << 20, static_cast<uint64_t>(pre_total_b) / 12u));
                        const uint64_t wddm_avail =
                            (wddm_budget > wddm_usage + wddm_guard) ? (wddm_budget - wddm_usage - wddm_guard) : 0ull;
                        const uint64_t min_per_slot = swa_bytes_per_slot + bytes_per_page_all * 4ull;
                        if (min_per_slot > 0 && static_cast<uint64_t>(parallel_slots) * min_per_slot > wddm_avail) {
                            const int capped = std::max(1, static_cast<int>(wddm_avail / min_per_slot));
                            if (capped < parallel_slots) {
                                std::fprintf(stderr,
                                             "[glimmer] WDDM spill guard: capping parallel_slots %d -> %d "
                                             "(dedicated local budget %.2f GiB, usage %.2f GiB, guard %.2f GiB)\n",
                                             parallel_slots, capped,
                                             static_cast<double>(wddm_budget) / (1024.0 * 1024.0 * 1024.0),
                                             static_cast<double>(wddm_usage) / (1024.0 * 1024.0 * 1024.0),
                                             static_cast<double>(wddm_guard) / (1024.0 * 1024.0 * 1024.0));
                                parallel_slots = capped;
                                batch_slots_state.resize(static_cast<size_t>(parallel_slots));
                            }
                        }
                    }
                }
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_row_bytes;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) {
                        w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                        w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    }
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) *
                                                   static_cast<size_t>(max_pages_per_slot));
                GLIMMER_CUDA_CHECK(cudaMemset(
                    w.d_page_tables, 0xFF,
                    static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
                w.d_slot_ids         = w.alloc<int32_t>(64);
                w.d_slot_pos         = w.alloc<int32_t>(64);
                w.d_group_slots      = w.alloc<int32_t>(64);
                w.d_group_pos0       = w.alloc<int32_t>(64);
                w.d_group_row0       = w.alloc<int32_t>(64);
                w.d_group_len        = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax     = w.alloc<int32_t>(64);

                // Repack IQ* matrices BEFORE greedy paged KV pool allocation while guaranteeing
                // at least 1x max_ctx shared-prefix floor of global paged KV remains reserved
                // (preserves 222/222 RP_Q4_IQ3S repacks alongside >=557K q4_1 CoW pages on 24 GiB cards).
                int64_t max_needed_pages =
                    static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
                if (const char* cap_env = std::getenv("GLIMMER_KV_POOL_CAP_TOKS"); cap_env && *cap_env) {
                    const int64_t cap_toks = std::atoll(cap_env);
                    if (cap_toks > 0) {
                        const int64_t cap_pages = std::max<int64_t>(parallel_slots, (cap_toks + 63) / 64);
                        max_needed_pages = std::min(max_needed_pages, cap_pages);
                    }
                }
                target_gguf_path = opts.target_gguf;
                const size_t min_ctx_kv_reserve =
                    static_cast<size_t>(std::min<int64_t>(max_needed_pages, max_pages_per_slot)) *
                    static_cast<size_t>(bytes_per_page_all);
                if (!tile_repack_done) {
                    repack_tile_weights_on_gpu(min_ctx_kv_reserve);
                    tile_repack_done = true;
                }
                if (!iq_repack_done) {
                    repack_iq_weights_on_gpu(min_ctx_kv_reserve);
                    iq_repack_done = true;
                }
                if (!q8_t16_repack_done) {
                    repack_q8_t16_weights_on_gpu();
                    q8_t16_repack_done = true;
                }

                // Size global physical page pool to fill remaining safe VRAM cleanly
                // (strictly capped below Windows WDDM dedicated budget so VidMm never spills to system RAM).
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                uint64_t reserve_b = std::min<uint64_t>(
                    plan.vram_safety_reserve_bytes,
                    (free_b > 256ull * kMiB) ? (free_b - 256ull * kMiB) : 0ull);
                uint64_t avail_for_pages = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
                {
                    uint64_t wddm_budget = 0, wddm_usage = 0;
                    if (!w.is_uma && hip_compat::query_wddm_local_vram(total_b, wddm_budget, wddm_usage)) {
                        const uint64_t wddm_guard = std::max<uint64_t>(
                            plan.vram_safety_reserve_bytes,
                            std::max<uint64_t>(2048ull << 20, static_cast<uint64_t>(total_b) / 12u));
                        const uint64_t wddm_avail =
                            (wddm_budget > wddm_usage + wddm_guard) ? (wddm_budget - wddm_usage - wddm_guard) : 0ull;
                        if (wddm_avail < avail_for_pages) {
                            avail_for_pages = wddm_avail;
                        }
                    }
                }
                const int64_t avail_pages = static_cast<int64_t>(avail_for_pages / bytes_per_page_all);
                total_phys_pages = std::min(max_needed_pages, avail_pages);
                if (total_phys_pages < parallel_slots) {
                    throw std::runtime_error(
                        "Insufficient free VRAM for paged global KV pool (need at least " +
                        std::to_string(parallel_slots) + " pages, available " +
                        std::to_string(avail_pages) + "; try --kv nvfp4 or --kv q4_1 or --kv-swa q8_0)");
                }
                kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot, 64);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
                const size_t pool_layer_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_row_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                    w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                }
                ram_kv_layer_page_bytes = 64u * global_row_bytes;
                ram_kv_page_total_bytes = static_cast<size_t>(std::max(1, n_global_layers)) * 2u * ram_kv_layer_page_bytes;
                if (radix_reuse_enabled && ram_kv_mib_env > 0 && ram_kv_page_total_bytes > 0) {
                    const uint64_t req_bytes = static_cast<uint64_t>(ram_kv_mib_env) * kMiB;
                    const HostRamBudget cur_ram = probe_host_ram_budget();
                    uint64_t cap_bytes = req_bytes;
                    if (cur_ram.usable_budget_bytes > 0) {
                        const uint64_t safe_host = (cur_ram.usable_budget_bytes > (4096ull << 20))
                                                       ? (cur_ram.usable_budget_bytes - (4096ull << 20))
                                                       : (cur_ram.usable_budget_bytes / 2u);
                        cap_bytes = std::min(req_bytes, safe_host);
                    }
                    ram_kv_budget_bytes = (cap_bytes / ram_kv_page_total_bytes) * ram_kv_page_total_bytes;
                    if (ram_kv_budget_bytes > 0) {
                        const uint64_t cap_pages = ram_kv_budget_bytes / ram_kv_page_total_bytes;
                        std::fprintf(stderr,
                                     "[glimmer] ram_kv_swap: budget=%.1f MiB (%llu pages, %llu tokens, max_swa_snapshots=%d)\n",
                                     static_cast<double>(ram_kv_budget_bytes) / (1024.0 * 1024.0),
                                     static_cast<unsigned long long>(cap_pages),
                                     static_cast<unsigned long long>(cap_pages * 64ull),
                                     max_swa_snapshots);
                        if (ram_kv_stage_mib_env > 0 && ram_kv_page_total_bytes <= 32ull * kMiB) {
                            const size_t req_half =
                                std::min<size_t>(32ull * kMiB,
                                                 std::max<size_t>(ram_kv_page_total_bytes,
                                                                  (static_cast<size_t>(ram_kv_stage_mib_env) * kMiB) / 2u));
                            if (req_half <= 32ull * kMiB && req_half >= ram_kv_page_total_bytes) {
                                try {
                                    ram_kv_stage[0].alloc(req_half, cudaHostAllocPortable, /*try_map=*/false);
                                    ram_kv_stage[1].alloc(req_half, cudaHostAllocPortable, /*try_map=*/false);
                                    w.ev_ram_kv_done[0].create(0, cudaEventDisableTiming);
                                    w.ev_ram_kv_done[1].create(0, cudaEventDisableTiming);
                                    if (ram_kv_async_env) {
                                        GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.ram_kv_stream, cudaStreamNonBlocking));
                                        w.ev_ram_kv_src.create(0, cudaEventDisableTiming);
                                    }
                                    ram_kv_stage_half_bytes = req_half;
                                    ram_kv_stage_busy[0] = false;
                                    ram_kv_stage_busy[1] = false;
                                    std::fprintf(stderr,
                                                 "[glimmer] ram_kv_stage: double-buffered pinned %.1f MiB (2 x %.1f MiB, async=%d, %zu pages/chunk)\n",
                                                 static_cast<double>(req_half * 2u) / (1024.0 * 1024.0),
                                                 static_cast<double>(req_half) / (1024.0 * 1024.0),
                                                 (w.ram_kv_stream != nullptr) ? 1 : 0,
                                                 req_half / ram_kv_page_total_bytes);
                                } catch (...) {
                                    ram_kv_stage[0].reset();
                                    ram_kv_stage[1].reset();
                                    w.ev_ram_kv_src.reset();
                                    w.ev_ram_kv_done[0].reset();
                                    w.ev_ram_kv_done[1].reset();
                                    if (w.ram_kv_stream) { cudaStreamDestroy(w.ram_kv_stream); w.ram_kv_stream = nullptr; }
                                    ram_kv_stage_half_bytes = 0;
                                    std::fprintf(stderr, "[glimmer] ram_kv_stage: pinned alloc failed, falling back to sync pageable path\n");
                                }
                            }
                        }
                    }
                }
                const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                    opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                tiered_kv.configure(
                    static_cast<uint64_t>(total_phys_pages) * bytes_per_page_all,
                    std::max(plan.global_kv_ram_tier1_bytes, ram_kv_budget_bytes),
                    plan.global_kv_ssd_tier2_bytes,
                    resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
            } else {
                if (d == 0) {
                    const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                        opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                    tiered_kv.configure(
                        plan.global_kv_vram_bytes,
                        plan.global_kv_ram_tier1_bytes,
                        plan.global_kv_ssd_tier2_bytes,
                        resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
                }
                w.cache_k.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_k8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));

                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    const bool is_full = (cfg.sw_pattern[l] == 0);
                    const KvMode lkv = is_full ? global_kv_mode : swa_kv_mode;
                    const size_t rb = is_full ? global_row_bytes : swa_row_bytes;
                    const int cap = is_full ? max_ctx : target_swa_alloc_cap;
                    const size_t total_bytes = static_cast<size_t>(cap) * rb;
                    if (elastic && is_full && strata::nemochonk::nc_vmm_granularity(d) > 0) {
                        const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * rb;
                        if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                            !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                            throw std::runtime_error("HIP VMM elastic KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                        void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                        void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (lkv == KvMode::Fp16) {
                        const size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(cfg.n_kv) *
                                             static_cast<size_t>(cfg.head_dim);
                        w.cache_k[l] = w.alloc<__half>(elems);
                        w.cache_v[l] = w.alloc<__half>(elems);
                    } else {
                        w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                        w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                    }
                }
                if (elastic && strata::nemochonk::nc_vmm_granularity(d) > 0) kv_mapped_tokens = std::min(max_ctx, kv_init_tokens); else if (elastic) { elastic = false; std::fprintf(stderr, "[glimmer] HIP VMM unsupported on device %d; using static KV pool\n", d); }
            }
            // Sprint C: Populate immutable per-layer KV descriptor table for single-launch GPU tree KV compaction.
            if (d == 0 && model.num_gpus == 1 && model.df_cfg.enabled && w.d_tree_kv_layers != nullptr) {
                const int kv_dim_c = cfg.n_kv * cfg.head_dim;
                all_swa_kv_stacked = true;
                std::vector<kernels::TreeKvLayerDesc> h_kv_desc(static_cast<size_t>(cfg.n_layers));
                for (int l = 0; l < cfg.n_layers; ++l) {
                    const bool is_local = (cfg.sw_pattern[l] != 0);
                    if (is_local) {
                        const auto& lw_c = model.layers[static_cast<size_t>(l)];
                        if (!(lw_c.wkv.d_ptr != nullptr && lw_c.wkv.n_out == 2 * kv_dim_c && lw_c.wkv.n_out <= 1024)) {
                            all_swa_kv_stacked = false;
                        }
                    }
                    auto& desc = h_kv_desc[static_cast<size_t>(l)];
                    if (paged_batch_active) {
                        if (is_local) {
                            desc.k = w.batch_swa_k[static_cast<size_t>(l)];
                            desc.v = w.batch_swa_v[static_cast<size_t>(l)];
                            desc.row_bytes = static_cast<int32_t>(swa_row_bytes);
                            desc.ring_cap = batch_swa_cap;
                            desc.is_paged_global = 0u;
                        } else {
                            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
                            desc.k = w.paged_global_k[static_cast<size_t>(g_idx)];
                            desc.v = w.paged_global_v[static_cast<size_t>(g_idx)];
                            desc.row_bytes = static_cast<int32_t>(global_row_bytes);
                            desc.ring_cap = 0;
                            desc.is_paged_global = 1u;
                        }
                    } else {
                        const KvMode lkv = is_local ? swa_kv_mode : global_kv_mode;
                        desc.k = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[static_cast<size_t>(l)])
                                                       : static_cast<void*>(w.cache_k8[static_cast<size_t>(l)]);
                        desc.v = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[static_cast<size_t>(l)])
                                                       : static_cast<void*>(w.cache_v8[static_cast<size_t>(l)]);
                        desc.row_bytes = static_cast<int32_t>(is_local ? swa_row_bytes : global_row_bytes);
                        desc.ring_cap = is_local ? target_swa_ring_cap : 0;
                        desc.is_paged_global = 0u;
                    }
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(
                    w.d_tree_kv_layers, h_kv_desc.data(),
                    h_kv_desc.size() * sizeof(kernels::TreeKvLayerDesc), cudaMemcpyHostToDevice));
            }
        }

        // 10. Host pinned I/O buffers & zero-copy host-mapped embedding registration.
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        {
            int cm = 0;
            if (cudaDeviceGetAttribute(&cm, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && cm != 0) {
                can_map_host_mem = (model.num_gpus == 1);
            } else {
                (void)cudaGetLastError();
                can_map_host_mem = false;
            }
        }
        const bool map_hot = can_map_host_mem && use_small_copy;
        if (can_map_host_mem && use_win_poll_wait) {
            h_poll_fence.alloc(16, cudaHostAllocPortable, /*try_map=*/true);
            if (h_poll_fence.get()) {
                for (int i = 0; i < 16; ++i) atomic_store_u32_rel(h_poll_fence.get() + i, 0u);
            }
        }
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_tok_ids.alloc(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)), cudaHostAllocPortable, map_hot);
        if (map_hot) h_solo_pos.alloc(1, cudaHostAllocPortable, true);
        h_out_ids.alloc(static_cast<size_t>(std::max(kMaxSoloVerify, 64)), cudaHostAllocPortable, map_hot);
        h_out_acc.alloc(static_cast<size_t>(kMaxSoloVerify), cudaHostAllocPortable, map_hot);
        h_cal_acc.alloc(static_cast<size_t>(kMaxSoloVerify) * kernels::kOnlineCalN, cudaHostAllocPortable, map_hot);
        h_df_ids_async.alloc(static_cast<size_t>(kMaxSoloVerify), cudaHostAllocPortable, map_hot);
        {
            const int emb_qt = model.tok_embd.qtype;
            const bool emb_qt_ok = (emb_qt == 0 || emb_qt == 1 || emb_qt == 8 || emb_qt == 30) &&
                                   (emb_qt != 8 || (cfg.n_embd >= 32 && (cfg.n_embd & 31) == 0));
            if (emb_qt_ok && !model.tok_embd.data.empty()) {
                int can_map = 0;
                if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && can_map) {
                    void* host_ptr = const_cast<uint8_t*>(model.tok_embd.data.data());
                    const size_t host_bytes = model.tok_embd.data.size();
                    cudaError_t reg_err = cudaHostRegister(
                        host_ptr, host_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                    if (reg_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        reg_err = cudaHostRegister(host_ptr, host_bytes, cudaHostRegisterMapped);
                    }
                    if (reg_err == cudaSuccess) {
                        void* dev_ptr = nullptr;
                        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr != nullptr) {
                            d_emb_table = dev_ptr;
                            emb_table_registered = true;
                        } else {
                            (void)cudaGetLastError();
                            (void)cudaHostUnregister(host_ptr);
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (paged_batch_active) {
            h_slot_ids.alloc(64, cudaHostAllocPortable, map_hot);
            h_slot_pos.alloc(64, cudaHostAllocPortable, map_hot);
            h_group_slots.alloc(64, cudaHostAllocPortable, map_hot);
            h_group_pos0.alloc(64, cudaHostAllocPortable, map_hot);
            h_group_row0.alloc(64, cudaHostAllocPortable, map_hot);
            h_group_len.alloc(64, cudaHostAllocPortable, map_hot);
            h_batch_tokens.alloc(64, cudaHostAllocPortable, map_hot);
            h_spec_params.alloc(64, cudaHostAllocPortable, map_hot);
            h_spec_accept.alloc(64, cudaHostAllocPortable, map_hot);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_spec_params, 64u * sizeof(kernels::BatchSpecVerifyParam)));
            GLIMMER_CUDA_CHECK(cudaMalloc(&d_spec_accept, 64u * sizeof(int32_t)));
            if (model.num_gpus == 1) {
                h_bzs_meta.alloc(1, cudaHostAllocPortable, map_hot);
                h_bzs_out.alloc(1, cudaHostAllocPortable, map_hot);
                GLIMMER_CUDA_CHECK(cudaMalloc(&d_bzs_meta, sizeof(kernels::BatchZeroSyncMeta)));
                GLIMMER_CUDA_CHECK(cudaMalloc(&d_bzs_out, sizeof(kernels::BatchZeroSyncOut)));
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        }
        if (model.df_cfg.enabled) {
            h_df_anchor.alloc(1, cudaHostAllocPortable, map_hot);
            h_df_sample_state.alloc(16, cudaHostAllocPortable, map_hot);
            if (model.num_gpus == 1) {
                h_tree_verify_out.alloc(1, cudaHostAllocPortable, map_hot);
                h_df_graft.alloc(5, cudaHostAllocPortable, map_hot);
                std::memset(h_df_graft.get(), 0, 5u * sizeof(int32_t));
            }
            if (map_hot) h_df_pos_pair.alloc(2, cudaHostAllocPortable, true);
            if (paged_batch_active && batch_draft_mode >= 2) {
                const size_t df_row_cap = static_cast<size_t>(std::max(128, kMaxChunk));
                h_df_row_slots.alloc(df_row_cap);
                h_df_row_pos.alloc(df_row_cap);
                h_df_batch_slots.alloc(16);
                h_df_batch_kv_len.alloc(16);
                h_df_tap_src_rows.alloc(64, cudaHostAllocPortable, map_hot);
                h_df_tap_slots.alloc(df_row_cap, cudaHostAllocPortable, map_hot);
                h_df_tap_pos.alloc(df_row_cap, cudaHostAllocPortable, map_hot);
                h_df_anchors.alloc(16);
            }
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        h_ids.resize(static_cast<size_t>(kMaxSoloVerify));
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
            ev_pf0.create(0);
            ev_pf1.create(0);
        }
        if (const char* e = std::getenv("GLIMMER_DUMP_KERNEL_ATTRS"); e && std::atoi(e) != 0) {
            auto dump_attr = [](const char* name, const void* fn) {
                hipFuncAttributes attr{};
                if (hipFuncGetAttributes(&attr, fn) == hipSuccess) {
                    std::fprintf(stderr, "[KERNEL_ATTR] %-44s numRegs=%3d localB=%4zu sharedB=%5zu maxThr=%4d\n",
                                 name, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes, attr.maxThreadsPerBlock);
                } else {
                    (void)hipGetLastError();
                }
            };
            dump_attr("k_hip_wmma_q256<RP_Q4_IQ3S,1,4>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 0, false>));
            dump_attr("k_hip_wmma_q256<RP_Q4_IQ3S,1,4,DBUF>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 0, true>));
            dump_attr("k_hip_wmma_q256<RP_Q4_IQ3S,1,4,SK,DB>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, true>));
            dump_attr("k_hip_wmma_q256<RP_Q4_IQ3S,2,2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 2, 2, false, false, 0, false>));
            dump_attr("k_hip_wmma_q256<RP_Q4_IQ3S,2,4>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 2, 4, false, false, 0, false>));
            dump_attr("k_hip_wmma_q256<Q3_K,1,4,DBUF>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<11, 1, 4, false, false, 0, true>));
            dump_attr("k_hip_wmma_q256<IQ4_XS,1,4,DBUF>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<23, 1, 4, false, false, 0, true>));
            dump_attr("k_hip_wmma_q256<Q4_K,1,4,DBUF>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<12, 1, 4, false, false, 0, true>));
            dump_attr("k_hip_wmma_q256_gate_up_q81<53,52>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<53, 52, 0>));
            dump_attr("k_hip_wmma_q256_gate_up_q81<11,52>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<11, 52, 0>));
            dump_attr("k_hip_wmma_q256_pair_grid<53,51>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid<53, 51>));
            dump_attr("k_hip_wmma_q256_pair_grid_sk<53,51>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid_splitk<53, 51>));
            dump_attr("k_hip_wmma_q256_triple_grid<Q4_K>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid<12>));
            dump_attr("k_hip_wmma_q256_triple_grid_sk<Q4_K>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid_splitk<12>));
            dump_attr("k_hip_wmma_q8_0<1,1,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q8_0<1, 1, true, false>));
            dump_attr("k_hip_wmma_rp_q8_t16<1,4,SK,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<1, 4, true, false, 2>));
            dump_attr("k_hip_wmma_rp_q8_t16<2,2,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<2, 2, false, false, 2>));
            dump_attr("k_hip_wmma_rp_q8_t16<4,2,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<4, 2, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<54,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<54, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<55,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<55, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<56,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<56, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<57,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<57, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<58,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<58, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<59,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<59, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<60,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<60, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16<61,1,4,S2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<61, 1, 4, false, false, 2>));
            dump_attr("k_hip_wmma_rp_t16_gu<57,56>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<57, 56, 2>));
            dump_attr("k_hip_wmma_rp_t16_gu<59,58>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<59, 58, 2>));
            dump_attr("k_hip_wmma_rp_t16_pg<57,55,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_pair_grid<57, 55, true, 2>));
            dump_attr("k_hip_wmma_rp_t16_tg<60,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_triple_grid<60, true, 2>));
            dump_attr("k_hip_wmma_prefill_kq<RP_T16_IQ3S,256>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<56, 256>));
            dump_attr("k_hip_wmma_q256_lm_topk<IQ4_XS,1>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 1>));
            dump_attr("k_hip_wmma_q256_lm_topk<IQ4_XS,16>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 16>));
            dump_attr("k_hip_wmma_q256_lm_topk<IQ4_XS,64>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 64>));
            dump_attr("k_hip_wmma_q256_lm_topk<Q6_K,64>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<14, 64>));
            dump_attr("k_hip_wmma_dense_128x128<BF16,32>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 32>));
            dump_attr("k_hip_wmma_dense_128x128<BF16,64>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 64>));
            dump_attr("k_hip_wmma_dense_128x128<BF16,32,Swi>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 32, true>));
            dump_attr("k_hip_wmma_dense_128x128<BF16,64,Swi>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 64, true>));
            dump_attr("k_dequant_kv_pretiled<Q4_1,solo,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<4, false, false>));
            dump_attr("k_dequant_kv_pretiled<Q8_0,paged,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<1, true, true>));
            dump_attr("k_hip_flash_prefill_pretiled<G,1chk>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<true, false>));
            dump_attr("k_hip_flash_prefill_pretiled<G,Mchk>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<true, true>));
            dump_attr("k_hip_wmma_prefill_kq<RP_Q4_IQ3S,256>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<52, 256>));
            dump_attr("k_hip_flash_prefill_gqa16_wmma<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_gqa16_wmma<4>));
            dump_attr("k_hip_flash_prefill_v2<Q4_1,solo,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_gqa16_wmma_v2<4, false, false>));
            dump_attr("k_hip_flash_prefill_v2<Q8_0,solo,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_gqa16_wmma_v2<1, false, true>));
            dump_attr("k_hip_flash_prefill_v2<Q4_1,paged,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_gqa16_wmma_v2<4, true, false>));
            dump_attr("k_hip_flash_prefill_v2<Q8_0,paged,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_gqa16_wmma_v2<1, true, true>));
            dump_attr("k_gather_embed_unit_rmsnorm_f32<false>", reinterpret_cast<const void*>(&kernels::k_gather_embed_unit_rmsnorm_f32<false>));
            dump_attr("k_gather_embed_unit_rmsnorm_f32<true>", reinterpret_cast<const void*>(&kernels::k_gather_embed_unit_rmsnorm_f32<true>));
            dump_attr("k_hip_flash_split_gqa16_wmma<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma<4>));
            dump_attr("k_hip_flash_split_gqa16_w16<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<4>));
            dump_attr("k_hip_flash_split_gqa16_w16<Q8_0>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<1>));
            dump_attr("k_hip_paged_flash_split_gqa16_wmma<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma<4, false>));
            dump_attr("k_hip_paged_flash_split_w16<Q4_1,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, false>));
            dump_attr("k_hip_paged_flash_split_w16<Q8_0,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, true>));
            dump_attr("k_hip_paged_flash_prefill_w16<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<4>));
            dump_attr("k_hip_paged_flash_split_allrows<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_allrows_wmma<4>));
            dump_attr("k_gqa_split_reduce<true>", reinterpret_cast<const void*>(&kernels::k_gqa_split_reduce<true>));
            dump_attr("k_qk_norm_rope_kv_stacked_w32<Q4_1,P>", reinterpret_cast<const void*>(&kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q4_1, true>));
            dump_attr("k_qk_norm_rope_kv_stacked_w32<Q8_0,P>", reinterpret_cast<const void*>(&kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q8_0, true>));
            dump_attr("k_compact_f32_to_q8_1", reinterpret_cast<const void*>(&kernels::k_compact_f32_to_q8_1));
            dump_attr("k_top64_s1", reinterpret_cast<const void*>(&kernels::k_top64_s1));
            dump_attr("k_verify_leviathan_s2", reinterpret_cast<const void*>(&kernels::k_verify_leviathan_s2));
            dump_attr("k_verify_batch_spec_gpu_s2", reinterpret_cast<const void*>(&kernels::k_verify_batch_spec_gpu_s2));
            dump_attr("k_batch_zs_knapsack_scatter", reinterpret_cast<const void*>(&kernels::k_batch_zs_knapsack_scatter));
            dump_attr("k_small_copy_4", reinterpret_cast<const void*>(&kernels::k_small_copy_4));
            dump_attr("k_signal_fence", reinterpret_cast<const void*>(&kernels::k_signal_fence));
            dump_attr("k_dflash_selector_tree16", reinterpret_cast<const void*>(&kernels::k_dflash_selector_tree16));
            dump_attr("k_verify_tree_greedy", reinterpret_cast<const void*>(&kernels::k_verify_tree_greedy));
            dump_attr("k_verify_tree_leviathan_s2", reinterpret_cast<const void*>(&kernels::k_verify_tree_leviathan_s2));
            dump_attr("k_walk_tree_verify", reinterpret_cast<const void*>(&kernels::k_walk_tree_verify));
            dump_attr("k_compact_tree_kv", reinterpret_cast<const void*>(&kernels::k_compact_tree_kv));
            dump_attr("k_compact_tree_taps", reinterpret_cast<const void*>(&kernels::k_compact_tree_taps));
        }

        // Enable PDL (Programmatic Dependent Launch) on Hopper / Blackwell (sm_90+).
        {
            bool all_sm90 = true;
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].sm_major < 9) all_sm90 = false;
            }
            strata::glimmer::pdl::set_enabled(all_sm90);
        }

        // 10b. Priority-ordered lossless VRAM-headroom IQ* -> fast zero-LUT block repacking (< 0.2s on GPU, 0 quality loss).
        target_gguf_path = opts.target_gguf;
        if (!tile_repack_done) {
            repack_tile_weights_on_gpu();
            tile_repack_done = true;
        }
        if (!iq_repack_done) {
            repack_iq_weights_on_gpu();
            iq_repack_done = true;
        }
        if (!q8_t16_repack_done) {
            repack_q8_t16_weights_on_gpu();
            q8_t16_repack_done = true;
        }

        // 10c. Pre-warm BOTH glimmer_hip_engine.cu and glimmer_hip_quant.cu HIP code objects & stream queues
        // during startup so prompt 1 never pays ROCclr lazy fatbin loading (~65 ms), even on Unbound IQ4_XS / non-IQ models.
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, 0);
            if (ws[d].x_norm && ws[d].q8_1) {
                GLIMMER_CUDA_CHECK(cudaMemsetAsync(ws[d].x_norm, 0, 32u * sizeof(float), ws[d].stream));
                glimmer_quantize_q8_1(ws[d].x_norm, ws[d].q8_1, 32, 1, ws[d].stream);
                ws[d].q8_1_valid = false;
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        // 11. Populate EngineRuntimeInfo diagnostic summary.
        rt_info.arch_class = glimmer_arch_name(plan.arch);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
        rt_info.draft_ring_cap = draft_kv_ring_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.df_cfg.enabled && model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = use_fp8_prefill;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.kv_tier2_ssd_bytes = tiered_kv.budget(KvTier::Tier2Ssd);
        rt_info.kv_spill_dir = tiered_kv.spill_dir();
        rt_info.host_ffn_bytes = host_ffn_bytes;
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        std::fprintf(stderr,
                     "[glimmer] ready: arch=%s kv_global=%s(ssd_tier2_mib=%.1f,spill=%d) kv_swa=%s ctx=%d parallel=%d chunk=%d swa_ring=%d "
                     "draft=%d(host_sel=%d,ring=%d) suffix=%d fp8_pf=%d nvfp4_pf=%d tile_mib=%zu bp_head=%d gpu_emb=%d cpu_ffn=%d/%d paged_pages=%lld\n",
                     rt_info.arch_class.c_str(), rt_info.global_kv_name.c_str(),
                     static_cast<double>(rt_info.kv_tier2_ssd_bytes) / (1024.0 * 1024.0),
                     tiered_kv.ssd_spill_active() ? 1 : 0,
                     rt_info.swa_kv_name.c_str(),
                     rt_info.max_context, rt_info.batch_slots, kMaxChunk, rt_info.swa_ring_cap,
                     rt_info.dflash_loaded ? 1 : 0, rt_info.host_selector_active ? 1 : 0,
                     rt_info.draft_ring_cap, rt_info.suffix_enabled ? 1 : 0,
                     rt_info.fp8_prefill_active ? 1 : 0, use_nvfp4_prefill ? 1 : 0,
                     ws[0].tile_deq_pool_bytes / (1024u * 1024u), use_bitplane_head ? 1 : 0,
                     can_gpu_embed() ? 1 : 0, rt_info.cpu_ffn_layers_split,
                     rt_info.total_cpu_ffn_groups, static_cast<long long>(total_phys_pages));
    }

    void destroy_captured_graphs() {
        cudaSetDevice(0);
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
            graph_greedy_no_taps_state[i] = 0;
            graph_greedy_taps_state[i] = 0;
            graph_raw_no_taps_state[i] = 0;
            graph_raw_taps_state[i] = 0;
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
            graph_batch_greedy_state[i] = 0;
            graph_batch_raw_state[i] = 0;
        }
        for (int i = 0; i < 20; ++i) {
            if (graph_batch_spec_greedy[i])   { cudaGraphExecDestroy(graph_batch_spec_greedy[i]);   graph_batch_spec_greedy[i] = nullptr; }
            if (graph_batch_spec_raw[i])      { cudaGraphExecDestroy(graph_batch_spec_raw[i]);      graph_batch_spec_raw[i] = nullptr; }
            if (graph_batch_spec_raw_unsc[i]) { cudaGraphExecDestroy(graph_batch_spec_raw_unsc[i]); graph_batch_spec_raw_unsc[i] = nullptr; }
            graph_batch_spec_greedy_state[i] = 0;
            graph_batch_spec_raw_state[i] = 0;
            graph_batch_spec_raw_unsc_state[i] = 0;
        }
        for (int i = 0; i < kBatchZsGraphCap; ++i) {
            if (graph_batch_full_zs[i].exec) {
                cudaGraphExecDestroy(graph_batch_full_zs[i].exec);
            }
            graph_batch_full_zs[i] = BatchZsGraphEntry{};
        }
        if (graph_df_tap_ingest16) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_df_tap_ingest16);
            graph_df_tap_ingest16 = nullptr;
            cudaSetDevice(0);
        }
        graph_df_tap_ingest16_state = 0;
        for (int i = 0; i < 8; ++i) {
            if (graph_draft_batch[i]) { cudaGraphExecDestroy(graph_draft_batch[i]); graph_draft_batch[i] = nullptr; }
            graph_draft_batch_state[i] = 0;
            graph_draft_batch_k[i] = 0;
            graph_draft_batch_m[i] = 0;
        }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
        }
        graph_draft_state = 0;
        if (graph_draft_tree) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft_tree);
            graph_draft_tree = nullptr;
        }
        graph_draft_tree_state = 0;
        cudaSetDevice(0);
        if (graph_greedy_taps_df)   { cudaGraphExecDestroy(graph_greedy_taps_df);   graph_greedy_taps_df = nullptr; }
        if (graph_raw_taps_df)      { cudaGraphExecDestroy(graph_raw_taps_df);      graph_raw_taps_df = nullptr; }
        if (graph_raw_taps_df_unsc) { cudaGraphExecDestroy(graph_raw_taps_df_unsc); graph_raw_taps_df_unsc = nullptr; }
        graph_greedy_taps_df_state = 0;
        graph_raw_taps_df_state = 0;
        graph_raw_taps_df_unsc_state = 0;
        if (graph_greedy_taps_tree)   { cudaGraphExecDestroy(graph_greedy_taps_tree);   graph_greedy_taps_tree = nullptr; }
        if (graph_raw_taps_tree)      { cudaGraphExecDestroy(graph_raw_taps_tree);      graph_raw_taps_tree = nullptr; }
        if (graph_raw_unsc_taps_tree) { cudaGraphExecDestroy(graph_raw_unsc_taps_tree); graph_raw_unsc_taps_tree = nullptr; }
        graph_greedy_taps_tree_state = 0;
        graph_raw_taps_tree_state = 0;
        graph_raw_unsc_taps_tree_state = 0;
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_paged_solo_greedy[i])   { cudaGraphExecDestroy(graph_paged_solo_greedy[i]);   graph_paged_solo_greedy[i] = nullptr; }
            if (graph_paged_solo_raw[i])      { cudaGraphExecDestroy(graph_paged_solo_raw[i]);      graph_paged_solo_raw[i] = nullptr; }
            if (graph_paged_solo_raw_unsc[i]) { cudaGraphExecDestroy(graph_paged_solo_raw_unsc[i]); graph_paged_solo_raw_unsc[i] = nullptr; }
            if (graph_raw_unsc_taps[i])       { cudaGraphExecDestroy(graph_raw_unsc_taps[i]);       graph_raw_unsc_taps[i] = nullptr; }
            graph_paged_solo_greedy_state[i] = 0;
            graph_paged_solo_raw_state[i] = 0;
            graph_paged_solo_raw_unsc_state[i] = 0;
            graph_raw_unsc_taps_state[i] = 0;
        }
        if (graph_paged_solo_greedy_df)   { cudaGraphExecDestroy(graph_paged_solo_greedy_df);   graph_paged_solo_greedy_df = nullptr; }
        if (graph_paged_solo_raw_df)      { cudaGraphExecDestroy(graph_paged_solo_raw_df);      graph_paged_solo_raw_df = nullptr; }
        if (graph_paged_solo_raw_df_unsc) { cudaGraphExecDestroy(graph_paged_solo_raw_df_unsc); graph_paged_solo_raw_df_unsc = nullptr; }
        graph_paged_solo_greedy_df_state = 0;
        graph_paged_solo_raw_df_state = 0;
        graph_paged_solo_raw_df_unsc_state = 0;
        if (graph_paged_solo_greedy_tree)   { cudaGraphExecDestroy(graph_paged_solo_greedy_tree);   graph_paged_solo_greedy_tree = nullptr; }
        if (graph_paged_solo_raw_tree)      { cudaGraphExecDestroy(graph_paged_solo_raw_tree);      graph_paged_solo_raw_tree = nullptr; }
        if (graph_paged_solo_raw_unsc_tree) { cudaGraphExecDestroy(graph_paged_solo_raw_unsc_tree); graph_paged_solo_raw_unsc_tree = nullptr; }
        graph_paged_solo_greedy_tree_state = 0;
        graph_paged_solo_raw_tree_state = 0;
        graph_paged_solo_raw_unsc_tree_state = 0;
        for (int i = 0; i < 2; ++i) {
            if (graph_batch_b1_tree[i]) { cudaGraphExecDestroy(graph_batch_b1_tree[i]); graph_batch_b1_tree[i] = nullptr; }
            graph_batch_b1_tree_state[i] = 0;
        }
        if (model.draft_device >= 0) cudaSetDevice(model.draft_device);
        for (int i = 0; i < kMaxDraft; ++i) {
            if (graph_taps[i]) { cudaGraphExecDestroy(graph_taps[i]); graph_taps[i] = nullptr; }
            graph_taps_state[i] = 0;
        }
    }

    static int iq_repack_qtype_prio(int qt) noexcept {
        switch (qt) {
            case 29: return 70; // IQ1_M (slowest -> 2.3x gain)
            case 16: return 60; // IQ2_XXS
            case 19: return 55; // IQ1_S
            case 17: return 45; // IQ2_XS
            case 18: return 40; // IQ3_XXS
            case 22: return 30; // IQ2_S
            case 21: return 20; // IQ3_S
            default: return 0;
        }
    }

    void repack_iq_weights_on_gpu(size_t extra_reserve_bytes = 0) {
        if (ref_f32_mode) return;
        const char* env_off = std::getenv("GLIMMER_IQ_REPACK");
        if (env_off && env_off[0] == '0') return;

        struct Cand {
            GpuMatrix* mat = nullptr;
            std::string name;
            int device = 0;
            int dst_qt = 0;
            size_t new_bytes = 0;
            size_t delta_bytes = 0;
            int priority = 0;
        };
        std::vector<Cand> cands;
        auto consider = [&](GpuMatrix& m, const std::string& name, int cat_prio) {
            if (!m.d_ptr || !m.owns_mem || m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 255) != 0) return;
            const int dst_qt = glimmer_repack_target_qtype(m.qtype);
            if (dst_qt == 0) return;
            const size_t rb = glimmer_repack_row_bytes(dst_qt, m.n_in);
            if (rb == 0) return;
            const size_t nb = rb * static_cast<size_t>(m.n_out);
            const size_t delta = (nb > m.bytes) ? (nb - m.bytes) : 0u;
            cands.push_back(Cand{&m, name, m.device, dst_qt, nb, delta, cat_prio + iq_repack_qtype_prio(m.qtype)});
        };

        for (int l = 0; l < model.cfg.n_layers; ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!lw.host_ffn.active()) {
                consider(lw.wffn_gate, p + "ffn_gate.weight", 1000);
                consider(lw.wffn_up,   p + "ffn_up.weight",   1000);
                consider(lw.wffn_down, p + "ffn_down.weight", 1000);
            }
            consider(lw.wq,    p + "attn_q.weight",      200);
            consider(lw.wgate, p + "attn_gate.weight",   200);
            consider(lw.wo,    p + "attn_output.weight", 200);
        }
        consider(model.output_weight, "output.weight", 100);

        if (cands.empty()) return;

        // Sort highest priority first (FFN before attention, slowest IQ* first).
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.priority > b.priority;
        });

        const double t0 = now_sec();
        int total_repacked = 0;
        size_t total_delta_bytes = 0;
        size_t free_after_min = 0;

        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            const bool wddm_on = hip_compat::wddm_budget_active(d);
            size_t base_reserve = ws[d].is_uma
                ? std::max<size_t>(4ull << 30, total_b / 8u)
                : std::max<size_t>(768ull << 20, total_b / 16u);
#ifdef _WIN32
            if (!ws[d].is_uma) {
                // Keep generous dedicated WDDM headroom (especially under paged batching) so IQ repack never spills.
                const size_t wddm_res = paged_batch_active
                    ? std::max<size_t>(3072ull << 20, total_b / 8u)
                    : std::max<size_t>(2048ull << 20, total_b / 10u);
                base_reserve = std::max(base_reserve, wddm_res);
            }
#endif
            const size_t reserve = base_reserve + extra_reserve_bytes;
            size_t budget = (free_b > reserve) ? (free_b - reserve) : 0u;
            {
                uint64_t wddm_b = 0, wddm_u = 0;
                if (!ws[d].is_uma && hip_compat::query_wddm_local_vram(total_b, wddm_b, wddm_u)) {
                    const uint64_t wddm_avail = (wddm_b > wddm_u + reserve) ? (wddm_b - wddm_u - reserve) : 0ull;
                    if (wddm_avail < budget) budget = static_cast<size_t>(wddm_avail);
                }
            }

            for (auto& c : cands) {
                if (c.device != d) continue;
                // Need transient headroom for new_bytes before freeing old buffer, and real WDDM/HIP free
                // above extra_reserve_bytes so suballocator fragmentation never starves KV or spills to PCIe.
                if (c.delta_bytes > budget) continue;
                size_t cur_free = 0, cur_tot = 0;
                if (cudaMemGetInfo(&cur_free, &cur_tot) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                const size_t transient_floor = ws[d].is_uma ? (2ull << 30) : (256ull << 20);
                const size_t need_free = c.new_bytes + transient_floor + (wddm_on ? extra_reserve_bytes : 0u);
                if (cur_free < need_free) continue;

                void* dst_ptr = nullptr;
                const cudaError_t merr = cudaMalloc(&dst_ptr, c.new_bytes);
                if (merr != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                if (!glimmer_repack_iq_gpu(c.mat->qtype, c.mat->d_ptr, c.dst_qt, dst_ptr,
                                           c.mat->n_in, c.mat->n_out, ws[d].stream)) {
                    (void)cudaGetLastError();
                    cudaFree(dst_ptr);
                    continue;
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));

                void* old_ptr = c.mat->d_ptr;
                const int old_qt = c.mat->qtype;
                const size_t old_bytes = c.mat->bytes;
                model.replace_gpu_alloc(d, old_ptr, dst_ptr, old_bytes, c.new_bytes);
                c.mat->d_ptr = dst_ptr;
                c.mat->qtype = c.dst_qt;
                c.mat->bytes = c.new_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = dst_ptr;
                    model.output_weight_draft.qtype = c.dst_qt;
                    model.output_weight_draft.bytes = c.new_bytes;
                }

                budget = (budget >= c.delta_bytes) ? (budget - c.delta_bytes) : 0u;
                total_delta_bytes += c.delta_bytes;
                ++total_repacked;
                repacked_entries.push_back(RepackEntry{
                    c.mat, c.name, d, old_qt, c.dst_qt, old_bytes, c.new_bytes, c.priority});
            }
#if defined(STRATA_USE_HIP)
            hipMemPool_t def_pool = nullptr;
            if (hipDeviceGetDefaultMemPool(&def_pool, d) == hipSuccess && def_pool != nullptr) {
                (void)hipMemPoolTrimTo(def_pool, 0);
            } else {
                (void)hipGetLastError();
            }
#endif
            size_t f_end = 0, t_end = 0;
            if (cudaMemGetInfo(&f_end, &t_end) == cudaSuccess) {
                free_after_min = (d == 0) ? f_end : std::min(free_after_min, f_end);
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (!repacked_entries.empty()) {
            std::stable_sort(repacked_entries.begin(), repacked_entries.end(),
                             [](const RepackEntry& a, const RepackEntry& b) {
                                 return a.priority > b.priority;
                             });
        }
        const double dt = now_sec() - t0;
        std::fprintf(stderr,
                     "[glimmer] iq_repack: repacked=%d/%zu mats (+%.2fGiB, %.3fs, free=%.2fGiB)\n",
                     total_repacked, cands.size(),
                     static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0 * 1024.0),
                     dt,
                     static_cast<double>(free_after_min) / (1024.0 * 1024.0 * 1024.0));
    }

    // Phase 1B: 0-byte-delta in-place Q8_0 (8) -> RP_Q8_T16 (62) repacker for stacked wkv
    // (default ON on WMMA GPUs; GLIMMER_Q8_T16=0 rollback; atomically updates non-owning wk/wv views,
    // uses 1 transient scratch buffer, 0 VRAM delta, excluded from eviction, Tier-0 0-ULP bitwise exact).
    void repack_q8_t16_weights_on_gpu() {
        if (ref_f32_mode) return;
        const char* env_q8 = std::getenv("GLIMMER_Q8_T16");
        if (env_q8 && *env_q8 && std::atoi(env_q8) == 0) return;

        const double t0 = now_sec();
        int repacked = 0;
        for (int d = 0; d < model.num_gpus; ++d) {
            if (!ws[d].has_wmma) continue;
            size_t max_b = 0;
            auto check_stacked = [&](const GlimmerLayerWeights& lw) -> bool {
                if (lw.device != d) return false;
                if (!lw.wkv.d_ptr || !lw.wkv.owns_mem || lw.wkv.qtype != 8) return false;
                if (lw.wkv.n_in <= 0 || lw.wkv.n_out <= 0 || (lw.wkv.n_in & 31) != 0 || (lw.wkv.n_out & 15) != 0) return false;
                if ((reinterpret_cast<uintptr_t>(lw.wkv.d_ptr) & 15u) != 0u) return false;
                const size_t want_b = glimmer_q8_t16_bytes(lw.wkv.n_in, lw.wkv.n_out);
                if (want_b == 0u || want_b != lw.wkv.bytes) return false;
                // Require exact non-owning stacked views (wk at offset 0, wv at offset wk.bytes, both N%16==0).
                if (lw.wk.d_ptr != lw.wkv.d_ptr || lw.wk.owns_mem || lw.wk.qtype != 8 || (lw.wk.n_out & 15) != 0) return false;
                if (lw.wv.d_ptr != static_cast<uint8_t*>(lw.wkv.d_ptr) + lw.wk.bytes || lw.wv.owns_mem || lw.wv.qtype != 8 || (lw.wv.n_out & 15) != 0) return false;
                if (lw.wk.bytes + lw.wv.bytes != lw.wkv.bytes || (lw.wk.bytes & 15u) != 0u) return false;
                return true;
            };
            for (const auto& lw : model.layers) {
                if (check_stacked(lw)) max_b = std::max(max_b, lw.wkv.bytes);
            }
            if (max_b == 0u) continue;

            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            void* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, max_b) != cudaSuccess || !d_tmp) {
                (void)cudaGetLastError();
                continue;
            }
            struct TmpGuard {
                void* p;
                ~TmpGuard() { if (p) (void)cudaFree(p); }
            } tmp_guard{d_tmp};

            for (auto& lw : model.layers) {
                if (!check_stacked(lw)) continue;
                if (!glimmer_repack_q8_t16_gpu(lw.wkv.d_ptr, d_tmp, lw.wkv.n_in, lw.wkv.n_out, ws[d].stream)) {
                    (void)cudaGetLastError();
                    continue;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(lw.wkv.d_ptr, d_tmp, lw.wkv.bytes, cudaMemcpyDeviceToDevice, ws[d].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
                lw.wkv.qtype = kQtRpQ8T16;
                lw.wk.qtype  = kQtRpQ8T16;
                lw.wv.qtype  = kQtRpQ8T16;
                ++repacked;
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (repacked > 0) {
            std::fprintf(stderr, "[glimmer] q8_t16_repack: repacked=%d stacked wkv mats (0.00 GiB delta, %.3fs)\n",
                         repacked, now_sec() - t0);
        }
    }

    // Phase 2: Post-load lossless 16-row tile repacker (RP_T16_* qtypes 54..61) for dual-GPU, UMA,
    // or any target/draft matrix not handled during direct load (excludes output.weight & stacked wkv).
    void repack_tile_weights_on_gpu(size_t extra_reserve_bytes = 0) {
        if (ref_f32_mode || !tile_repack_enabled) return;
        const char* env_iq_off = std::getenv("GLIMMER_IQ_REPACK");
        const bool iq_repack_off = (env_iq_off && env_iq_off[0] == '0');

        struct Cand {
            GpuMatrix* mat = nullptr;
            std::string name;
            int device = 0;
            int dst_qt = 0;
            size_t new_bytes = 0;
            size_t delta_bytes = 0;
            int priority = 0;
            bool is_target_gguf = true;
        };
        std::vector<Cand> cands;
        auto consider = [&](GpuMatrix& m, const std::string& name, int cat_prio, bool is_target) {
            if (!m.d_ptr || !m.owns_mem || m.n_in <= 0 || m.n_out <= 0) return;
            if ((m.n_in & 255) != 0 || (m.n_out & 15) != 0) return;
            if (m.device < 0 || m.device >= model.num_gpus || !ws[m.device].has_wmma) return;
            const int dst_qt = glimmer_tile_repack_target_qtype(m.qtype);
            if (dst_qt == 0) return;
            if (iq_repack_off && glimmer_repack_target_qtype(m.qtype) != 0) return;
            const size_t nb = glimmer_t16_bytes(dst_qt, m.n_in, m.n_out);
            if (nb == 0u) return;
            const size_t delta = (nb > m.bytes) ? (nb - m.bytes) : 0u;
            cands.push_back(Cand{&m, name, m.device, dst_qt, nb, delta,
                                 cat_prio + iq_repack_qtype_prio(m.qtype), is_target});
        };

        for (int l = 0; l < model.cfg.n_layers; ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!lw.host_ffn.active()) {
                consider(lw.wffn_gate, p + "ffn_gate.weight", 1000, true);
                consider(lw.wffn_up,   p + "ffn_up.weight",   1000, true);
                consider(lw.wffn_down, p + "ffn_down.weight", 1000, true);
            }
            consider(lw.wq,    p + "attn_q.weight",      200, true);
            consider(lw.wgate, p + "attn_gate.weight",   200, true);
            consider(lw.wo,    p + "attn_output.weight", 200, true);
            if (!lw.wkv.d_ptr) {
                consider(lw.wk, p + "attn_k.weight", 200, true);
                consider(lw.wv, p + "attn_v.weight", 200, true);
            }
        }
        if (model.df_cfg.enabled) {
            consider(model.df_fc,         "df.fc.weight",              150, false);
            consider(model.df_sel_hidden, "df.selector_hidden.weight", 150, false);
            for (int l = 0; l < model.df_cfg.n_layers; ++l) {
                auto& dl = model.df_layers[static_cast<size_t>(l)];
                const std::string p = "df.blk." + std::to_string(l) + ".";
                consider(dl.wffn_gate,      p + "ffn_gate.weight",       150, false);
                consider(dl.wffn_up,        p + "ffn_up.weight",         150, false);
                consider(dl.wffn_down,      p + "ffn_down.weight",       150, false);
                consider(dl.wq,             p + "attn_q.weight",         150, false);
                consider(dl.wk,             p + "attn_k.weight",         150, false);
                consider(dl.wv,             p + "attn_v.weight",         150, false);
                consider(dl.wo,             p + "attn_output.weight",    150, false);
                consider(dl.attn_conv_proj, p + "attn_conv_proj.weight", 150, false);
                consider(dl.ffn_conv_proj,  p + "ffn_conv_proj.weight",  150, false);
            }
        }
        if (cands.empty()) return;

        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.priority > b.priority;
        });

        const double t0 = now_sec();
        int total_repacked = 0;
        int64_t total_delta_signed = 0;
        size_t free_after_min = 0;

        for (int d = 0; d < model.num_gpus; ++d) {
            if (!ws[d].has_wmma) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            const bool wddm_on = hip_compat::wddm_budget_active(d);
            size_t base_reserve = ws[d].is_uma
                ? std::max<size_t>(4ull << 30, total_b / 8u)
                : std::max<size_t>(768ull << 20, total_b / 16u);
#ifdef _WIN32
            if (!ws[d].is_uma) {
                const size_t wddm_res = paged_batch_active
                    ? std::max<size_t>(3072ull << 20, total_b / 8u)
                    : std::max<size_t>(2048ull << 20, total_b / 10u);
                base_reserve = std::max(base_reserve, wddm_res);
            }
#endif
            const size_t reserve = base_reserve + extra_reserve_bytes;
            size_t budget = (free_b > reserve) ? (free_b - reserve) : 0u;
            {
                uint64_t wddm_b = 0, wddm_u = 0;
                if (!ws[d].is_uma && hip_compat::query_wddm_local_vram(total_b, wddm_b, wddm_u)) {
                    const uint64_t wddm_avail = (wddm_b > wddm_u + reserve) ? (wddm_b - wddm_u - reserve) : 0ull;
                    if (wddm_avail < budget) budget = static_cast<size_t>(wddm_avail);
                }
            }

            size_t max_inplace_b = 0u;
            for (const auto& c : cands) {
                if (c.device == d && c.new_bytes == c.mat->bytes &&
                    ((reinterpret_cast<uintptr_t>(c.mat->d_ptr) & 15u) == 0u)) {
                    max_inplace_b = std::max(max_inplace_b, c.new_bytes);
                }
            }
            void* d_inplace_tmp = nullptr;
            if (max_inplace_b > 0u) {
                if (cudaMalloc(&d_inplace_tmp, max_inplace_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    d_inplace_tmp = nullptr;
                }
            }
            struct InplaceGuard {
                void* p;
                ~InplaceGuard() { if (p) (void)cudaFree(p); }
            } inplace_guard{d_inplace_tmp};

            for (auto& c : cands) {
                if (c.device != d) continue;
                if (c.new_bytes == c.mat->bytes && d_inplace_tmp != nullptr &&
                    ((reinterpret_cast<uintptr_t>(c.mat->d_ptr) & 15u) == 0u)) {
                    if (!glimmer_repack_t16_gpu(c.mat->qtype, c.mat->d_ptr, c.dst_qt, d_inplace_tmp,
                                                c.mat->n_in, c.mat->n_out, ws[d].stream)) {
                        (void)cudaGetLastError();
                        continue;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(c.mat->d_ptr, d_inplace_tmp, c.new_bytes,
                                                       cudaMemcpyDeviceToDevice, ws[d].stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
                    c.mat->qtype = c.dst_qt;
                    ++total_repacked;
                    continue;
                }
                if (c.delta_bytes > budget) continue;
                size_t cur_free = 0, cur_tot = 0;
                if (cudaMemGetInfo(&cur_free, &cur_tot) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                const size_t transient_floor = ws[d].is_uma ? (2ull << 30) : (256ull << 20);
                const size_t need_free = c.new_bytes + transient_floor + (wddm_on ? extra_reserve_bytes : 0u);
                if (cur_free < need_free) continue;

                void* dst_ptr = nullptr;
                if (cudaMalloc(&dst_ptr, c.new_bytes) != cudaSuccess || !dst_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                if (!glimmer_repack_t16_gpu(c.mat->qtype, c.mat->d_ptr, c.dst_qt, dst_ptr,
                                            c.mat->n_in, c.mat->n_out, ws[d].stream)) {
                    (void)cudaGetLastError();
                    (void)cudaFree(dst_ptr);
                    continue;
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));

                void* old_ptr = c.mat->d_ptr;
                const int old_qt = c.mat->qtype;
                const size_t old_bytes = c.mat->bytes;
                model.replace_gpu_alloc(d, old_ptr, dst_ptr, old_bytes, c.new_bytes);
                c.mat->d_ptr = dst_ptr;
                c.mat->qtype = c.dst_qt;
                c.mat->bytes = c.new_bytes;

                budget = (budget >= c.delta_bytes) ? (budget - c.delta_bytes) : 0u;
                total_delta_signed += static_cast<int64_t>(c.new_bytes) - static_cast<int64_t>(old_bytes);
                ++total_repacked;
                if (c.is_target_gguf && c.new_bytes > old_bytes) {
                    repacked_entries.push_back(RepackEntry{
                        c.mat, c.name, d, old_qt, c.dst_qt, old_bytes, c.new_bytes, c.priority});
                }
            }
#if defined(STRATA_USE_HIP)
            hipMemPool_t def_pool = nullptr;
            if (hipDeviceGetDefaultMemPool(&def_pool, d) == hipSuccess && def_pool != nullptr) {
                (void)hipMemPoolTrimTo(def_pool, 0);
            } else {
                (void)hipGetLastError();
            }
#endif
            size_t f_end = 0, t_end = 0;
            if (cudaMemGetInfo(&f_end, &t_end) == cudaSuccess) {
                free_after_min = (d == 0) ? f_end : std::min(free_after_min, f_end);
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (!repacked_entries.empty()) {
            std::stable_sort(repacked_entries.begin(), repacked_entries.end(),
                             [](const RepackEntry& a, const RepackEntry& b) {
                                 return a.priority > b.priority;
                             });
        }
        if (total_repacked > 0) {
            std::fprintf(stderr,
                         "[glimmer] tile_repack: repacked=%d/%zu mats (%+.2fGiB, %.3fs, free=%.2fGiB)\n",
                         total_repacked, cands.size(),
                         static_cast<double>(total_delta_signed) / (1024.0 * 1024.0 * 1024.0),
                         now_sec() - t0,
                         static_cast<double>(free_after_min) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    size_t evict_repacked_for_vram(int dev, size_t need_bytes, int max_count = -1) {
        if (repacked_entries.empty() || target_gguf_path.empty()) return 0u;
        size_t freed = 0u;
        int evicted = 0;
        try {
            auto gm = GgufReader::open(target_gguf_path);
            GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[dev].stream));
            std::vector<uint8_t> raw;
            // Evict lowest-priority entries first (from back of priority-sorted vector).
            for (auto it = repacked_entries.end();
                 it != repacked_entries.begin() &&
                 ((max_count > 0) ? (evicted < max_count) : (freed < need_bytes)); ) {
                --it;
                if (it->device != dev) continue;
                size_t shard_idx = 0;
                const GgufTensorInfo* ti = gm.find_tensor(it->tensor_name, &shard_idx);
                if (!ti) continue;
                raw.resize(it->orig_bytes);
                gm.read_tensor_slice(shard_idx, *ti, 0, raw.data(), it->orig_bytes);

                void* compact_ptr = nullptr;
                if (cudaMalloc(&compact_ptr, it->orig_bytes) != cudaSuccess || !compact_ptr) {
                    (void)cudaGetLastError();
                    break;
                }
                GLIMMER_CUDA_CHECK(cudaMemcpy(compact_ptr, raw.data(), it->orig_bytes, cudaMemcpyHostToDevice));
                void* old_ptr = it->mat->d_ptr;
                model.replace_gpu_alloc(dev, old_ptr, compact_ptr, it->repacked_bytes, it->orig_bytes);
                it->mat->d_ptr = compact_ptr;
                it->mat->qtype = it->orig_qtype;
                it->mat->bytes = it->orig_bytes;
                if (model.df_cfg.enabled && model.output_weight_draft.d_ptr == old_ptr) {
                    model.output_weight_draft.d_ptr = compact_ptr;
                    model.output_weight_draft.qtype = it->orig_qtype;
                    model.output_weight_draft.bytes = it->orig_bytes;
                }
                if (it->repacked_bytes > it->orig_bytes) freed += (it->repacked_bytes - it->orig_bytes);
                ++evicted;
                it = repacked_entries.erase(it);
            }
        } catch (...) {
            // Best-effort eviction; do not mask caller errors.
        }
        if (evicted > 0) {
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].stream) {
                    (void)cudaSetDevice(d);
                    (void)cudaStreamSynchronize(ws[d].stream);
                }
            }
            (void)cudaSetDevice(dev);
            destroy_captured_graphs();
#if defined(STRATA_USE_HIP)
            hipMemPool_t def_pool = nullptr;
            if (hipDeviceGetDefaultMemPool(&def_pool, dev) == hipSuccess && def_pool != nullptr) {
                (void)hipMemPoolTrimTo(def_pool, 0);
            } else {
                (void)hipGetLastError();
            }
#endif
            rt_info.vram_bytes[dev] = model.vram_bytes[dev] + ws[dev].alloc_bytes;
            std::fprintf(stderr, "[glimmer] iq_repack: evicted %d mats on dev %d (freed %.1fMiB for KV)\n",
                         evicted, dev, static_cast<double>(freed) / (1024.0 * 1024.0));
        }
        return freed;
    }

    ~Impl() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
            if (ws[d].copy_out_stream) cudaStreamSynchronize(ws[d].copy_out_stream);
            if (ws[d].copy_in_stream) cudaStreamSynchronize(ws[d].copy_in_stream);
            if (ws[d].ram_kv_stream) cudaStreamSynchronize(ws[d].ram_kv_stream);
        }
        destroy_captured_graphs();
        ram_kv_stage[0].reset();
        ram_kv_stage[1].reset();
        h_df_anchor.reset();
        if (d_pen_rows || d_pen_ids || d_pen_cnts || d_pen_rep || d_pen_freq || d_pen_pres ||
            d_sample_params || d_spec_params || d_spec_accept || d_bzs_meta || d_bzs_out) {
            cudaSetDevice(model.num_gpus - 1);
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids)  { cudaFree(d_pen_ids);  d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            if (d_pen_rep)  { cudaFree(d_pen_rep);  d_pen_rep = nullptr; }
            if (d_pen_freq) { cudaFree(d_pen_freq); d_pen_freq = nullptr; }
            if (d_pen_pres) { cudaFree(d_pen_pres); d_pen_pres = nullptr; }
            if (d_sample_params) { cudaFree(d_sample_params); d_sample_params = nullptr; }
            if (d_spec_params)   { cudaFree(d_spec_params);   d_spec_params = nullptr; }
            if (d_spec_accept)   { cudaFree(d_spec_accept);   d_spec_accept = nullptr; }
            if (d_bzs_meta)      { cudaFree(d_bzs_meta);      d_bzs_meta = nullptr; }
            if (d_bzs_out)       { cudaFree(d_bzs_out);       d_bzs_out = nullptr; }
            pen_cap = 0;
            pen_param_cap = 0;
            sample_param_cap = 0;
        }
        h_sample_params.reset();
        h_spec_params.reset();
        h_spec_accept.reset();
        h_bzs_meta.reset();
        h_bzs_out.reset();
        host_ffn_pool.reset();
        ev_op0.reset();
        ev_op1.reset();
        ev_pf0.reset();
        ev_pf1.reset();
        ev_tap[0].reset();
        ev_tap[1].reset();
        ev_tap_done.reset();
        ev_draft_out.reset();
        ev_stage_h2d[0].reset();
        ev_stage_h2d[1].reset();
        stage_h2d_dev = -1;
        stage_h2d_pending = false;
        if (emb_table_registered && !model.tok_embd.data.empty()) {
            cudaHostUnregister(const_cast<uint8_t*>(model.tok_embd.data.data()));
            emb_table_registered = false;
            d_emb_table = nullptr;
        }
        h_tok_ids.reset();
        h_solo_pos.reset();
        h_poll_fence.reset();
        h_emb.reset();
        h_batch_logits.reset();
        h_batch_logits_cap = 0;
        h_out_ids.reset();
        h_out_acc.reset();
        h_cal_acc.reset();
        h_df_ids_async.reset();
        h_df_anchor.reset();
        h_df_sample_state.reset();
        h_df_graft.reset();
        h_tree_verify_out.reset();
        h_df_pos_pair.reset();
        h_stage_res.reset();
        h_slot_ids.reset();
        h_slot_pos.reset();
        h_group_slots.reset();
        h_group_pos0.reset();
        h_group_row0.reset();
        h_group_len.reset();
        h_batch_tokens.reset();
        h_df_cands.reset();
        h_df_cand_cnt.reset();
        h_df_gate.reset();
        h_df_ids_sel.reset();
        h_df_cand_q_sel.reset();
        h_df_row_slots.reset();
        h_df_row_pos.reset();
        h_df_batch_slots.reset();
        h_df_batch_kv_len.reset();
        h_df_tap_src_rows.reset();
        h_df_tap_slots.reset();
        h_df_tap_pos.reset();
        h_df_tap_busy = false;
        h_df_anchors.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    // ---- Unified Cleanroom Matrix Projection (Float / Q8_1 GEMV / Wide TC16 / 32 MiB Tiled TC Prefill) ----

    void maybe_apply_nvfp4_scale(DeviceWorkspace& w, const GpuMatrix& mat, float* y_f32, int T) {
        if (mat.qtype == 40 && mat.nvfp4_scale != 1.0f) {
            const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(mat.n_out);
            const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            k_scale_f32<<<blocks, 256, 0, w.stream>>>(y_f32, total, mat.nvfp4_scale);
        }
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false, bool is_batched_decode = false,
                 bool allow_splitk = true,
                 hip_wmma::Bf16GemmCaller bf16_caller = hip_wmma::Bf16GemmCaller::Other) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 12 && prof_t_matches(T);
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1, is_batched_decode, allow_splitk, bf16_caller);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.qtype >= 0 && mat.qtype < 64 && prof_op_cat < 7) {
                qtype_stats[mat.qtype].ms += ms;
                qtype_stats[mat.qtype].calls += 1;
                qtype_stats[mat.qtype].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false, bool is_batched_decode = false,
                       bool allow_splitk = true,
                       hip_wmma::Bf16GemmCaller bf16_caller = hip_wmma::Bf16GemmCaller::Other) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        const int qt = mat.qtype;

        // 0. Exact FP32 reference mode (GLIMMER_REF_F32=1): bypasses Q8_1, BF16, FP16 WMMA completely!
        if (ref_f32_mode) {
            const float alpha = (qt == 40) ? mat.nvfp4_scale : 1.0f;
            if (qt == 0) {
                if (!hip_wmma::gemm_f32(x_f32, static_cast<const float*>(mat.d_ptr), y_f32,
                                        T, N, K, N, alpha, w.stream)) {
                    throw CudaError("GLIMMER_REF_F32 gemm_f32 failed N=" + std::to_string(N));
                }
                return;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(float)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("FP32 reference tile pool too small for K=" + std::to_string(K));
            }
            auto* panel = reinterpret_cast<float*>(w.tile_deq_buf);
            for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                if (!glimmer_dequant_tile_f32(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                    throw std::runtime_error("glimmer_dequant_tile_f32 failed for qtype=" + std::to_string(qt));
                }
                if (!hip_wmma::gemm_f32(x_f32, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream)) {
                    throw CudaError("GLIMMER_REF_F32 tiled gemm_f32 failed qtype=" + std::to_string(qt));
                }
            }
            return;
        }

        // 1. Float matrices: F32 (0), F16 (1), BF16 (30) — with safe pre-SM80 tiled widening for BF16!
        if (is_float_qtype(qt)) {
            if (qt == 0) {
                if (!hip_wmma::gemm_f32(x_f32, static_cast<const float*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream)) {
                    throw CudaError("hip_wmma::gemm_f32 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            if (qt == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                if (!hip_wmma::gemm_f16(w.x_f16, static_cast<const __half*>(mat.d_ptr), y_f32,
                                        T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                    throw CudaError("hip_wmma::gemm_f16 failed N=" + std::to_string(N) +
                                    " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                return;
            }
            // qt == 30 (BF16)
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                    x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            if (!hip_wmma::gemm_bf16(reinterpret_cast<const __nv_bfloat16*>(w.x_f16),
                                     static_cast<const __nv_bfloat16*>(mat.d_ptr), y_f32,
                                     T, N, K, N, 1.0f, w.stream, w.has_wmma)) {
                throw CudaError("hip_wmma::gemm_bf16 failed N=" + std::to_string(N) +
                                " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        // 2b. Quantized decode T = 1..3 (all 22 quantized formats via direct Q8_1 DP4A GEMV).
        if (T <= 3) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, w.rdna2_prefill)) {
                throw std::runtime_error("glimmer_gemv_q8_1 failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 3. Quantized verify (T = 4..16), Wide-32/64 suffix, and batched decode (T = 4..64):
        //    Native AMD Wave32 INT8 WMMA (gfx12 RDNA4 & gfx11 RDNA3/3.5; Wave32 DP4A fallback on RDNA2).
        if (T <= 16 || use_wide_dp4a(w, T) || (T <= 64 && (is_batched_decode || allow_tc16(w)))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (allow_tc16(w) &&
                hip_wmma::dispatch_int8(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream,
                                        allow_splitk ? w.kv_part_o : nullptr,
                                        allow_splitk ? w.kv_part_o_floats : 0u,
                                        allow_splitk ? w.splitk_counters : nullptr,
                                        w.sm_count)) {
                maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, w.rdna2_prefill)) {
                throw std::runtime_error("glimmer_gemv_q8_1 fallback failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        if (tiled_i8(w, mat, T, is_batched_decode)) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            rdna2::prompt::launch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            return;
        }

        // 4. Prefill T > 16: 32 MiB (2 x 16 MiB) Double-Buffered Tiled Unpack + GEMM!
        const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;

        // 4a. RDNA3 / RDNA3.5 / RDNA4 Wave32 WMMA prefill (zero rocBLAS!):
        //     Phase G2 fused on-the-fly dequant-to-LDS 128x128/128x256 BK=64 swizzled FP16 WMMA
        //     eliminates the global BF16 weight panel write+read round-trip on RP_Q4/RP_Q3/RP_Q2/IQ4_XS/K-quants/Q8_0!
        if (w.has_wmma) {
            static const int fused_pf_mode = []() {
                const char* e = std::getenv("GLIMMER_PREFILL_FUSED_WMMA");
                if (!e || !*e) return 2; // 2=auto: fused for T=64..128 (1 M-tile), tiled+L3 128x128 for T>128
                return std::atoi(e);
            }();
            const bool want_fused_pf = (fused_pf_mode == 1) || (fused_pf_mode == 2 && T <= 128);
            if (want_fused_pf && T >= 64 && hip_wmma::supports_prefill_fused_f16(qt, K)) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                if (hip_wmma::dispatch_prefill_fused_f16(qt, mat.d_ptr, w.x_f16, y_f32, K, N, T, nvfp4_s, w.stream)) {
                    return;
                }
            }
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 128) max_tile_rows &= ~127;
            else if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("BF16 tile unpack pool too small for K=" + std::to_string(K));
            }
            const float alpha = nvfp4_s;
            const bool time_pf_split = prof_ops_active && ev_pf0 && w.dev == 0 && prof_t_matches(T);
            for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__nv_bfloat16*>(w.tile_deq_buf);
                if (time_pf_split) cudaEventRecord(ev_pf0.get(), w.stream);
                if (!glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                    throw std::runtime_error("glimmer_dequant_tile_bf16 failed for qtype=" + std::to_string(qt));
                }
                if (time_pf_split) {
                    cudaEventRecord(ev_pf1.get(), w.stream);
                    cudaEventSynchronize(ev_pf1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                    op_stats[10].ms += ms;
                    op_stats[10].calls += 1;
                    op_stats[10].bytes += static_cast<double>(tile_n) * static_cast<double>(K) * 2.0;
                    cudaEventRecord(ev_pf0.get(), w.stream);
                }
                const hip_wmma::Bf16GemmCaller eff_caller =
                    is_batched_decode ? hip_wmma::Bf16GemmCaller::BatchedDecode : bf16_caller;
                if (!hip_wmma::gemm_bf16(x_bf16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, true,
                                         eff_caller, prefill_gemm_opt_enabled(), prefill_wmma_256x128_enabled())) {
                    throw CudaError("hip_wmma::gemm_bf16 tiled prefill failed qtype=" + std::to_string(qt));
                }
                if (time_pf_split) {
                    cudaEventRecord(ev_pf1.get(), w.stream);
                    cudaEventSynchronize(ev_pf1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                    op_stats[11].ms += ms;
                    op_stats[11].calls += 1;
                    op_stats[11].bytes += static_cast<double>(tile_n) * static_cast<double>(K) * 2.0;
                }
            }
            return;
        }

        // 4b. RDNA2 (gfx103x) FP16 tiled prefill (zero rocBLAS!).
        if (w.x_f16_fmt != ActBufFormat::Fp16) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.x_f16_fmt = ActBufFormat::Fp16;
            w.q8_1_valid = false;
        }
        int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__half)) /
                                             static_cast<size_t>(K));
        if (max_tile_rows >= 64) max_tile_rows &= ~63;
        else if (max_tile_rows >= 16) max_tile_rows &= ~15;
        if (max_tile_rows < 1) {
            throw std::runtime_error("FP16 tile unpack pool too small for K=" + std::to_string(K));
        }
        const float alpha = nvfp4_s;
        for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
            const int tile_n = std::min(max_tile_rows, N - row0);
            auto* panel = reinterpret_cast<__half*>(w.tile_deq_buf);
            if (!glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)) {
                throw std::runtime_error("glimmer_dequant_tile_fp16 failed for qtype=" + std::to_string(qt));
            }
            if (!hip_wmma::gemm_f16(w.x_f16, panel, y_f32 + row0, T, tile_n, K, N, alpha, w.stream, false)) {
                throw CudaError("hip_wmma::gemm_f16 tiled prefill failed qtype=" + std::to_string(qt));
            }
        }
    }

    // ---- Shared FFN Layer Helper (Hybrid CPU+GPU Overlap, Fused T=1..3 SwiGLU, TC16, and Prefill) ----

    void run_gpu_ffn_slice(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                           int T, int ff_dim, bool is_batched_decode) {
        const int H = model.cfg.n_embd;
        const bool can_fused_swiglu_gemv =
            !ref_f32_mode &&
            (T >= 1 && T <= 3 &&
             !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
             !lw.wffn_down.nvfp4_prepacked &&
             !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
             lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f);

        prof_op_cat = 3;
        if (can_fused_swiglu_gemv) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (direct_q8_dn) {
                if (!glimmer_gemv_ffn_swiglu_to_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_to_q8_1 failed on layer " + std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_ffn_swiglu_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_q8_1 failed on layer " + std::to_string(l));
                }
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms;
                op_stats[3].calls += 2;
                op_stats[3].bytes += btot;
                if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                    lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                    qtype_stats[lw.wffn_gate.qtype].ms += ms;
                    qtype_stats[lw.wffn_gate.qtype].calls += 2;
                    qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                } else if (btot > 0.0) {
                    const double wg = static_cast<double>(lw.wffn_gate.bytes) / btot;
                    const double wu = static_cast<double>(lw.wffn_up.bytes) / btot;
                    if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms * wg;
                        qtype_stats[lw.wffn_gate.qtype].calls += 1;
                        qtype_stats[lw.wffn_gate.qtype].bytes += static_cast<double>(lw.wffn_gate.bytes);
                    }
                    if (lw.wffn_up.qtype >= 0 && lw.wffn_up.qtype < 64) {
                        qtype_stats[lw.wffn_up.qtype].ms += ms * wu;
                        qtype_stats[lw.wffn_up.qtype].calls += 1;
                        qtype_stats[lw.wffn_up.qtype].bytes += static_cast<double>(lw.wffn_up.bytes);
                    }
                }
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                       w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream, w.rdna2_prefill)) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_q8 = w.q8_1_valid || (w.x_f16_fmt == ActBufFormat::Bf16);
        static const bool fuse_q8_epi_ffn =
            (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
             std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
        static const bool fuse_ffn_wmma = []() {
            const char* e = std::getenv("GLIMMER_FUSE_FFN_WMMA");
            return !(e && *e && std::atoi(e) == 0);
        }();
        const bool can_fuse_dn = fuse_q8_epi_ffn &&
                                 ((ff_dim & 31) == 0) &&
                                 (will_use_q8_1_proj(w, lw.wffn_down, T, is_batched_decode) ||
                                  tiled_i8(w, lw.wffn_down, T, is_batched_decode));
        static const int fuse_ffn_wmma_max_t = []() {
            const char* e = std::getenv("GLIMMER_FUSE_FFN_WMMA_T32");
            return (e && *e && std::atoi(e) != 0) ? 32 : 16;
        }();
        // Phase G3.1B / Phase 2: Single-launch fused W_gate + W_up -> SiLU(g)*u -> Q8_1 (default T=4..16; opt-in T<=32).
        if (fuse_ffn_wmma && can_fuse_dn && w.ffn_q8_1 != nullptr &&
            T >= 4 && T <= fuse_ffn_wmma_max_t && allow_tc16(w) &&
            hip_wmma::supports_ffn_fused_q8_1(lw.wffn_gate.qtype, lw.wffn_up.qtype, H, ff_dim)) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool time_ffn_w = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
            if (time_ffn_w) cudaEventRecord(ev_op0.get(), w.stream);
            if (hip_wmma::dispatch_ffn_swiglu_to_q8_1(
                    lw.wffn_gate.qtype, lw.wffn_up.qtype, lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                if (time_ffn_w) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                    op_stats[3].ms += ms;
                    op_stats[3].calls += 2;
                    op_stats[3].bytes += btot;
                    if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                        lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms;
                        qtype_stats[lw.wffn_gate.qtype].calls += 2;
                        qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                    } else if (btot > 0.0) {
                        const double wg_f = static_cast<double>(lw.wffn_gate.bytes) / btot;
                        const double wu_f = static_cast<double>(lw.wffn_up.bytes) / btot;
                        if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                            qtype_stats[lw.wffn_gate.qtype].ms += ms * wg_f;
                            qtype_stats[lw.wffn_gate.qtype].calls += 1;
                            qtype_stats[lw.wffn_gate.qtype].bytes += static_cast<double>(lw.wffn_gate.bytes);
                        }
                        if (lw.wffn_up.qtype >= 0 && lw.wffn_up.qtype < 64) {
                            qtype_stats[lw.wffn_up.qtype].ms += ms * wu_f;
                            qtype_stats[lw.wffn_up.qtype].calls += 1;
                            qtype_stats[lw.wffn_up.qtype].bytes += static_cast<double>(lw.wffn_up.bytes);
                        }
                    }
                    cudaEventRecord(ev_op0.get(), w.stream);
                }
                prof_op_cat = 4;
                if (!hip_wmma::dispatch_int8(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                             w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream,
                                             w.kv_part_o, w.kv_part_o_floats,
                                             w.splitk_counters, w.sm_count)) {
                    if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                           w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream)) {
                        throw std::runtime_error("glimmer_gemv_q8_1 down failed after fused FFN on layer " + std::to_string(l));
                    }
                }
                maybe_apply_nvfp4_scale(w, lw.wffn_down, w.branch, T);
                if (time_ffn_w) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        bool reuse_dn = false;
        // Sprint D: Prefill BF16 Fused wffn_up (SwiGLU -> BF16 directly into disjoint upper Arena B) + direct wffn_down!
        // Eliminates w.ffn_u FP32 write (156 MiB/layer) + k_swiglu_inplace (468 MiB/layer) + k_f32_to_bf16 (234 MiB/layer)!
        static const bool prefill_fuse_swiglu = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_FUSE_SWIGLU");
            return !(e && *e && std::atoi(e) == 0); // default on (0-ULP bitwise, +1.6..+1.8% ABBA; =0 rollback)
        }();
        static const int fused_pf_mode_ffn = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_FUSED_WMMA");
            return (!e || !*e) ? 2 : std::atoi(e);
        }();
        const bool up_uses_fused_f16 = ((fused_pf_mode_ffn == 1) || (fused_pf_mode_ffn == 2 && T <= 128)) &&
                                       hip_wmma::supports_prefill_fused_f16(lw.wffn_up.qtype, H);
        const bool dn_uses_fused_f16 = ((fused_pf_mode_ffn == 1) || (fused_pf_mode_ffn == 2 && T <= 128)) &&
                                       hip_wmma::supports_prefill_fused_f16(lw.wffn_down.qtype, ff_dim);
        const size_t branch_bytes = (static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float) + 255u) & ~size_t(255u);
        const size_t act_bf16_bytes = static_cast<size_t>(T) * static_cast<size_t>(ff_dim) * sizeof(__nv_bfloat16);
        const bool can_prefill_fuse_swiglu =
            prefill_fuse_swiglu && !ref_f32_mode && !can_fuse_dn && w.has_wmma &&
            T > 64 && !is_batched_decode &&
            !is_float_qtype(lw.wffn_up.qtype) && !is_float_qtype(lw.wffn_down.qtype) &&
            !up_uses_fused_f16 && !dn_uses_fused_f16 &&
            ((H & 31) == 0) && ((ff_dim & 31) == 0) &&
            (branch_bytes + act_bf16_bytes <= w.arena_b_bytes);
        const hip_wmma::Bf16GemmCaller ffn_caller =
            is_batched_decode ? hip_wmma::Bf16GemmCaller::BatchedDecode : hip_wmma::Bf16GemmCaller::TargetPrefill;
        if (can_prefill_fuse_swiglu) {
            project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.x_norm, x_bf16, T * H);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            auto* act_bf16 = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(w.branch) + branch_bytes);
            auto* panel = reinterpret_cast<__nv_bfloat16*>(w.tile_deq_buf);

            // 1. Tiled wffn_up with Fused SwiGLU(ffn_g, u) -> BF16 written directly to upper Arena B (act_bf16)!
            const bool time_up = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
            const bool time_pf_split = prof_ops_active && ev_pf0 && w.dev == 0 && prof_t_matches(T);
            if (time_up) cudaEventRecord(ev_op0.get(), w.stream);
            {
                int max_up_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) / static_cast<size_t>(H));
                if (max_up_rows >= 128) max_up_rows &= ~127;
                else if (max_up_rows >= 64) max_up_rows &= ~63;
                else if (max_up_rows >= 16) max_up_rows &= ~15;
                if (max_up_rows < 1) throw std::runtime_error("BF16 tile unpack pool too small for FFN up H=" + std::to_string(H));
                const float alpha_up = (lw.wffn_up.qtype == 40) ? lw.wffn_up.nvfp4_scale : 1.0f;
                for (int row0 = 0; row0 < ff_dim; row0 += max_up_rows) {
                    const int tile_n = std::min(max_up_rows, ff_dim - row0);
                    if (time_pf_split) cudaEventRecord(ev_pf0.get(), w.stream);
                    if (!glimmer_dequant_tile_bf16(lw.wffn_up.qtype, lw.wffn_up.d_ptr, panel, row0, tile_n, H, w.stream)) {
                        throw std::runtime_error("glimmer_dequant_tile_bf16 failed for fused FFN up qtype=" + std::to_string(lw.wffn_up.qtype));
                    }
                    if (time_pf_split) {
                        cudaEventRecord(ev_pf1.get(), w.stream);
                        cudaEventSynchronize(ev_pf1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                        op_stats[10].ms += ms;
                        op_stats[10].calls += 1;
                        op_stats[10].bytes += static_cast<double>(tile_n) * static_cast<double>(H) * 2.0;
                        cudaEventRecord(ev_pf0.get(), w.stream);
                    }
                    if (!hip_wmma::gemm_bf16_fused_swiglu_bf16(
                            x_bf16, panel, w.ffn_g + row0, act_bf16 + row0,
                            T, tile_n, H, ff_dim, alpha_up, w.stream,
                            hip_wmma::Bf16GemmCaller::TargetPrefill, prefill_wmma_256x128_enabled())) {
                        throw CudaError("hip_wmma::gemm_bf16_fused_swiglu_bf16 failed qtype=" + std::to_string(lw.wffn_up.qtype));
                    }
                    if (time_pf_split) {
                        cudaEventRecord(ev_pf1.get(), w.stream);
                        cudaEventSynchronize(ev_pf1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                        op_stats[11].ms += ms;
                        op_stats[11].calls += 1;
                        op_stats[11].bytes += static_cast<double>(tile_n) * static_cast<double>(H) * 2.0;
                    }
                }
            }
            if (time_up) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[3].ms += ms;
                op_stats[3].calls += 1;
                op_stats[3].bytes += static_cast<double>(lw.wffn_up.bytes);
                if (lw.wffn_up.qtype >= 0 && lw.wffn_up.qtype < 64) {
                    qtype_stats[lw.wffn_up.qtype].ms += ms;
                    qtype_stats[lw.wffn_up.qtype].calls += 1;
                    qtype_stats[lw.wffn_up.qtype].bytes += static_cast<double>(lw.wffn_up.bytes);
                }
                cudaEventRecord(ev_op0.get(), w.stream);
            }

            // 2. Tiled wffn_down reading act_bf16 directly (upper Arena B) -> writing w.branch (lower Arena B, disjoint)!
            prof_op_cat = 4;
            {
                int max_dn_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) / static_cast<size_t>(ff_dim));
                if (max_dn_rows >= 128) max_dn_rows &= ~127;
                else if (max_dn_rows >= 64) max_dn_rows &= ~63;
                else if (max_dn_rows >= 16) max_dn_rows &= ~15;
                if (max_dn_rows < 1) throw std::runtime_error("BF16 tile unpack pool too small for FFN down I=" + std::to_string(ff_dim));
                const float alpha_dn = (lw.wffn_down.qtype == 40) ? lw.wffn_down.nvfp4_scale : 1.0f;
                for (int row0 = 0; row0 < H; row0 += max_dn_rows) {
                    const int tile_n = std::min(max_dn_rows, H - row0);
                    if (time_pf_split) cudaEventRecord(ev_pf0.get(), w.stream);
                    if (!glimmer_dequant_tile_bf16(lw.wffn_down.qtype, lw.wffn_down.d_ptr, panel, row0, tile_n, ff_dim, w.stream)) {
                        throw std::runtime_error("glimmer_dequant_tile_bf16 failed for fused FFN down qtype=" + std::to_string(lw.wffn_down.qtype));
                    }
                    if (time_pf_split) {
                        cudaEventRecord(ev_pf1.get(), w.stream);
                        cudaEventSynchronize(ev_pf1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                        op_stats[10].ms += ms;
                        op_stats[10].calls += 1;
                        op_stats[10].bytes += static_cast<double>(tile_n) * static_cast<double>(ff_dim) * 2.0;
                        cudaEventRecord(ev_pf0.get(), w.stream);
                    }
                    if (!hip_wmma::gemm_bf16(act_bf16, panel, w.branch + row0, T, tile_n, ff_dim, H, alpha_dn, w.stream, true,
                                             hip_wmma::Bf16GemmCaller::TargetPrefill, prefill_gemm_opt_enabled(),
                                             prefill_wmma_256x128_enabled())) {
                        throw CudaError("hip_wmma::gemm_bf16 failed for fused FFN down qtype=" + std::to_string(lw.wffn_down.qtype));
                    }
                    if (time_pf_split) {
                        cudaEventRecord(ev_pf1.get(), w.stream);
                        cudaEventSynchronize(ev_pf1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
                        op_stats[11].ms += ms;
                        op_stats[11].calls += 1;
                        op_stats[11].bytes += static_cast<double>(tile_n) * static_cast<double>(ff_dim) * 2.0;
                    }
                }
            }
            if (time_up) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[4].ms += ms;
                op_stats[4].calls += 1;
                op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                    qtype_stats[lw.wffn_down.qtype].ms += ms;
                    qtype_stats[lw.wffn_down.qtype].calls += 1;
                    qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                }
            }
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            prof_op_cat = -1;
            return;
        }
        const bool ffn_gu_would_be_unsplit =
            !ref_f32_mode && fuse_ffn_wmma && can_fuse_dn && w.ffn_q8_1 != nullptr &&
            T >= 4 && T <= fuse_ffn_wmma_max_t && allow_tc16(w) &&
            hip_wmma::supports_ffn_fused_q8_1(
                glimmer_canonical_logical_qtype(lw.wffn_gate.qtype),
                glimmer_canonical_logical_qtype(lw.wffn_up.qtype), H, ff_dim);
        project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, is_batched_decode, !ffn_gu_would_be_unsplit, ffn_caller);
        project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, is_batched_decode, !ffn_gu_would_be_unsplit, ffn_caller);
        if (can_fuse_dn) {
            kernels::launch_swiglu_quant_q8_1(
                w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * ff_dim, false, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            reuse_dn = true;
        } else {
            kernels::k_swiglu_inplace<<<(((T * ff_dim + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                w.ffn_g, w.ffn_u, T * ff_dim);
        }
        prof_op_cat = 4;
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, reuse_dn, is_batched_decode, true, ffn_caller);
        prof_op_cat = -1;
    }

    static bool prefill_wmma_256x128_enabled() noexcept {
        static const bool en = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_WMMA_256X128");
            return !e || !*e || std::atoi(e) != 0; // default ON (0-ULP target prefill M>=1024 only; =0 rolls back)
        }();
        return en;
    }

    static bool prefill_gemm_opt_enabled() noexcept {
        static const bool en = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_GEMM_OPT");
            return !e || !*e || std::atoi(e) != 0; // default ON (0-ULP target prefill blocks<=96 only; =0 rolls back)
        }();
        return en;
    }

    static bool prefill_norm_bf16_enabled() noexcept {
        static const bool en = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_NORM_BF16");
            return !e || !*e || std::atoi(e) != 0; // default ON (0-ULP fused RMSNorm->BF16; =0 rolls back)
        }();
        return en;
    }

    static bool prefill_fuse_qkv_enabled() noexcept {
        static const bool en = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_FUSE_QKV");
            return !e || !*e || std::atoi(e) != 0; // default ON (0-ULP fused wq+wkv dual WMMA; =0 rolls back)
        }();
        return en;
    }

    static bool mat_uses_fused_f16_prefill(int qt, int K, int T) noexcept {
        static const int fused_pf_mode = []() {
            const char* e = std::getenv("GLIMMER_PREFILL_FUSED_WMMA");
            return (!e || !*e) ? 2 : std::atoi(e);
        }();
        const bool want = (fused_pf_mode == 1) || (fused_pf_mode == 2 && T <= 128);
        return want && T >= 64 && hip_wmma::supports_prefill_fused_f16(qt, K);
    }

    bool can_prefill_emit_bf16_attn(const DeviceWorkspace& w, int l, int T, bool is_batched_decode) const noexcept {
        if (!prefill_norm_bf16_enabled() || ref_f32_mode || !w.has_wmma || is_batched_decode || T <= 64) return false;
        const auto& cfg = model.cfg;
        if (l < 0 || l >= cfg.n_layers - 1) return false; // never skip w.x_norm on Layer 52 (last_layer_fast / TailNRaw)!
        const auto& lw = model.layers[l];
        if (will_use_q8_1_proj(w, lw.wq, T, false)) return false;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);
        auto ok_mat = [&](const GpuMatrix& m) noexcept {
            return m.d_ptr != nullptr && !is_float_qtype(m.qtype) && !mat_uses_fused_f16_prefill(m.qtype, m.n_in, T);
        };
        if (!ok_mat(lw.wq) || !ok_mat(lw.wgate)) return false;
        return kv_stacked ? ok_mat(lw.wkv) : (ok_mat(lw.wk) && ok_mat(lw.wv));
    }

    bool can_prefill_emit_bf16_ffn(const DeviceWorkspace& w, int l, int T, bool is_batched_decode) const noexcept {
        if (!prefill_norm_bf16_enabled() || ref_f32_mode || !w.has_wmma || is_batched_decode || T <= 64) return false;
        const auto& lw = model.layers[l];
        if (lw.host_ffn.active() || will_use_q8_1_proj(w, lw.wffn_gate, T, false)) return false;
        auto ok_mat = [&](const GpuMatrix& m) noexcept {
            return m.d_ptr != nullptr && !is_float_qtype(m.qtype) && !mat_uses_fused_f16_prefill(m.qtype, m.n_in, T);
        };
        return ok_mat(lw.wffn_gate) && ok_mat(lw.wffn_up);
    }

    // Phase 1 Prefill (0-ULP): Horizontally fused wq + wkv tiled dequant -> single 576-CTA BF16 WMMA dual-output GEMM!
    bool try_prefill_fused_wq_wkv(DeviceWorkspace& w, const GlimmerLayerWeights& lw, int T, bool is_batched_decode) {
        if (!prefill_fuse_qkv_enabled() || ref_f32_mode || is_batched_decode || !w.has_wmma || T < 128) return false;
        const int K = lw.wq.n_in;
        const int N0 = lw.wq.n_out;
        const int N1 = lw.wkv.n_out;
        if (lw.wkv.d_ptr == nullptr || lw.wkv.n_in != K || (K & 31) != 0 || (N0 & 127) != 0 || (N1 & 127) != 0) {
            return false;
        }
        if (is_float_qtype(lw.wq.qtype) || is_float_qtype(lw.wkv.qtype)) return false;
        if (mat_uses_fused_f16_prefill(lw.wq.qtype, K, T) || mat_uses_fused_f16_prefill(lw.wkv.qtype, K, T)) {
            return false;
        }
        const size_t total_panel_bytes = (static_cast<size_t>(N0) + static_cast<size_t>(N1)) *
                                         static_cast<size_t>(K) * sizeof(__nv_bfloat16);
        if (total_panel_bytes > w.tile_deq_panel_bytes) return false;

        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
        const bool time_pf_split = prof_ops_active && ev_pf0 && w.dev == 0 && prof_t_matches(T);
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);

        auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
        if (w.x_f16_fmt != ActBufFormat::Bf16) {
            kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(w.x_norm, x_bf16, T * K);
            w.x_f16_fmt = ActBufFormat::Bf16;
            w.q8_1_valid = false;
        }
        auto* panel = reinterpret_cast<__nv_bfloat16*>(w.tile_deq_buf);
        auto* panel1 = panel + static_cast<size_t>(N0) * static_cast<size_t>(K);

        if (time_pf_split) cudaEventRecord(ev_pf0.get(), w.stream);
        if (!glimmer_dequant_tile_bf16(lw.wq.qtype, lw.wq.d_ptr, panel, 0, N0, K, w.stream)) {
            throw std::runtime_error("fused wq+wkv dequant_tile_bf16 failed for wq qtype=" + std::to_string(lw.wq.qtype));
        }
        if (!glimmer_dequant_tile_bf16(lw.wkv.qtype, lw.wkv.d_ptr, panel1, 0, N1, K, w.stream)) {
            throw std::runtime_error("fused wq+wkv dequant_tile_bf16 failed for wkv qtype=" + std::to_string(lw.wkv.qtype));
        }
        if (time_pf_split) {
            cudaEventRecord(ev_pf1.get(), w.stream);
            cudaEventSynchronize(ev_pf1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
            op_stats[10].ms += ms;
            op_stats[10].calls += 2;
            op_stats[10].bytes += static_cast<double>(total_panel_bytes);
            cudaEventRecord(ev_pf0.get(), w.stream);
        }

        const float alpha0 = (lw.wq.qtype == 40) ? lw.wq.nvfp4_scale : 1.0f;
        const float alpha1 = (lw.wkv.qtype == 40) ? lw.wkv.nvfp4_scale : 1.0f;
        if (!hip_wmma::gemm_bf16_dual(x_bf16, panel, w.q, N0, w.k, N1, T, K, alpha0, alpha1, w.stream)) {
            throw CudaError("hip_wmma::gemm_bf16_dual failed for fused wq+wkv");
        }
        if (time_pf_split) {
            cudaEventRecord(ev_pf1.get(), w.stream);
            cudaEventSynchronize(ev_pf1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
            op_stats[11].ms += ms;
            op_stats[11].calls += 1;
            op_stats[11].bytes += static_cast<double>(total_panel_bytes);
        }
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            const double btot = static_cast<double>(lw.wq.bytes + lw.wkv.bytes);
            op_stats[0].ms += ms;
            op_stats[0].calls += 2;
            op_stats[0].bytes += btot;
            if (btot > 0.0) {
                const double fq = static_cast<double>(lw.wq.bytes) / btot;
                const double fk = static_cast<double>(lw.wkv.bytes) / btot;
                if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                    qtype_stats[lw.wq.qtype].ms += ms * fq;
                    qtype_stats[lw.wq.qtype].calls += 1;
                    qtype_stats[lw.wq.qtype].bytes += static_cast<double>(lw.wq.bytes);
                }
                if (lw.wkv.qtype >= 0 && lw.wkv.qtype < 64) {
                    qtype_stats[lw.wkv.qtype].ms += ms * fk;
                    qtype_stats[lw.wkv.qtype].calls += 1;
                    qtype_stats[lw.wkv.qtype].bytes += static_cast<double>(lw.wkv.bytes);
                }
            }
        }
        return true;
    }

    void run_ffn_and_post_norm(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool is_batched_decode,
                               bool emit_next_q8 = false, bool next_needs_x_norm = true,
                               bool emit_next_bf16 = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, l, lw, T, cfg.n_ff, is_batched_decode);
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w,
                    next_needs_x_norm ? w.x_norm : nullptr,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (emit_next_bf16) {
                kernels::launch_residual_rmsnorm_bf16(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w,
                    nullptr, reinterpret_cast<__nv_bfloat16*>(w.x_f16),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Bf16;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            return;
        }

        // Hybrid CPU+GPU overlapped FFN execution (2 private non-aliased slots!).
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;
        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        // 1. Kick off async D2H of normalized X on copy_out_stream.
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_x_ready.get(), w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_out_stream, w.ev_x_ready.get(), 0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.h_ffn_x[slot].get(), w.x_norm, x_bytes, cudaMemcpyDeviceToHost, w.copy_out_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_d2h_done.get(), w.copy_out_stream));

        // 2. Submit GPU FFN slice concurrently on w.stream while D2H + CPU FFN execute!
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }

        // 3. Wait for D2H X (and ensure previous H2D from h_ffn_y[slot] finished), then compute CPU FFN slice.
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_d2h_done.get()));
        if (w.slot_h2d_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_h2d_slot_done[slot].get()));
            w.slot_h2d_pending[slot] = false;
        }

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        p.a_act = nullptr; // Phase 2 quantizes act_mid safely per worker after barrier
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) {
            cpu_ffn_slice_worker(p, wid, nw);
        });

        // 4. Async H2D of Y_cpu into private d_y_cpu[slot] on copy_in_stream (after previous GPU read finished).
        if (w.slot_y_consumed_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_cpu_y_consumed[slot].get(), 0));
            w.slot_y_consumed_pending[slot] = false;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_done.get(), w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_slot_done[slot].get(), w.copy_in_stream));
        w.slot_h2d_pending[slot] = true;

        // 5. Sum Y_gpu + Y_cpu BEFORE post_ffw_norm (post_norm_eps = 1e-8f).
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_h2d_done.get(), 0));
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        if (emit_next_q8) {
            kernels::launch_residual_rmsnorm_q8_1(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_residual_rmsnorm(
                w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_cpu_y_consumed[slot].get(), w.stream));
        w.slot_y_consumed_pending[slot] = true;
    }

    // ---- Solo Attention Helper (All 6 KV Formats + Stacked wkv + Split-KV + TC Flash Prefill) ----

    void write_solo_kv_only(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int kv_cap, KvMode lkv, kernels::KvCacheFmt lfmt,
                            bool kv_stacked) {
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, nullptr, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream);
            return;
        }
        const dim3 g(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>(T));
        const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
        switch (lkv) {
            case KvMode::Q8_0:
                kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q5_0:
                kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_0:
                kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_1:
                kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::NvFp4:
                kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Fp16:
            default:
                kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
        }
    }

    void run_solo_attention(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int sw_win, int kv_cap,
                            KvMode lkv, kernels::KvCacheFmt lfmt, bool kv_stacked, float attn_scale,
                            const float* fused_attn_gate = nullptr,
                            kernels::Q81BlockRaw* fused_wo_q8 = nullptr,
                            bool* out_fused_gate_done = nullptr,
                            const uint16_t* d_tree_mask = nullptr,
                            const int32_t* d_tree_depth = nullptr) {
        if (out_fused_gate_done) *out_fused_gate_done = false;
        const auto& cfg = model.cfg;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);

        // 1. QK-norm + RoPE + KV write.
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, w.q, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream, true, d_tree_depth);
        } else {
            const dim3 g(static_cast<unsigned>(cfg.n_head + cfg.n_kv), static_cast<unsigned>(T));
            const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
            switch (lkv) {
                case KvMode::Q8_0:
                    kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q5_0:
                    kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_0:
                    kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Q4_1:
                    kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::NvFp4:
                    kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
                case KvMode::Fp16:
                default:
                    kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                    break;
            }
        }

        // 2. Attention compute (419-TFLOPS FA2 TC prefill / 16:1 GQA TC Split-K / fallbacks).
        const bool gqa16_std = (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128);
        const bool do_split = !ref_f32_mode && use_kv_split && w.kv_part_o != nullptr && T >= 1 && T <= kMaxDraft && gqa16_std;
        const int eff_kv_splits_t16 = (kv_splits_align && w.sm_count > 0)
                                          ? (kv_splits_t16_explicit
                                                 ? std::min(kv_splits_t16, w.sm_count)
                                                 : std::min(DeviceWorkspace::kMaxKvSplits, w.sm_count))
                                          : kv_splits_t16;
        const int eff_swa_t1  = kv_splits_swa_explicit ? std::min(DeviceWorkspace::kMaxKvSplits, kv_splits_swa) : std::min(kv_splits_t1, 8);
        const int eff_swa_t16 = kv_splits_swa_explicit ? std::min(DeviceWorkspace::kMaxKvSplits, kv_splits_swa) : std::min(eff_kv_splits_t16, 8);
        const int splits = (T == 1)
                               ? ((sw_win > 0 && sw_win <= 2048) ? eff_swa_t1 : kv_splits_t1)
                               : ((sw_win > 0 && sw_win <= 2048) ? eff_swa_t16 : eff_kv_splits_t16);
        const dim3 g1(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(splits));

        // 2a. RDNA3 / RDNA3.5 / RDNA4 Wave32 FP16 WMMA FlashAttention-2 (Prefill T > 16; v2 fuses attn_gate when not quantizing Q8_1!).
        const float* prefill_gate = (fused_wo_q8 == nullptr) ? fused_attn_gate : nullptr;
        if (!ref_f32_mode && T > 16 && gqa16_std && w.has_wmma &&
            hip_fa::launch_flash_prefill_wmma(
                static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, kv_cap, attn_scale, w.stream,
                prefill_gate, out_fused_gate_done, solo_cur_pos0,
                w.tile_deq_buf, w.tile_deq_pool_bytes)) {
            return;
        }

        // 2b. Wave32 FP16 WMMA Split-KV GQA-16 (T = 2..16 verify/decode; also mandatory for tree attention!).
        const bool want_wmma_split = !ref_f32_mode &&
                                     ((d_tree_mask != nullptr) || (attn_wmma_split_mode >= 2) ||
                                      (attn_wmma_split_mode == 1 && sw_win == 0));
        if (want_wmma_split && do_split && T >= 2 && w.has_wmma &&
            hip_fa::launch_flash_split_wmma(
                static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr,
                w.kv_part_o, w.kv_part_m, w.kv_part_l,
                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                sw_win, kv_cap, attn_scale, splits, w.stream, splits,
                d_tree_mask, d_tree_depth)) {
            kernels::launch_gqa_split_reduce(
                w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
            if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
            return;
        }
        if (d_tree_mask != nullptr) {
            throw std::runtime_error("Tree attention requested without supported WMMA split-KV path");
        }
        if (w.pa_scratch != nullptr && gqa16_std && (lkv == KvMode::Fp16 || lkv == KvMode::Q8_0)) {
            const int fmt = static_cast<int>(lfmt);
            if (do_split ? hip_pa::launch_split(fmt, w.q, ck_ptr, cv_ptr, w.attn_out, w.d_pos, T, cfg.n_kv, sw_win, kv_cap, attn_scale, w.pa_scratch,
                                                w.kv_part_o, w.kv_part_m, w.kv_part_l, hip_pa::splits(T, sw_win), 0, cfg.n_kv, w.stream)
                         : (T > 16 && T <= kMaxChunk &&
                            hip_pa::launch(fmt, w.q, ck_ptr, cv_ptr, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap,
                                           attn_scale, w.pa_scratch, w.stream)))
                return;
        }

        // Wave32 can keep the four query fragments per lane in registers. Preserve
        // the existing K/V staging, causal and sliding-window masks and FP32 softmax.
        if (w.rdna2_prefill && T > 64 && gqa16_std) {
            const dim3 grid((T + 3) / 4, 2 * cfg.n_kv);
            if (lkv == KvMode::Fp16) {
                kernels::k_gqa_flash_prefill<true><<<grid, 256, 0, w.stream>>>(
                    w.q, w.cache_k[l], w.cache_v[l], w.attn_out, w.d_pos, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                return;
            }
            if (lkv == KvMode::NvFp4) {
                kernels::k_gqa_flash_prefill_qad<true, true><<<grid, 256, 0, w.stream>>>(
                    w.q, reinterpret_cast<const uint8_t*>(w.cache_k8[l]),
                    reinterpret_cast<const uint8_t*>(w.cache_v8[l]), w.attn_out, w.d_pos, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                return;
            }
        }

        switch (lkv) {
            case KvMode::Q8_0: {
                if (!ref_f32_mode && enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q5_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (!ref_f32_mode && enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (!ref_f32_mode && enable_kv_flash_fp32 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_1: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (!ref_f32_mode && T > 16) {
                    kernels::launch_gqa_flash_prefill_q4_1(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q4_1_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::NvFp4: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (!ref_f32_mode && T > 16) {
                    kernels::launch_gqa_flash_prefill_nvfp4(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, 7, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Fp16:
            default: {
                if (!ref_f32_mode && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill<><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream,
                        nullptr, nullptr, nullptr, fused_attn_gate, fused_wo_q8);
                    if (out_fused_gate_done && fused_attn_gate != nullptr) *out_fused_gate_done = true;
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
        }
    }

    // ---- Emit Logits (Persistent Fused Top-1/Top-64 vs Raw Softcapped) ----

    // Stateless, HIP-Graph-safe predicate deciding whether AllRawUnscaled emits exact Top-64 directly into w.topk_part (splits=1).
    // CONTRACT: When true (GLIMMER_FUSE_LM_TOPK=1), emit_target_logits(LogitMode::AllRawUnscaled) repurposes w.logits as
    // LmCand partial scratch and writes final Top-64 directly into w.topk_part; callers MUST check can_use_fused_lm_top64()
    // and read w.topk_part (never w.logits) when true. Any caller requiring raw FP32 w.logits must use AllRaw / TailNRaw.
    bool can_use_fused_lm_top64(const DeviceWorkspace& w, int logit_rows) const noexcept {
        if (!fuse_lm_topk || ref_f32_mode || !allow_tc16(w) || logit_rows < 4 || logit_rows > 16) return false;
        if (w.logits == nullptr || w.topk_part == nullptr) return false;
        const auto& cfg = model.cfg;
        if (!hip_wmma::supports_lm_head_fused_qtype(model.output_weight.qtype, cfg.n_embd)) return false;
        const size_t avail_b = static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
        const size_t per_group = static_cast<size_t>(logit_rows) * 64u * sizeof(hip_wmma::detail::LmCand);
        return per_group > 0u && avail_b >= per_group;
    }

    void emit_target_logits(DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode = false, bool use_solo_argmax = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw ||
                               logit_mode == LogitMode::AllRawUnscaled ||
                               logit_mode == LogitMode::AllGreedyArgmax);
        const bool tail_n = (logit_mode == LogitMode::TailNRaw);
        const int logit_rows = all_rows
                                   ? std::min(T, max_logit_rows)
                                   : (tail_n ? std::min({T, std::max(1, logit_tail_n), max_logit_rows}) : 1);
        const int row_start = T - logit_rows;
        const float* logit_x = w.x_norm + static_cast<size_t>(row_start) * static_cast<size_t>(H);
        const bool reuse_lm_q8 = (row_start == 0) && w.q8_1_valid;

        const bool want_fused_argmax =
            fuse_lm_topk && !ref_f32_mode && allow_tc16(w) &&
            logit_rows >= 4 && logit_rows <= 16 && w.logits != nullptr &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) &&
            hip_wmma::supports_lm_head_fused_qtype(model.output_weight.qtype, H);
        const bool want_fused_top64 =
            (logit_mode == LogitMode::AllRawUnscaled) && can_use_fused_lm_top64(w, logit_rows);

        if (want_fused_argmax || want_fused_top64) {
            const bool time_lm = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(logit_rows);
            if (time_lm) cudaEventRecord(ev_op0.get(), w.stream);
            if (!reuse_lm_q8) {
                glimmer_quantize_q8_1(logit_x, w.q8_1, H, logit_rows, w.stream);
                w.q8_1_valid = (row_start == 0);
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const size_t scratch_b = static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
            bool ok = false;
            if (want_fused_argmax) {
                int32_t* out_ids = (is_batched_decode && !use_solo_argmax) ? w.d_batch_argmax : w.argmax_ids;
                ok = hip_wmma::dispatch_lm_head_argmax(
                    model.output_weight.qtype, model.output_weight.d_ptr, w.q8_1,
                    w.logits, scratch_b, out_ids,
                    H, cfg.vocab_size, logit_rows, cfg.logit_scale, cfg.logit_softcap, w.sm_count, w.stream);
            } else {
                ok = hip_wmma::dispatch_lm_head_top64(
                    model.output_weight.qtype, model.output_weight.d_ptr, w.q8_1,
                    w.logits, scratch_b, w.topk_part,
                    H, cfg.vocab_size, logit_rows, cfg.logit_scale, cfg.logit_softcap, w.sm_count, w.stream);
            }
            if (ok) {
                if (time_lm) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[5].ms += ms;
                    op_stats[5].calls += 1;
                    op_stats[5].bytes += static_cast<double>(model.output_weight.bytes);
                    if (model.output_weight.qtype >= 0 && model.output_weight.qtype < 64) {
                        qtype_stats[model.output_weight.qtype].ms += ms;
                        qtype_stats[model.output_weight.qtype].calls += 1;
                        qtype_stats[model.output_weight.qtype].bytes += static_cast<double>(model.output_weight.bytes);
                    }
                }
                return;
            }
            if (want_fused_top64) {
                throw std::runtime_error("emit_target_logits: dispatch_lm_head_top64 failed");
            }
        }

        prof_op_cat = 5;
        project(w, model.output_weight, logit_x, w.logits, logit_rows, reuse_lm_q8, is_batched_decode);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = (is_batched_decode && !use_solo_argmax) ? w.d_batch_argmax : w.argmax_ids;
            kernels::launch_logits_epilogue_argmax(
                w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap, w.stream);
        } else if (logit_mode != LogitMode::AllRawUnscaled) {
            const int total = logit_rows * cfg.vocab_size;
            kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                w.logits, total, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    bool next_lm_wants_q8_1(const DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw ||
                               logit_mode == LogitMode::AllRawUnscaled ||
                               logit_mode == LogitMode::AllGreedyArgmax);
        const bool tail_n = (logit_mode == LogitMode::TailNRaw);
        if (tail_n) {
            const int lr = std::min({T, std::max(1, logit_tail_n), max_logit_rows});
            if (lr != T) return false;
            return will_use_q8_1_proj(w, model.output_weight, lr, is_batched_decode);
        }
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? std::min(T, max_logit_rows) : 1;
        if (logit_rows != T) return false;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return false;
        }
        return will_use_q8_1_proj(w, model.output_weight, logit_rows, is_batched_decode);
    }

    // ---- Solo Forward Pass ----

    void forward_target_body(int T, LogitMode logit_mode, bool capture_taps,
                             const uint16_t* d_tree_mask = nullptr,
                             const int32_t* d_tree_depth = nullptr) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(ws[0], model.layers[0].wq, T, false)) {
            const bool l0_all_q8 = layer_attn_all_q8_1(ws[0], 0, T, false);
            kernels::launch_rmsnorm_q8_1(
                ws[0].res, model.layers[0].attn_norm.d_ptr, l0_all_q8 ? nullptr : ws[0].x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(ws[0].q8_1), T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else if (can_prefill_emit_bf16_attn(ws[0], 0, T, false)) {
            kernels::launch_rmsnorm_bf16(
                ws[0].res, model.layers[0].attn_norm.d_ptr, nullptr,
                reinterpret_cast<__nv_bfloat16*>(ws[0].x_f16), T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Bf16;
        } else {
            kernels::launch_rmsnorm(
                ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps, ws[0].stream);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        bool last_layer_fast_done = false;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                if (stage_h2d_pending) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                    stage_h2d_pending = false;
                }
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res.get(), ws[0].res, bytes,
                                                   cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res.get(), bytes,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[1].get(), ws[1].stream));
                stage_h2d_dev = 1;
                stage_h2d_pending = true;
                if (will_use_q8_1_proj(ws[1], lw.wq, T, false)) {
                    kernels::launch_rmsnorm_q8_1(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(ws[1].q8_1), T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_rmsnorm(
                        ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, ws[1].stream);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            // Skip unread final-layer attention output & FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    project(w, lw.wv, w.x_norm, w.v, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                break;
            }
            // Phase 5A: Final-Chunk Layer-52 Fast Path (strictly LastRaw / LastGreedyArgmax, never AllRaw/TailNRaw).
            // Writes all T KV rows, then computes Q/Gate/Attn/Wo/FFN on final row (T-1) ONLY (T=1)!
            static const bool last_layer_fast = []() {
                const char* e = std::getenv("GLIMMER_LAST_LAYER_FAST");
                return !(e && e[0] == '0');
            }();
            if (last_layer_fast && last_layer && !is_tap_layer && !ref_f32_mode &&
                !lw.host_ffn.active() && !w.q8_1_valid && T > 64 &&
                (logit_mode == LogitMode::LastRaw || logit_mode == LogitMode::LastGreedyArgmax)) {
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, false, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, false, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    project(w, lw.wv, w.x_norm, w.v, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);

                const float* x_last = w.x_norm + static_cast<size_t>(T - 1) * static_cast<size_t>(H);
                const float* res_last = w.res + static_cast<size_t>(T - 1) * static_cast<size_t>(H);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, lw.wq, x_last, w.q, 1, false);
                project(w, lw.wgate, x_last, w.attn_gate, 1, true);
                if (kv_stacked) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.k, w.k + static_cast<size_t>(T - 1) * static_cast<size_t>(2 * kv_dim),
                        static_cast<size_t>(2 * kv_dim) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.k, w.k + static_cast<size_t>(T - 1) * static_cast<size_t>(kv_dim),
                        static_cast<size_t>(kv_dim) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.v, w.v + static_cast<size_t>(T - 1) * static_cast<size_t>(kv_dim),
                        static_cast<size_t>(kv_dim) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                }
                kernels::k_add_int<<<1, 1, 0, w.stream>>>(w.d_pos, T - 1);
                bool fg_done = false;
                run_solo_attention(w, l, lw, 1, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale,
                                   nullptr, nullptr, &fg_done);
                kernels::k_add_int<<<1, 1, 0, w.stream>>>(w.d_pos, -(T - 1));
                if (!fg_done) {
                    kernels::k_attn_gate<<<(q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, q_dim);
                }
                project(w, lw.wo, w.attn_out, w.branch, 1, false);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, res_last, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                const bool ffn_in_q8 = will_use_q8_1_proj(w, lw.wffn_gate, 1, false);
                if (ffn_in_q8) {
                    const bool ffn_all_q8 = layer_ffn_all_q8_1(w, l, 1, false);
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                        ffn_all_q8 ? nullptr : w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        1, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        1, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool emit_next_q8 = next_lm_wants_q8_1(w, 1, logit_mode, false);
                run_ffn_and_post_norm(w, l, lw, 1, model.output_norm.d_ptr,
                                      /*is_batched_decode=*/false, emit_next_q8, !emit_next_q8);
                last_layer_fast_done = true;
                break;
            }

            // Q, K+V (stacked Q8_0 or split), Gate projections.
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            if (false && allow_tc16(w) && T >= 4 && T <= 16) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                 else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms; op_stats[0].calls += 4; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += 4; qtype_stats[12].bytes += btot;
                }
            } else if (!ref_f32_mode && kv_stacked && T >= 1 && T <= 3 &&
                       !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                       !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                       lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                const bool time_qkvg = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
                if (time_qkvg) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool ok_qkvg = glimmer_gemv_qkvg_q8_1(
                    lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                    lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                    lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                    w.q8_1, lw.wq.n_in, T, w.stream);
                if (ok_qkvg && time_qkvg) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wkv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms;
                    op_stats[0].calls += 3;
                    op_stats[0].bytes += btot;
                    if (btot > 0.0) {
                        const GpuMatrix* ms_arr[3] = {&lw.wq, &lw.wkv, &lw.wgate};
                        for (const GpuMatrix* m : ms_arr) {
                            if (m->qtype >= 0 && m->qtype < 64) {
                                qtype_stats[m->qtype].ms += ms * (static_cast<double>(m->bytes) / btot);
                                qtype_stats[m->qtype].calls += 1;
                                qtype_stats[m->qtype].bytes += static_cast<double>(m->bytes);
                            }
                        }
                    }
                } else if (!ok_qkvg) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (kv_stacked) {
                static const bool fuse_q_gate = []() {
                    const char* e = std::getenv("GLIMMER_FUSE_Q_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                bool qg_done = false;
                if (!ref_f32_mode && fuse_q_gate && T >= 4 && T <= 16 && allow_tc16(w) &&
                    lw.wq.n_in == lw.wgate.n_in &&
                    !lw.wq.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                    lw.wq.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f &&
                    hip_wmma::supports_pair_grid_int8(lw.wq.qtype, lw.wgate.qtype, lw.wq.n_in)) {
                    const bool time_qg = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
                    if (time_qg) cudaEventRecord(ev_op0.get(), w.stream);
                    if (!reuse_in_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    }
                    qg_done = hip_wmma::dispatch_pair_grid_int8(
                        lw.wq.qtype, lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.qtype, lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream,
                        w.kv_part_o, w.kv_part_o_floats);
                    if (qg_done && time_qg) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wq.bytes + lw.wgate.bytes);
                        op_stats[0].ms += ms;
                        op_stats[0].calls += 2;
                        op_stats[0].bytes += btot;
                        if (lw.wq.qtype == lw.wgate.qtype && lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                            qtype_stats[lw.wq.qtype].ms += ms;
                            qtype_stats[lw.wq.qtype].calls += 2;
                            qtype_stats[lw.wq.qtype].bytes += btot;
                        } else if (btot > 0.0) {
                            const double fq = static_cast<double>(lw.wq.bytes) / btot;
                            const double fg = static_cast<double>(lw.wgate.bytes) / btot;
                            if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                                qtype_stats[lw.wq.qtype].ms += ms * fq;
                                qtype_stats[lw.wq.qtype].calls += 1;
                                qtype_stats[lw.wq.qtype].bytes += static_cast<double>(lw.wq.bytes);
                            }
                            if (lw.wgate.qtype >= 0 && lw.wgate.qtype < 64) {
                                qtype_stats[lw.wgate.qtype].ms += ms * fg;
                                qtype_stats[lw.wgate.qtype].calls += 1;
                                qtype_stats[lw.wgate.qtype].bytes += static_cast<double>(lw.wgate.bytes);
                            }
                        }
                    }
                }
                if (qg_done) {
                    project(w, lw.wkv, w.x_norm, w.k, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                } else if (try_prefill_fused_wq_wkv(w, lw, T, false)) {
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                } else {
                    const bool reuse_in_act = reuse_in_q8 || (w.x_f16_fmt == ActBufFormat::Bf16);
                    const bool qg_would_be_unsplit =
                        !ref_f32_mode && fuse_q_gate && T >= 4 && T <= 16 && allow_tc16(w) &&
                        lw.wq.n_in == lw.wgate.n_in &&
                        !lw.wq.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                        lw.wq.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f &&
                        (glimmer_canonical_logical_qtype(lw.wq.qtype) ==
                             glimmer_canonical_logical_qtype(lw.wgate.qtype) ||
                         lw.wq.n_out <= 512 || lw.wgate.n_out <= 512) &&
                        hip_wmma::supports_pair_grid_int8(
                            glimmer_canonical_logical_qtype(lw.wq.qtype),
                            glimmer_canonical_logical_qtype(lw.wgate.qtype), lw.wq.n_in);
                    project(w, lw.wq, w.x_norm, w.q, T, reuse_in_act, false, !qg_would_be_unsplit, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    project(w, lw.wkv, w.x_norm, w.k, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true, false, !qg_would_be_unsplit, hip_wmma::Bf16GemmCaller::TargetPrefill);
                }
            } else {
                const bool reuse_in_act = reuse_in_q8 || (w.x_f16_fmt == ActBufFormat::Bf16);
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_act, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                project(w, lw.wk, w.x_norm, w.k, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                project(w, lw.wv, w.x_norm, w.v, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
            }

            static const bool fuse_q8_epi =
                (std::getenv("GLIMMER_FUSE_Q8_EPI") == nullptr ||
                 std::atoi(std::getenv("GLIMMER_FUSE_Q8_EPI")) != 0);
            static const bool fuse_reduce_q8 = []() {
                const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8");
                return !(e && e[0] == '0');
            }();
            static const bool fuse_reduce_q8_t1 = []() {
                const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8_T1");
                return e && e[0] == '1';
            }();
            const bool can_fuse_wo = fuse_q8_epi && ((q_dim & 31) == 0) &&
                                     will_use_q8_1_proj(w, lw.wo, T, false);
            const bool want_direct_reduce = fuse_reduce_q8 && can_fuse_wo && cfg.head_dim <= 128 &&
                                            (T >= 2 || fuse_reduce_q8_t1);
            const bool want_prefill_fused_gate = !ref_f32_mode && T > 16 && !can_fuse_wo;
            bool fused_gate_done = false;
            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(T);
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale,
                               (want_direct_reduce || want_prefill_fused_gate) ? w.attn_gate : nullptr,
                               want_direct_reduce ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                               &fused_gate_done, d_tree_mask, d_tree_depth);

            bool reuse_wo = false;
            if (fused_gate_done && want_direct_reduce) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else if (fused_gate_done) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (can_fuse_wo) {
                kernels::launch_attn_gate_quant_q8_1(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);

            // Post-attention norm (post_norm_eps = 1e-8f) + FFN pre-norm (rms_eps = 1e-5f) + fused Q8_1 or BF16!
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, T, false);
            if (ffn_in_q8) {
                const bool ffn_all_q8 = layer_ffn_all_q8_1(w, l, T, false);
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                    ffn_all_q8 ? nullptr : w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (can_prefill_emit_bf16_ffn(w, l, T, false)) {
                kernels::launch_residual_rmsnorm_bf16(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                    nullptr, reinterpret_cast<__nv_bfloat16*>(w.x_f16),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Bf16;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN (hybrid CPU+GPU overlap or fused SwiGLU GEMV or TC16/prefill) + post-FFN norm (1e-8f) + fused Q8_1 or BF16!
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, T, logit_mode, false)
                           : (!cross && will_use_q8_1_proj(w, model.layers[l + 1].wq, T, false));
            const bool next_all_q8 = emit_next_q8 &&
                                     (last_layer ? true : layer_attn_all_q8_1(w, l + 1, T, false));
            const bool emit_next_bf16 = !emit_next_q8 && !last_layer && !cross &&
                                        can_prefill_emit_bf16_attn(w, l + 1, T, false);
            run_ffn_and_post_norm(w, l, lw, T, next_w, /*is_batched_decode=*/false, emit_next_q8, !next_all_q8, emit_next_bf16);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDeviceToDevice, w.stream));
                } else if (tap_pinned) {
                    // Opt-in pinned-host bounce (#90) avoiding slow/stalling cudaMemcpyDefault on NODE topologies.
                    const size_t t_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                    if (stage_h2d_pending) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(stage_h2d_dev));
                        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[stage_h2d_dev].get()));
                        stage_h2d_pending = false;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_stage_res.get(), w.res, t_bytes, cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        h_stage_res.get(), static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyHostToDevice, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_stage_h2d[model.draft_device].get(), tw.stream));
                    stage_h2d_dev = model.draft_device;
                    stage_h2d_pending = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            emit_target_logits(ws[td], last_layer_fast_done ? 1 : T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
            }
            std::string err;
            if (!forward_paged_embeddings_slot(0, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged embedding ingest failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        note_target_kv_write(pos0, T);
        struct SoloPos0Guard {
            int& slot;
            explicit SoloPos0Guard(int& s, int v) noexcept : slot(s) { slot = v; }
            ~SoloPos0Guard() noexcept { slot = -1; }
        } pos0_guard(solo_cur_pos0, pos0);
        forward_target_body(T, logit_mode, capture_taps);
    }

    // Zero-sync device-direct target verify for solo DFlash-2 (reads ws[0].df_ids directly on GPU!).
    void forward_target_from_df_ids(int T, int pos0, LogitMode logit_mode, bool capture_taps,
                                    bool use_tree = false) {
        const int H = model.cfg.n_embd;
        auto& w = ws[0];
        const uint16_t* d_tmask  = (use_tree && w.d_tree_meta != nullptr) ? &w.d_tree_meta->mask[0]  : nullptr;
        const int32_t*  d_tdepth = (use_tree && w.d_tree_meta != nullptr) ? &w.d_tree_meta->depth[0] : nullptr;
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target_from_df_ids while batch slots are active");
            }
            std::string err;
            if (!prepare_slot_pages(0, pos0, T, err)) {
                throw std::runtime_error("Paged solo forward_target_from_df_ids page prep failed: " + err);
            }
            if (batch_swa_cap > 0 && T > 0) {
                const int64_t evicted = static_cast<int64_t>(pos0) + T - batch_swa_cap;
                if (evicted > target_swa_oldest) target_swa_oldest = evicted;
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, pos0);
            const bool use_w16_solo = attn_split_w16 && w.has_wmma &&
                                      (use_tree || paged_wmma_split_mode >= 2) && T >= 5 && T <= 16;
            const int grp_sz_solo = use_w16_solo ? 16 : 4;
            const int n_groups = (T + grp_sz_solo - 1) / grp_sz_solo;
            auto run_paged_df = [&]() {
                kernels::k_fill_solo_paged_meta<<<1, 32, 0, w.stream>>>(
                    w.d_pos, w.d_slot_ids, w.d_slot_pos,
                    w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len, 0, T, grp_sz_solo);
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.df_ids, w.res,
                    T, H, model.cfg.vocab_size, w.stream, /*rms_norm=*/true, model.cfg.rms_eps);
                forward_paged_body(T, w.d_slot_ids, w.d_slot_pos, logit_mode, capture_taps,
                                   /*is_batched_decode=*/true, /*n_attn_groups=*/n_groups,
                                   /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                                   /*prefer_allrows_attn=*/false, /*use_solo_argmax=*/true,
                                   /*max_attn_group_len=*/grp_sz_solo, d_tmask, d_tdepth);
            };
            if (!prof_ops_active && !has_cpu_ffn && T == kMaxDraft && capture_taps) {
                if (use_tree) {
                    if (logit_mode == LogitMode::AllGreedyArgmax) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_greedy_tree,
                                                 graph_paged_solo_greedy_tree_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    } else if (logit_mode == LogitMode::AllRaw) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw_tree,
                                                 graph_paged_solo_raw_tree_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    } else if (logit_mode == LogitMode::AllRawUnscaled) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw_unsc_tree,
                                                 graph_paged_solo_raw_unsc_tree_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    }
                } else {
                    if (logit_mode == LogitMode::AllGreedyArgmax) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_greedy_df,
                                                 graph_paged_solo_greedy_df_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    } else if (logit_mode == LogitMode::AllRaw) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw_df,
                                                 graph_paged_solo_raw_df_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    } else if (logit_mode == LogitMode::AllRawUnscaled) {
                        if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw_df_unsc,
                                                 graph_paged_solo_raw_df_unsc_state, run_paged_df, nullptr, true)) {
                            return;
                        }
                    }
                }
            }
            run_paged_df();
            return;
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, pos0);
        note_target_kv_write(pos0, T);
        auto run_target_df = [&]() {
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.df_ids, w.res,
                T, H, model.cfg.vocab_size, w.stream, /*rms_norm=*/true, model.cfg.rms_eps);
            forward_target_body(T, logit_mode, capture_taps, d_tmask, d_tdepth);
        };
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && T == kMaxDraft && capture_taps) {
            if (use_tree) {
                if (logit_mode == LogitMode::AllGreedyArgmax) {
                    if (run_or_capture_graph(0, w.stream, graph_greedy_taps_tree,
                                             graph_greedy_taps_tree_state, run_target_df, nullptr, true)) {
                        return;
                    }
                } else if (logit_mode == LogitMode::AllRaw) {
                    if (run_or_capture_graph(0, w.stream, graph_raw_taps_tree,
                                             graph_raw_taps_tree_state, run_target_df, nullptr, true)) {
                        return;
                    }
                } else if (logit_mode == LogitMode::AllRawUnscaled) {
                    if (run_or_capture_graph(0, w.stream, graph_raw_unsc_taps_tree,
                                             graph_raw_unsc_taps_tree_state, run_target_df, nullptr, true)) {
                        return;
                    }
                }
            } else {
                if (logit_mode == LogitMode::AllGreedyArgmax) {
                    if (run_or_capture_graph(0, w.stream, graph_greedy_taps_df,
                                             graph_greedy_taps_df_state, run_target_df, nullptr, true)) {
                        return;
                    }
                } else if (logit_mode == LogitMode::AllRaw) {
                    if (run_or_capture_graph(0, w.stream, graph_raw_taps_df,
                                             graph_raw_taps_df_state, run_target_df, nullptr, true)) {
                        return;
                    }
                } else if (logit_mode == LogitMode::AllRawUnscaled) {
                    if (run_or_capture_graph(0, w.stream, graph_raw_taps_df_unsc,
                                             graph_raw_taps_df_unsc_state, run_target_df, nullptr, true)) {
                        return;
                    }
                }
            }
        }
        run_target_df();
    }

    void forward_target(const int32_t* token_ids, int T, int pos0,
                        LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target while batch slots are active");
            }
            std::string err;
            if (!forward_paged_tokens_slot(0, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged solo forward failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        const int H = model.cfg.n_embd;
        static const bool gpu_emb_prefill = []() {
            const char* e = std::getenv("GLIMMER_GPU_EMBED_PREFILL");
            return !(e && e[0] == '0');
        }();
        const int gpu_emb_cap = gpu_emb_prefill ? std::max(kMaxChunk, kMaxSoloVerify) : kMaxSoloVerify;
        const bool gpu_emb = can_gpu_embed() && model.num_gpus == 1 && T <= gpu_emb_cap;
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (can_small_copy() && T <= kMaxSoloVerify && h_tok_ids.dev_ptr() && h_solo_pos.dev_ptr()) {
                h_solo_pos.get()[0] = pos0;
                small_copy_h2d_async(
                    ws[0].stream,
                    kernels::SmallCopyOp{ws[0].d_pos, h_solo_pos.dev_ptr(), static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{ws[0].d_tok_ids, h_tok_ids.dev_ptr(),
                                         static_cast<uint32_t>(static_cast<size_t>(T) * sizeof(int32_t))},
                    {}, {}, 2);
            } else {
                kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                                   static_cast<size_t>(T) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, ws[0].stream));
            }
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                               static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }
        note_target_kv_write(pos0, T);

        auto run_target = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, ws[0].d_tok_ids, ws[0].res,
                    T, H, model.cfg.vocab_size, ws[0].stream, /*rms_norm=*/true, model.cfg.rms_eps,
                    /*exact_f64=*/(T > kMaxSoloVerify));
            }
            forward_target_body(T, logit_mode, capture_taps);
        };

        // Per-width CUDA Graphs for W in {1, 2, 4, 8, 16, 32, 64} (single GPU, no CPU FFN split, not profiling).
        solo_cur_pos0 = -1; // never bake host pos0 into a captured graph
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0) {
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool is_raw_unsc_mode = (T > 1 && logit_mode == LogitMode::AllRawUnscaled && capture_taps);
            const bool warm_lt = (T >= 16);
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                cudaGraph_t* raw_out = (capture_taps && T == kMaxDraft) ? &graph_verify16_raw : nullptr;
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, raw_out, warm_lt)) {
                    return;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, nullptr, warm_lt)) {
                    return;
                }
            } else if (is_raw_unsc_mode) {
                if (run_or_capture_graph(0, ws[0].stream, graph_raw_unsc_taps[gidx],
                                         graph_raw_unsc_taps_state[gidx], run_target, nullptr, warm_lt)) {
                    return;
                }
            }
        }
        struct SoloPos0Guard {
            int& slot;
            explicit SoloPos0Guard(int& s, int v) noexcept : slot(s) { slot = v; }
            ~SoloPos0Guard() noexcept { slot = -1; }
        } pos0_guard(solo_cur_pos0, pos0);
        run_target();
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || paged_batch_active || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * rb;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            const size_t add_est = (need_bytes * 2u > prev) ? (need_bytes * 2u - prev) : 0u;
            if (add_est > 0 && !repacked_entries.empty()) {
                size_t cur_free = 0, cur_tot = 0;
                if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&cur_free, &cur_tot) == cudaSuccess) {
                    const size_t floor_b = w.is_uma ? (2ull << 30) : (512ull << 20);
                    if (cur_free < add_est + floor_b) {
                        evict_repacked_for_vram(d, add_est + floor_b - cur_free);
                    }
                }
            }
            bool ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            if (!ok && !repacked_entries.empty()) {
                evict_repacked_for_vram(d, std::max<size_t>(add_est * 2u, 512ull << 20));
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            if (!ok) {
                throw std::runtime_error("HIP VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes += (now - prev);
            rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
        }
        kv_mapped_tokens = target_tokens;
    }

    // ---- Penalties & Verification Helpers ----

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) throw std::overflow_error("penalty entry count exceeds launch range");
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) throw std::overflow_error("penalty buffer capacity exceeds launch range");
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids)  cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids  = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    void ensure_pen_row_params(int td, int n_rows) {
        if (n_rows <= pen_param_cap && d_pen_rep && d_pen_freq && d_pen_pres) return;
        const int new_cap = std::max({16, n_rows, pen_param_cap * 2});
        const size_t bytes = static_cast<size_t>(new_cap) * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaFloatGuard {
            float* p = nullptr;
            ~CudaFloatGuard() { if (p) cudaFree(p); }
            float* release() { float* out = p; p = nullptr; return out; }
        };
        CudaFloatGuard nr, nf, np;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nf.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&np.p, bytes));
        if (d_pen_rep)  cudaFree(d_pen_rep);
        if (d_pen_freq) cudaFree(d_pen_freq);
        if (d_pen_pres) cudaFree(d_pen_pres);
        d_pen_rep = nr.release();
        d_pen_freq = nf.release();
        d_pen_pres = np.release();
        pen_param_cap = new_cap;
    }

    void apply_penalties_batch_step_gpu(const std::vector<int>& step_slots, int B_run) {
        const int vocab = model.cfg.vocab_size;
        h_pen_rep.assign(static_cast<size_t>(B_run), 1.0f);
        h_pen_freq.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_pres.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        std::unordered_map<int32_t, int32_t> counts;
        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (!st.opts.penalties_active()) continue;
            validate_penalties(st.opts);
            h_pen_rep[static_cast<size_t>(i)] = st.opts.penalty_repeat;
            h_pen_freq[static_cast<size_t>(i)] = st.opts.penalty_freq;
            h_pen_pres[static_cast<size_t>(i)] = st.opts.penalty_present;
            const auto& hist = st.pen_hist;
            const int last_n = st.opts.penalty_last_n;
            const size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                                         ? 0
                                         : (hist.size() - static_cast<size_t>(last_n));
            counts.clear();
            counts.reserve(std::min<size_t>((hist.size() - win_start) + 16u, 4096u));
            for (size_t j = win_start; j < hist.size(); ++j) {
                const int32_t id = hist[j];
                if (id >= 0 && id < vocab) ++counts[id];
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(i);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = model.num_gpus - 1;
        auto& tw = ws[td];
        ensure_pen_buf(td, n_entries);
        ensure_pen_row_params(td, B_run);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const size_t pbytes = static_cast<size_t>(B_run) * sizeof(float);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rep, h_pen_rep.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_freq, h_pen_freq.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_pres, h_pen_pres.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        kernels::k_apply_penalties_sparse_per_row<<<(n_entries_i + 255) / 256, 256, 0, tw.stream>>>(
            tw.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            d_pen_rep, d_pen_freq, d_pen_pres);
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
        if (can_small_copy() && h_out_ids.dev_ptr() && count > 0) {
            small_copy_sync(w.stream,
                            kernels::SmallCopyOp{h_out_ids.dev_ptr(), w.argmax_ids, static_cast<uint32_t>(bytes)},
                            {}, {}, {}, 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                               bytes, cudaMemcpyDeviceToHost, w.stream));
            wait_stream_fast(w.stream);
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t read_argmax_one() {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (can_small_copy() && h_out_ids.dev_ptr()) {
            small_copy_sync(w.stream,
                            kernels::SmallCopyOp{h_out_ids.dev_ptr(), w.argmax_ids, static_cast<uint32_t>(sizeof(int32_t))},
                            {}, {}, {}, 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            wait_stream_fast(w.stream);
        }
        return h_out_ids.get()[0];
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.argmax_ids, model.cfg.vocab_size);
            }
            return read_argmax_one();
        }
        if (use_gpu_sample) {
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            const uint64_t step_seed = rng();
            kernels::k_verify_leviathan<<<1, 256, 0, w.stream>>>(
                w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                nullptr, nullptr, nullptr, w.argmax_ids, nullptr,
                model.cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                step_seed, ++gpu_sample_step);
            return read_argmax_one();
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(),
            w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
            static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<static_cast<unsigned>(count), 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        return read_argmax_ids(count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted,
                                                 bool onehot_from_host = false,
                                                 const int32_t* h_draft_ids = nullptr,
                                                 bool unscaled_logits = false) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        if (onehot_from_host && h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        }
        const kernels::DraftCand* cands_ptr = onehot_from_host ? nullptr : w.df_cands;
        const float* candq_ptr = onehot_from_host ? nullptr : w.df_cand_q;
        const float* candsc_ptr = onehot_from_host ? nullptr : w.df_cand_scores;
        const bool use_split = verify_split_top64 &&
                               opts.top_k > 0 && opts.top_k <= 64 && opts.top_k < vocab &&
                               w.topk_part != nullptr && count <= kMaxSoloVerify;
        const bool want_cal = dflash_online_cal && dflash_stochastic && !model.selector_on_host &&
                              use_split && !onehot_from_host && count <= model.df_cfg.block_size &&
                              candsc_ptr != nullptr && w.d_cal_acc != nullptr && h_cal_acc.get() != nullptr;
        float* cal_ptr = want_cal ? w.d_cal_acc : nullptr;
        if (use_split) {
            const bool precomputed_top64 = unscaled_logits && can_use_fused_lm_top64(w, count);
            if (precomputed_top64) {
                kernels::k_verify_leviathan_s2<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                    w.topk_part, w.df_ids, cands_ptr, candq_ptr,
                    w.argmax_ids, w.df_accept, vocab, inv_temp,
                    opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx, /*splits=*/1,
                    candsc_ptr, cal_ptr);
            } else {
                constexpr int kSplits = 8;
                const float l_scale = unscaled_logits ? model.cfg.logit_scale : 1.0f;
                const float l_cap   = unscaled_logits ? model.cfg.logit_softcap : 0.0f;
                kernels::k_top64_s1<<<dim3(kSplits, static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                    w.logits, w.topk_part, vocab, opts.top_k, kSplits, l_scale, l_cap);
                kernels::k_verify_leviathan_s2<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                    w.topk_part, w.df_ids, cands_ptr, candq_ptr,
                    w.argmax_ids, w.df_accept, vocab, inv_temp,
                    opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx, kSplits,
                    candsc_ptr, cal_ptr);
            }
        } else {
            if (unscaled_logits) {
                const int total = count * vocab;
                kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                    w.logits, total, model.cfg.logit_scale, model.cfg.logit_softcap);
            }
            kernels::k_verify_leviathan<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.df_ids, cands_ptr, candq_ptr,
                w.argmax_ids, w.df_accept, vocab, inv_temp,
                opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        }
        if (can_small_copy() && h_out_ids.dev_ptr() && h_out_acc.dev_ptr() &&
            (!want_cal || h_cal_acc.dev_ptr())) {
            const uint32_t id_b = static_cast<uint32_t>(static_cast<size_t>(count) * sizeof(int32_t));
            const uint32_t cal_b = want_cal
                ? static_cast<uint32_t>(static_cast<size_t>(count) * kernels::kOnlineCalN * sizeof(float))
                : 0u;
            small_copy_sync(
                w.stream,
                kernels::SmallCopyOp{h_out_ids.dev_ptr(), w.argmax_ids, id_b},
                kernels::SmallCopyOp{h_out_acc.dev_ptr(), w.df_accept, id_b},
                want_cal ? kernels::SmallCopyOp{h_cal_acc.dev_ptr(), w.d_cal_acc, cal_b} : kernels::SmallCopyOp{},
                {}, want_cal ? 3 : 2);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            if (want_cal) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_cal_acc.get(), w.d_cal_acc,
                                                   static_cast<size_t>(count) * kernels::kOnlineCalN * sizeof(float),
                                                   cudaMemcpyDeviceToHost, w.stream));
            }
            wait_stream_fast(w.stream);
        }
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        if (want_cal) {
            // Strictly causal: observe ONLY valid pre-rejection rows [0 .. min(accepted, count-2)] AFTER round finishes!
            solo_online_cal.observe_rows(h_cal_acc.get(), std::min(out_accepted + 1, count - 1));
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0);
        if (can_small_copy() && h_out_ids.dev_ptr() && (!h_draft_ids || h_out_acc.dev_ptr())) {
            const uint32_t id_b = static_cast<uint32_t>(static_cast<size_t>(count) * sizeof(int32_t));
            small_copy_sync(
                w.stream,
                kernels::SmallCopyOp{h_out_ids.dev_ptr(), w.argmax_ids, id_b},
                h_draft_ids ? kernels::SmallCopyOp{h_out_acc.dev_ptr(), w.df_accept, id_b} : kernels::SmallCopyOp{},
                {}, {}, h_draft_ids ? 2 : 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            if (h_draft_ids) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                                   static_cast<size_t>(count) * sizeof(int32_t),
                                                   cudaMemcpyDeviceToHost, w.stream));
            }
            wait_stream_fast(w.stream);
        }
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    void launch_compact_tree_kv_and_taps(DeviceWorkspace& w, int pos0, int slot = 0) {
        const auto& cfg = model.cfg;
        kernels::k_compact_tree_kv<<<dim3(static_cast<unsigned>(cfg.n_layers), 2u), 256, 0, w.stream>>>(
            w.d_tree_kv_layers, w.d_tree_verify_out,
            paged_batch_active ? w.d_page_tables : nullptr,
            max_pages_per_slot, 64, pos0, slot);
        const int row_floats = 5 * cfg.n_embd;
        const bool taps_a4 = ((row_floats & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(w.taps) & 15u) == 0u);
        const unsigned tap_blocks = taps_a4
            ? static_cast<unsigned>(((row_floats >> 2) + 255) / 256)
            : static_cast<unsigned>((row_floats + 255) / 256);
        kernels::k_compact_tree_taps<<<tap_blocks, 256, 0, w.stream>>>(
            w.taps, w.d_tree_verify_out, row_floats);
        GLIMMER_CUDA_CHECK(cudaGetLastError());
    }

    kernels::DflashTreeVerifyOut verify_tree_greedy(int pos0, int slot = 0) {
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_verify_tree_greedy<<<1, 32, 0, w.stream>>>(
            w.d_tree_meta, w.argmax_ids, w.d_tree_verify_out);
        launch_compact_tree_kv_and_taps(w, pos0, slot);
        if (can_small_copy() && h_tree_verify_out.dev_ptr()) {
            small_copy_sync(
                w.stream,
                kernels::SmallCopyOp{h_tree_verify_out.dev_ptr(), w.d_tree_verify_out,
                                     static_cast<uint32_t>(sizeof(kernels::DflashTreeVerifyOut))},
                {}, {}, {}, 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_tree_verify_out.get(), w.d_tree_verify_out,
                sizeof(kernels::DflashTreeVerifyOut), cudaMemcpyDeviceToHost, w.stream));
            wait_stream_fast(w.stream);
        }
        return *h_tree_verify_out.get();
    }

    kernels::DflashTreeVerifyOut verify_tree_leviathan(int pos0, const SampleOptions& opts,
                                                       std::mt19937_64& rng, uint32_t step_idx,
                                                       bool unscaled_logits, int slot = 0,
                                                       DflashOnlineCalState* cal_target = nullptr) {
        auto& w = ws[0];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        const bool precomputed_top64 = unscaled_logits && can_use_fused_lm_top64(w, kMaxDraft);
        const bool want_cal = dflash_online_cal && dflash_stochastic && !model.selector_on_host &&
                              cal_target != nullptr && w.d_tree_cand_scores != nullptr &&
                              w.d_cal_acc != nullptr && h_cal_acc.get() != nullptr;
        int splits = 1;
        if (!precomputed_top64) {
            splits = 8;
            const float l_scale = unscaled_logits ? model.cfg.logit_scale : 1.0f;
            const float l_cap   = unscaled_logits ? model.cfg.logit_softcap : 0.0f;
            kernels::k_top64_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(kMaxDraft)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, vocab, opts.top_k, splits, l_scale, l_cap);
        }
        kernels::k_verify_tree_leviathan_s2<<<static_cast<unsigned>(kMaxDraft), 256, 0, w.stream>>>(
            w.topk_part, w.d_tree_meta, w.df_cands, w.d_tree_cand_q,
            w.d_tree_node_next, w.d_tree_node_tok,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p,
            step_seed, step_idx, splits,
            want_cal ? w.d_tree_cand_scores : nullptr,
            want_cal ? w.d_cal_acc : nullptr);
        kernels::k_walk_tree_verify<<<1, 32, 0, w.stream>>>(
            w.d_tree_node_next, w.d_tree_node_tok, w.d_tree_verify_out);
        launch_compact_tree_kv_and_taps(w, pos0, slot);
        if (can_small_copy() && h_tree_verify_out.dev_ptr() && (!want_cal || h_cal_acc.dev_ptr())) {
            const uint32_t cal_b = want_cal
                ? static_cast<uint32_t>(static_cast<size_t>(kMaxDraft) * kernels::kOnlineCalN * sizeof(float))
                : 0u;
            small_copy_sync(
                w.stream,
                kernels::SmallCopyOp{h_tree_verify_out.dev_ptr(), w.d_tree_verify_out,
                                     static_cast<uint32_t>(sizeof(kernels::DflashTreeVerifyOut))},
                want_cal ? kernels::SmallCopyOp{h_cal_acc.dev_ptr(), w.d_cal_acc, cal_b} : kernels::SmallCopyOp{},
                {}, {}, want_cal ? 2 : 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_tree_verify_out.get(), w.d_tree_verify_out,
                sizeof(kernels::DflashTreeVerifyOut), cudaMemcpyDeviceToHost, w.stream));
            if (want_cal) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_cal_acc.get(), w.d_cal_acc,
                    static_cast<size_t>(kMaxDraft) * kernels::kOnlineCalN * sizeof(float),
                    cudaMemcpyDeviceToHost, w.stream));
            }
            wait_stream_fast(w.stream);
        }
        const kernels::DflashTreeVerifyOut tout = *h_tree_verify_out.get();
        if (want_cal) {
            // Strictly causal: observe ONLY committed accepted-spine nodes [0 .. min(accepted, kMaxDraft-2)]
            // after round completion; leaf nodes write -1.0f and are skipped by observe_rows().
            const int n_obs = std::min(std::clamp(tout.accepted, 0, kMaxDraft - 1) + 1, kMaxDraft - 1);
            float spine_cal[kMaxDraft * kernels::kOnlineCalN];
            int valid_obs = 0;
            for (int s = 0; s < n_obs; ++s) {
                const int v = tout.path_nodes[s];
                if (v >= 0 && v < kMaxDraft) {
                    std::memcpy(spine_cal + static_cast<size_t>(valid_obs) * kernels::kOnlineCalN,
                                h_cal_acc.get() + static_cast<size_t>(v) * kernels::kOnlineCalN,
                                kernels::kOnlineCalN * sizeof(float));
                    ++valid_obs;
                }
            }
            if (valid_obs > 0) cal_target->observe_rows(spine_cal, valid_obs);
        }
        return tout;
    }

    // ---- DFlash-2 Tap Ingest & Proposal (with Fused Conv+Norm+Q8_1, Epilogue TopK16, & Host Selector) ----

    void ingest_draft_taps_body(int T, int skip) {
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;

        const auto& fc = model.df_fc;
        const float* taps = w.taps + static_cast<size_t>(skip) * fc.n_in;
        if (fast_draft_taps && T > 64) {
            glimmer_quantize_q8_1(taps, w.q8_1, fc.n_in, T, w.stream);
            rdna2::prompt::launch(12, fc.d_ptr, w.q8_1, w.df_ctx, fc.n_in, fc.n_out, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
        } else {
            project(w, fc, taps, w.df_ctx, T, false, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
        }
        const bool kv_q8 = (dc.n_layers > 0) && ((dc.n_embd & 31) == 0) &&
                           will_use_q8_1_proj(w, model.df_layers[0].wk, T, false);
        if (kv_q8) {
            kernels::launch_rmsnorm_q8_1(
                w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T, dc.n_embd, dc.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            kernels::launch_rmsnorm(
                w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, kv_q8 || (l > 0), false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            project(w, dl.wv, w.df_ctx, w.v, T, true, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0, int skip = 0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        if (!prof_ops_active && skip == 0 && T >= 1 && T <= kMaxDraft) {
            if (run_or_capture_graph(model.draft_device, w.stream, graph_taps[T - 1],
                                     graph_taps_state[T - 1],
                                     [&]() { ingest_draft_taps_body(T, 0); }, nullptr, false)) {
                return;
            }
        }
        ingest_draft_taps_body(T, skip);
    }

    void target_verify16_body_gpu() {
        auto& w = ws[0];
        if (can_gpu_embed() && model.num_gpus == 1) {
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                kMaxDraft, model.cfg.n_embd, model.cfg.vocab_size, w.stream,
                /*rms_norm=*/true, model.cfg.rms_eps);
        }
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
    }

    void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph,
                                bool use_tree = false) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));

        if (gpu_anchor_emb) {
            kernels::launch_gather_embed_one_f32(
                d_emb_table, model.tok_embd.qtype, w.df_anchor, w.df_x, H, cfg.vocab_size, w.stream);
        }
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
            w.df_x, w.df_mask_emb, M, H);
        // Layer 0 initial RMSNorm
        const bool time_df = prof_ops_active && ev_pf0 && w.dev == 0 && prof_t_matches(M);
        if (time_df) cudaEventRecord(ev_pf0.get(), w.stream);
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            // Pre-attention conv_proj + fused conv(side=0) + Q8_1 quantization
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool qkv_quant = !ref_f32_mode &&
                                   !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, M) && !will_use_fp4_tc(w, dl.wk, M) &&
                                   !will_use_fp4_tc(w, dl.wv, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            bool df_qkv_fused = false;
            if (!ref_f32_mode && qkv_quant && allow_tc16(w) && M >= 4 && M <= 16 &&
                dl.wq.qtype == dl.wk.qtype && dl.wq.qtype == dl.wv.qtype &&
                dl.wq.nvfp4_scale == 1.0f && dl.wk.nvfp4_scale == 1.0f && dl.wv.nvfp4_scale == 1.0f) {
                df_qkv_fused = hip_wmma::dispatch_triple_grid_int8(
                    dl.wq.qtype,
                    dl.wq.d_ptr, w.q, dl.wq.n_out,
                    dl.wk.d_ptr, w.k, dl.wk.n_out,
                    dl.wv.d_ptr, w.v, dl.wv.n_out,
                    w.q8_1, dl.wq.n_in, M, w.stream,
                    w.kv_part_o, w.kv_part_o_floats);
            }
            if (!df_qkv_fused) {
                project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);
            }

            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(M)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

            bool df_wo_reuse_q8 = false;
            if (use_kv_split && w.kv_part_o != nullptr &&
                dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                if (false) {} else {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2 && !ref_f32_mode) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    }
                    static const bool fuse_df_reduce_q8 = []() {
                        const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8");
                        return !(e && e[0] == '0');
                    }();
                    const bool direct_df_wo_q8 = fuse_df_reduce_q8 &&
                                                 ((dc.n_head * dc.head_dim) & 31) == 0 &&
                                                 dc.head_dim <= 128 &&
                                                 will_use_q8_1_proj(w, dl.wo, M, false);
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream,
                        nullptr, nullptr, nullptr, nullptr,
                        direct_df_wo_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr);
                    if (direct_df_wo_q8) {
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        df_wo_reuse_q8 = true;
                    }
                }
            } else {
                kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)), 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                    w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale, w.df_d_min_pos);
            }

            project(w, dl.wo, w.attn_out, w.branch, M, df_wo_reuse_q8);
            // Fused post-attn conv(side=1) + residual add + FFN RMSNorm!
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, w.stream, 0);

            // FFN pre-conv + fused conv(side=0) + Q8_1 quantization
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool gu_quant = !ref_f32_mode &&
                                  !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, M) && !will_use_fp4_tc(w, dl.wffn_up, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool dn_quant = !ref_f32_mode &&
                                  !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, M);
            static const bool fuse_ffn_wmma_df_solo = []() {
                const char* e = std::getenv("GLIMMER_FUSE_FFN_WMMA");
                return !(e && *e && std::atoi(e) == 0);
            }();
            bool df_ffn_fused_done = false;
            if (fuse_ffn_wmma_df_solo && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                M >= 4 && M <= 16 && allow_tc16(w) &&
                hip_wmma::supports_ffn_fused_q8_1(dl.wffn_gate.qtype, dl.wffn_up.qtype, H, I) &&
                will_use_q8_1_proj(w, dl.wffn_down, M, false)) {
                if (hip_wmma::dispatch_ffn_swiglu_to_q8_1(
                        dl.wffn_gate.qtype, dl.wffn_up.qtype, dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr,
                        w.q8_1, w.ffn_q8_1, H, I, M, w.stream)) {
                    if (!hip_wmma::dispatch_int8(dl.wffn_down.qtype, dl.wffn_down.d_ptr,
                                                 w.ffn_q8_1, w.branch, I, H, M, w.stream,
                                                 w.kv_part_o, w.kv_part_o_floats,
                                                 w.splitk_counters, w.sm_count)) {
                        if (!glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr,
                                               w.ffn_q8_1, w.branch, I, H, M, w.stream)) {
                            throw std::runtime_error("glimmer_gemv_q8_1 draft down failed on layer " + std::to_string(l));
                        }
                    }
                    maybe_apply_nvfp4_scale(w, dl.wffn_down, w.branch, M);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    df_ffn_fused_done = true;
                }
            }
            if (!df_ffn_fused_done) {
                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

                if (dn_quant) {
                    kernels::launch_swiglu_quant_q8_1(
                        w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), M * I, false, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, M * I);
                }
                project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
            }

            // Fused post-FFN conv(side=1) + residual add + next layer attn_norm (or output_norm rows 1..15)!
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const bool lm_q8 = !ref_f32_mode && last_df && !is_float_qtype(model.output_weight_draft.qtype) &&
                               !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 1, dc.rms_eps, w.stream, norm_start);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        if (time_df) {
            cudaEventRecord(ev_pf1.get(), w.stream);
            cudaEventSynchronize(ev_pf1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
            op_stats[7].ms += ms;
            op_stats[7].calls += 1;
            cudaEventRecord(ev_pf0.get(), w.stream);
        }

        // Score offer_k rows (1..M-1, default 15) against target LM head + fused logit epilogue topk16.
        const int df_k = short_host_rows ? std::min(short_host_rows, std::clamp(draft_offer_k, 1, std::max(1, M - 1))) : std::clamp(draft_offer_k, 1, std::max(1, M - 1));
        const bool reuse_lm_q8 = !ref_f32_mode && !is_float_qtype(model.output_weight_draft.qtype) &&
                                 !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
        bool df_lm_fused_done = false;
        if (fuse_lm_topk && !ref_f32_mode && allow_tc16(w) && df_k >= 4 && df_k <= 16 &&
            w.logits != nullptr &&
            hip_wmma::supports_lm_head_fused_qtype(model.output_weight_draft.qtype, H)) {
            if (!reuse_lm_q8 || !w.q8_1_valid) {
                glimmer_quantize_q8_1(w.df_norm, w.q8_1, H, df_k, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const size_t scratch_b = static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
            df_lm_fused_done = hip_wmma::dispatch_lm_head_topk16(
                model.output_weight_draft.qtype, model.output_weight_draft.d_ptr, w.q8_1,
                w.logits, scratch_b, w.df_cands, w.df_cand_cnt,
                H, cfg.vocab_size, df_k, dc.logit_scale, dc.logit_softcap, w.sm_count, w.stream);
        }
        if (!df_lm_fused_done) {
            project(w, model.output_weight_draft, w.df_norm, w.logits, df_k, reuse_lm_q8);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                df_k, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream, short_host_rows != 0);
        }
        if (time_df) {
            cudaEventRecord(ev_pf1.get(), w.stream);
            cudaEventSynchronize(ev_pf1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
            op_stats[8].ms += ms;
            op_stats[8].calls += 1;
            op_stats[8].bytes += static_cast<double>(model.output_weight_draft.bytes);
            cudaEventRecord(ev_pf0.get(), w.stream);
        }
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, df_k, reuse_lm_q8 && w.q8_1_valid);
        if (gpu_sel_in_graph) {
            if (use_tree && df_k == 15 && w.d_tree_meta != nullptr) {
                kernels::k_dflash_selector_tree16<<<1, 512, 0, w.stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.d_tree_meta, w.d_tree_cand_q, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.df_sample_state,
                    dflash_tree_max_sib, dflash_tree_temp_inv, dflash_tree_alpha,
                    use_dflash_graft ? w.d_df_graft : nullptr,
                    dflash_tree_beta0, dflash_tree_beta_deep,
                    dflash_online_cal ? w.d_tree_cand_scores : nullptr,
                    dflash_tree_adapt ? 1 : 0, dflash_tree_sharp);
            } else {
                float* solo_cand_sc = dflash_online_cal ? w.df_cand_scores : nullptr;
                if (df_k == 15) {
                    kernels::launch_dflash_selector_chain15(
                        reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                        reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                        w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                        dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.stream,
                        w.df_sample_state, solo_cand_sc);
                } else {
                    kernels::k_dflash_selector_chain_batched<<<1, 512, 0, w.stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                        reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                        w.df_cands, w.df_gate, w.df_ids, w.df_anchor,
                        df_k, dc.selector_rank, cfg.vocab_size, w.df_cand_cnt,
                        w.df_cand_q, w.df_sample_state, solo_cand_sc);
                }
            }
        }
        if (time_df) {
            cudaEventRecord(ev_pf1.get(), w.stream);
            cudaEventSynchronize(ev_pf1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_pf0.get(), ev_pf1.get());
            op_stats[9].ms += ms;
            op_stats[9].calls += 1;
        }
    }

    kernels::DraftSampleState make_draft_sample_state(const SampleOptions* opts, std::mt19937_64* rng,
                                                      uint32_t step_idx, float temp_scale_override = -1.0f) const {
        kernels::DraftSampleState st{};
        if (dflash_stochastic && opts != nullptr && opts->temperature > 0.0f && !use_ze_spec) {
            const float ts = (temp_scale_override > 0.0f) ? temp_scale_override : dflash_temp_scale;
            const float eff_temp = std::max(1e-5f, opts->temperature * ts);
            st.seed = rng ? (*rng)() : 0x517cc1b727220a95ULL;
            st.step_idx = step_idx;
            st.inv_temp = 1.0f / eff_temp;
            st.top_p = (opts->top_p > 0.0f && opts->top_p < 1.0f) ? opts->top_p : 1.0f;
            st.min_p = (opts->min_p > 0.0f) ? opts->min_p : 0.0f;
        } else {
            st.seed = 0ULL;
            st.step_idx = 0u;
            st.inv_temp = 0.0f;
            st.top_p = 1.0f;
            st.min_p = 0.0f;
        }
        return st;
    }

    // Launches graph_draft asynchronously and queues non-blocking D2H of df_ids -> h_df_ids_async.
    // Leaves w.df_ids, w.df_cands, w.df_cand_q (and w.d_tree_meta when use_tree) on GPU for zero-sync verify.
    void draft_propose_device_async(int32_t anchor_id, int df_pos,
                                    const SampleOptions* smp_opts = nullptr,
                                    std::mt19937_64* rng = nullptr,
                                    uint32_t step_idx = 0u,
                                    float temp_scale_override = -1.0f,
                                    bool use_tree = false,
                                    const int32_t* graft_toks = nullptr,
                                    int graft_cnt = 0) {
        const auto& dc = model.df_cfg;
        const int M = dc.block_size; // 16
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool send_graft = use_tree && use_dflash_graft &&
                                w.d_df_graft != nullptr && h_df_graft.get() != nullptr;
        if (send_graft) {
            const int cnt = (graft_toks != nullptr) ? std::clamp(graft_cnt, 0, 4) : 0;
            h_df_graft.get()[0] = cnt;
            for (int i = 0; i < 4; ++i) {
                h_df_graft.get()[1 + i] = (i < cnt) ? graft_toks[i] : -1;
            }
        }
        h_df_anchor.get()[0] = anchor_id;
        h_df_sample_state.get()[0] = make_draft_sample_state(smp_opts, rng, step_idx, temp_scale_override);
        if (can_small_copy() && h_df_anchor.dev_ptr() && h_df_sample_state.dev_ptr() && h_df_pos_pair.dev_ptr() &&
            (!send_graft || h_df_graft.dev_ptr())) {
            h_df_pos_pair.get()[0] = df_pos;
            h_df_pos_pair.get()[1] = df_pos + M;
            const auto* d_pos_pair = static_cast<const int32_t*>(h_df_pos_pair.dev_ptr());
            if (send_graft && h_df_graft.dev_ptr()) {
                kernels::launch_small_copy_5(
                    kernels::SmallCopyOp{w.df_anchor, h_df_anchor.dev_ptr(), static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{w.df_sample_state, h_df_sample_state.dev_ptr(),
                                         static_cast<uint32_t>(sizeof(kernels::DraftSampleState))},
                    kernels::SmallCopyOp{w.d_pos, d_pos_pair + 0, static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{w.df_d_kv_len, d_pos_pair + 1, static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{w.d_df_graft, h_df_graft.dev_ptr(), static_cast<uint32_t>(5u * sizeof(int32_t))},
                    5, nullptr, 0u, false, w.stream);
            } else {
                small_copy_h2d_async(
                    w.stream,
                    kernels::SmallCopyOp{w.df_anchor, h_df_anchor.dev_ptr(), static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{w.df_sample_state, h_df_sample_state.dev_ptr(),
                                         static_cast<uint32_t>(sizeof(kernels::DraftSampleState))},
                    kernels::SmallCopyOp{w.d_pos, d_pos_pair + 0, static_cast<uint32_t>(sizeof(int32_t))},
                    kernels::SmallCopyOp{w.df_d_kv_len, d_pos_pair + 1, static_cast<uint32_t>(sizeof(int32_t))},
                    4);
            }
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_sample_state, h_df_sample_state.get(),
                                               sizeof(kernels::DraftSampleState),
                                               cudaMemcpyHostToDevice, w.stream));
            if (send_graft) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_df_graft, h_df_graft.get(), 5u * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        }
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true, use_tree);
        };
        if (use_tree) {
            if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft_tree, graph_draft_tree_state,
                                      draft_propose_body, nullptr, /*warmup_first=*/true)) {
                draft_propose_body();
            }
            return;
        }
        cudaGraph_t* raw_draft_out = &graph_draft_raw;
        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }
        if (can_small_copy() && h_df_ids_async.dev_ptr()) {
            small_copy_d2h_async(
                w.stream,
                kernels::SmallCopyOp{h_df_ids_async.dev_ptr(), w.df_ids,
                                     static_cast<uint32_t>(static_cast<size_t>(M) * sizeof(int32_t))},
                {}, {}, {}, 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_df_ids_async.get(), w.df_ids,
                                               static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos,
                                       const SampleOptions* smp_opts = nullptr,
                                       std::mt19937_64* rng = nullptr,
                                       uint32_t step_idx = 0u,
                                       float temp_scale_override = -1.0f) {
        const auto& dc = model.df_cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        if (gpu_sel_in_graph && w.df_sample_state) {
            h_df_sample_state.get()[0] = make_draft_sample_state(smp_opts, rng, step_idx, temp_scale_override);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_sample_state, h_df_sample_state.get(),
                                               sizeof(kernels::DraftSampleState),
                                               cudaMemcpyHostToDevice, w.stream));
        }
        if (gpu_anchor_emb) {
            h_df_anchor.get()[0] = anchor_id;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                               static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
            if (gpu_sel_in_graph) {
                h_df_anchor.get()[0] = anchor_id;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, gpu_anchor_emb, gpu_sel_in_graph);
        };

        cudaGraph_t* raw_draft_out = (gpu_anchor_emb && gpu_sel_in_graph) ? &graph_draft_raw : nullptr;
        if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft, graph_draft_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }

        const int df_k = std::clamp(draft_offer_k, 1, std::max(1, M - 1));
        const bool need_q = (smp_opts != nullptr && smp_opts->temperature > 0.0f && !use_ze_spec);
        if (model.selector_on_host && host_selector.ready()) {
            const int rows = short_host_rows ? short_host_rows : M - 1;
            const size_t count = static_cast<size_t>(rows);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, static_cast<size_t>(df_k) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(df_k) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, static_cast<size_t>(df_k) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            for (int r = df_k; r < 15; ++r) h_df_cand_cnt.get()[static_cast<size_t>(r)] = 0u;

            host_selector.select_chain(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), (short_host_rows && !need_q) ? nullptr : h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get(), rows);

            // Greedy compares host IDs. Exp-race uploads its own verified
            // prefix. Only rejection sampling consumes the proposal rows.
            if (short_host_rows && !need_q)
                return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + count + 1);

            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_ids, h_df_ids_sel.get(), static_cast<size_t>(df_k + 1) * sizeof(int32_t),
                cudaMemcpyHostToDevice, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_cand_q, h_df_cand_q_sel.get(), static_cast<size_t>(df_k) * 16u * sizeof(float),
                cudaMemcpyHostToDevice, tw.stream));
            if (model.num_gpus == 2 && model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    tw.df_cands, h_df_cands.get(), static_cast<size_t>(df_k) * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + (df_k + 1));
        }

        // GPU-resident selector already executed inside draft_propose_body / graph_draft!

        if (model.num_gpus == 2 && model.draft_device != model.num_gpus - 1) {
            auto& tw = ws[model.num_gpus - 1];
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, static_cast<size_t>(df_k + 1) * sizeof(int32_t),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, static_cast<size_t>(df_k) * 16u * sizeof(kernels::DraftCand),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, static_cast<size_t>(df_k) * 16u * sizeof(float),
                                               cudaMemcpyDefault, tw.stream));
            if (dflash_online_cal && !model.selector_on_host && tw.df_cand_scores && w.df_cand_scores) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_scores, w.df_cand_scores, static_cast<size_t>(df_k) * 16u * sizeof(float),
                                                   cudaMemcpyDefault, tw.stream));
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        }
        if (can_small_copy() && h_out_ids.dev_ptr()) {
            small_copy_sync(
                w.stream,
                kernels::SmallCopyOp{h_out_ids.dev_ptr(), w.df_ids,
                                     static_cast<uint32_t>(static_cast<size_t>(df_k + 1) * sizeof(int32_t))},
                {}, {}, {}, 1);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids,
                                               static_cast<size_t>(df_k + 1) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            wait_stream_fast(w.stream);
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + (df_k + 1));
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64) Helpers ----

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        auto& w = ws[0];
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, model.cfg.n_kv, model.cfg.head_dim);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (const auto& c : copies) {
            const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
            const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
            for (int g = 0; g < n_global_layers; ++g) {
                auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + dst_off, pk + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + dst_off, pv + src_off, page_bytes,
                                                   cudaMemcpyDeviceToDevice, w.stream));
            }
        }
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        auto& w = ws[0];
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
        const size_t n_elems = static_cast<size_t>(hi - lo + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, src, n_elems * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
    }

    void snapshot_slot_tail_to_host(int slot, int snap_at_override = -1, bool is_boundary = false,
                                    const std::vector<int32_t>* tokens_override = nullptr,
                                    int64_t swa_oldest_override = -1,
                                    bool df_ready_override = false, int df_pos_override = 0,
                                    int64_t df_oldest_override = 0) {
        if (!radix_reuse_enabled || max_swa_snapshots <= 0 || !paged_batch_active) return;
        if (slot < 0 || slot >= parallel_slots) return;
        const auto& st = batch_slots_state[static_cast<size_t>(slot)];
        const std::vector<int32_t>& tok_src = tokens_override ? *tokens_override : st.all_tokens;
        if (st.ephemeral) return;
        const int kv_len = (snap_at_override > 0)
                               ? std::min(snap_at_override, static_cast<int>(tok_src.size()))
                               : std::min(st.pos, static_cast<int>(tok_src.size()));
        const int snap_pos = (kv_len / 64) * 64;
        if (snap_pos < 256) return;
        const int64_t cur_swa_oldest = (swa_oldest_override >= 0) ? swa_oldest_override : st.swa_oldest;
        const int swa_count = (target_sw_win > 0) ? std::min(snap_pos, batch_swa_cap) : 0;
        const int64_t need_swa_from = (target_sw_win > 0)
                                          ? std::max<int64_t>(0, static_cast<int64_t>(snap_pos) - target_sw_win)
                                          : 0;
        if (swa_count > 0 && cur_swa_oldest > need_swa_from) return;
        const int eff_swa_count = (swa_count > 0)
                                      ? static_cast<int>(std::min<int64_t>(swa_count, static_cast<int64_t>(snap_pos) - cur_swa_oldest))
                                      : 0;
        if (target_sw_win > 0 && eff_swa_count < std::min(snap_pos, target_sw_win)) return;
        const int64_t need_pages = static_cast<int64_t>(snap_pos) / 64;
        if (kv_pool.active_pages[static_cast<size_t>(slot)] < need_pages) return;

        // Avoid duplicate snapshot for identical prefix length & tokens.
        for (auto& existing : swa_snapshots) {
            if (existing.snap_pos == snap_pos &&
                std::memcmp(existing.tokens.data(), tok_src.data(),
                            static_cast<size_t>(snap_pos) * sizeof(int32_t)) == 0) {
                existing.lru_seq = ++snapshot_lru_clock;
                existing.hot = true;
                if (is_boundary) existing.is_boundary = true;
                kv_pool.publish_radix_prefix(slot, tok_src.data(), snap_pos);
                return;
            }
        }

        // Publish all full global pages [0 .. snap_pos - 1] into Radix map before snapshotting SWA tail.
        kv_pool.publish_radix_prefix(slot, tok_src.data(), snap_pos);

        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        int n_swa_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) ++n_swa_layers;
        }

        SwaRadixSnapshot snap;
        snap.snap_pos = snap_pos;
        snap.swa_count = eff_swa_count;
        snap.hot = false; // Promoted to hot=true only on repeat hit / Radix restore (second-chance protection).
        snap.is_boundary = is_boundary;
        snap.source_slot = slot;
        snap.lru_seq = ++snapshot_lru_clock;
        snap.tokens.assign(tok_src.begin(), tok_src.begin() + snap_pos);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (eff_swa_count > 0 && n_swa_layers > 0) {
            const int first_pos = snap_pos - eff_swa_count;
            const int r0 = first_pos % batch_swa_cap;
            const int len1 = std::min(eff_swa_count, batch_swa_cap - r0);
            const int len2 = eff_swa_count - len1;
            const size_t b1 = static_cast<size_t>(len1) * swa_rb;
            const size_t b2 = static_cast<size_t>(len2) * swa_rb;
            const size_t tot_swa_b = static_cast<size_t>(n_swa_layers) * 2u * static_cast<size_t>(eff_swa_count) * swa_rb;
            snap.swa_bytes.resize(tot_swa_b);
            if (w.tile_deq_buf && tot_swa_b <= w.tile_deq_pool_bytes) {
                // 2-pass tile_deq_buf pack: fast GPU D2D gather + ONE single async D2H transfer!
                uint8_t* d_dst = w.tile_deq_buf;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] == 0) continue;
                    const uint8_t* pk = static_cast<const uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]) +
                                        static_cast<size_t>(slot) * slot_stride_bytes;
                    const uint8_t* pv = static_cast<const uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]) +
                                        static_cast<size_t>(slot) * slot_stride_bytes;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, pk + static_cast<size_t>(r0) * swa_rb, b1, cudaMemcpyDeviceToDevice, w.stream));
                    d_dst += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, pk, b2, cudaMemcpyDeviceToDevice, w.stream));
                        d_dst += b2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, pv + static_cast<size_t>(r0) * swa_rb, b1, cudaMemcpyDeviceToDevice, w.stream));
                    d_dst += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, pv, b2, cudaMemcpyDeviceToDevice, w.stream));
                        d_dst += b2;
                    }
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(snap.swa_bytes.data(), w.tile_deq_buf, tot_swa_b, cudaMemcpyDeviceToHost, w.stream));
            } else {
                uint8_t* dst = snap.swa_bytes.data();
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] == 0) continue;
                    const uint8_t* pk = static_cast<const uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]) +
                                        static_cast<size_t>(slot) * slot_stride_bytes;
                    const uint8_t* pv = static_cast<const uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]) +
                                        static_cast<size_t>(slot) * slot_stride_bytes;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pk + static_cast<size_t>(r0) * swa_rb, b1, cudaMemcpyDeviceToHost, w.stream));
                    dst += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pk, b2, cudaMemcpyDeviceToHost, w.stream));
                        dst += b2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pv + static_cast<size_t>(r0) * swa_rb, b1, cudaMemcpyDeviceToHost, w.stream));
                    dst += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pv, b2, cudaMemcpyDeviceToHost, w.stream));
                        dst += b2;
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }

        // Snapshot full intact DFlash-2 tail ring (up to draft_kv_ring_cap) so sub-prefix restores stay intact!
        const bool eff_df_ready = (snap_at_override > 0) ? df_ready_override : st.df_ready;
        const int eff_df_pos = (snap_at_override > 0) ? df_pos_override : st.df_pos;
        const int64_t eff_df_oldest = (snap_at_override > 0) ? df_oldest_override : st.df_oldest;
        if (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1 && eff_df_ready &&
            eff_df_pos >= snap_pos) {
            const int64_t src_df_oldest = std::max<int64_t>(
                eff_df_oldest,
                std::max<int64_t>(0, static_cast<int64_t>(eff_df_pos) - draft_kv_ring_cap));
            const int df_count = static_cast<int>(std::min<int64_t>(
                draft_kv_ring_cap, std::max<int64_t>(0, static_cast<int64_t>(snap_pos) - src_df_oldest)));
            const int min_df_need = (draft_sw_win > 0) ? std::min(snap_pos, draft_sw_win) : 0;
            if (df_count > 0 && df_count >= min_df_need) {
                auto& wd = ws[model.draft_device];
                const auto& dc = model.df_cfg;
                const size_t df_rb = static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim) * sizeof(__half);
                const int first_df = snap_pos - df_count;
                const int dr0 = first_df % draft_kv_ring_cap;
                const int dlen1 = std::min(df_count, draft_kv_ring_cap - dr0);
                const int dlen2 = df_count - dlen1;
                const size_t db1 = static_cast<size_t>(dlen1) * df_rb;
                const size_t db2 = static_cast<size_t>(dlen2) * df_rb;
                const size_t tot_df_b = static_cast<size_t>(dc.n_layers) * 2u * static_cast<size_t>(df_count) * df_rb;
                snap.df_bytes.resize(tot_df_b);
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                if (wd.tile_deq_buf && tot_df_b <= wd.tile_deq_pool_bytes) {
                    uint8_t* d_dst = wd.tile_deq_buf;
                    for (int l = 0; l < dc.n_layers; ++l) {
                        const uint8_t* dk = reinterpret_cast<const uint8_t*>(
                            wd.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                        const uint8_t* dv = reinterpret_cast<const uint8_t*>(
                            wd.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, dk + static_cast<size_t>(dr0) * df_rb, db1, cudaMemcpyDeviceToDevice, wd.stream));
                        d_dst += db1;
                        if (dlen2 > 0) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, dk, db2, cudaMemcpyDeviceToDevice, wd.stream));
                            d_dst += db2;
                        }
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, dv + static_cast<size_t>(dr0) * df_rb, db1, cudaMemcpyDeviceToDevice, wd.stream));
                        d_dst += db1;
                        if (dlen2 > 0) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_dst, dv, db2, cudaMemcpyDeviceToDevice, wd.stream));
                            d_dst += db2;
                        }
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(snap.df_bytes.data(), wd.tile_deq_buf, tot_df_b, cudaMemcpyDeviceToHost, wd.stream));
                } else {
                    uint8_t* dst = snap.df_bytes.data();
                    for (int l = 0; l < dc.n_layers; ++l) {
                        const uint8_t* dk = reinterpret_cast<const uint8_t*>(
                            wd.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                        const uint8_t* dv = reinterpret_cast<const uint8_t*>(
                            wd.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, dk + static_cast<size_t>(dr0) * df_rb, db1, cudaMemcpyDeviceToHost, wd.stream));
                        dst += db1;
                        if (dlen2 > 0) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, dk, db2, cudaMemcpyDeviceToHost, wd.stream));
                            dst += db2;
                        }
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, dv + static_cast<size_t>(dr0) * df_rb, db1, cudaMemcpyDeviceToHost, wd.stream));
                        dst += db1;
                        if (dlen2 > 0) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, dv, db2, cudaMemcpyDeviceToHost, wd.stream));
                            dst += db2;
                        }
                    }
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wd.stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                snap.df_count = df_count;
                snap.has_df_ring = true;
            }
        }

        for (const size_t i : glimmer_thin::thinnable(swa_snapshots, snap, snapshot_stride)) {
            swa_snapshots.erase(swa_snapshots.begin() + static_cast<std::ptrdiff_t>(i));
            ++snapshots_thinned;
        }

        if (static_cast<int>(swa_snapshots.size()) >= max_swa_snapshots) {
            auto victim = swa_snapshots.end();
            if (snapshot_protect_hot || swa_checkpoint_enabled) {
                // Tier 0: oldest non-boundary, cold (hot==false) snapshot.
                // Tier 1: oldest non-boundary snapshot (second-chance demotes remaining non-boundary hot flags).
                // Tier 2: global LRU (only for boundary inserts).
                int chosen_tier = -1;
                for (int tier = 0; tier < 3 && victim == swa_snapshots.end(); ++tier) {
                    for (auto it = swa_snapshots.begin(); it != swa_snapshots.end(); ++it) {
                        if (tier == 0 && (it->is_boundary || it->hot)) continue;
                        if (tier == 1 && it->is_boundary) continue;
                        if (victim == swa_snapshots.end() || it->lru_seq < victim->lru_seq) {
                            victim = it;
                            chosen_tier = tier;
                        }
                    }
                }
                if (chosen_tier == 1) {
                    for (auto& s : swa_snapshots) {
                        if (!s.is_boundary) s.hot = false;
                    }
                }
                // Never overwrite a boundary checkpoint with a non-boundary snapshot if all slots are boundaries.
                if (!snap.is_boundary && victim != swa_snapshots.end() && victim->is_boundary) {
                    return;
                }
            } else {
                victim = std::min_element(
                    swa_snapshots.begin(), swa_snapshots.end(),
                    [](const SwaRadixSnapshot& a, const SwaRadixSnapshot& b) { return a.lru_seq < b.lru_seq; });
            }
            if (victim != swa_snapshots.end()) *victim = std::move(snap);
        } else {
            swa_snapshots.push_back(std::move(snap));
        }
    }

    void restore_slot_tail_from_host(int slot, const SwaRadixSnapshot& snap, bool& out_copied_df) {
        out_copied_df = false;
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        if (snap.swa_count > 0 && !snap.swa_bytes.empty()) {
            const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
            const int first_pos = snap.snap_pos - snap.swa_count;
            const int r0 = first_pos % batch_swa_cap;
            const int len1 = std::min(snap.swa_count, batch_swa_cap - r0);
            const int len2 = snap.swa_count - len1;
            const size_t b1 = static_cast<size_t>(len1) * swa_rb;
            const size_t b2 = static_cast<size_t>(len2) * swa_rb;
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (w.tile_deq_buf && snap.swa_bytes.size() <= w.tile_deq_pool_bytes) {
                // ONE single H2D into tile_deq_buf + fast async GPU D2D scatter across all SWA layers!
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.tile_deq_buf, snap.swa_bytes.data(), snap.swa_bytes.size(),
                                                   cudaMemcpyHostToDevice, w.stream));
                const uint8_t* d_src = w.tile_deq_buf;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] == 0) continue;
                    uint8_t* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]) +
                                  static_cast<size_t>(slot) * slot_stride_bytes;
                    uint8_t* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]) +
                                  static_cast<size_t>(slot) * slot_stride_bytes;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + static_cast<size_t>(r0) * swa_rb, d_src, b1,
                                                       cudaMemcpyDeviceToDevice, w.stream));
                    d_src += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk, d_src, b2, cudaMemcpyDeviceToDevice, w.stream));
                        d_src += b2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + static_cast<size_t>(r0) * swa_rb, d_src, b1,
                                                       cudaMemcpyDeviceToDevice, w.stream));
                    d_src += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv, d_src, b2, cudaMemcpyDeviceToDevice, w.stream));
                        d_src += b2;
                    }
                }
            } else {
                const uint8_t* src = snap.swa_bytes.data();
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] == 0) continue;
                    uint8_t* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]) +
                                  static_cast<size_t>(slot) * slot_stride_bytes;
                    uint8_t* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]) +
                                  static_cast<size_t>(slot) * slot_stride_bytes;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + static_cast<size_t>(r0) * swa_rb, src, b1,
                                                       cudaMemcpyHostToDevice, w.stream));
                    src += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk, src, b2, cudaMemcpyHostToDevice, w.stream));
                        src += b2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + static_cast<size_t>(r0) * swa_rb, src, b1,
                                                       cudaMemcpyHostToDevice, w.stream));
                    src += b1;
                    if (len2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv, src, b2, cudaMemcpyHostToDevice, w.stream));
                        src += b2;
                    }
                }
            }
            // Ensure pageable snap.swa_bytes is fully consumed before return (safe against later eviction/realloc).
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }
        if (snap.has_df_ring && snap.df_count > 0 && !snap.df_bytes.empty() &&
            batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1) {
            auto& wd = ws[model.draft_device];
            const auto& dc = model.df_cfg;
            const size_t df_rb = static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim) * sizeof(__half);
            const int first_df = snap.snap_pos - snap.df_count;
            const int dr0 = first_df % draft_kv_ring_cap;
            const int dlen1 = std::min(snap.df_count, draft_kv_ring_cap - dr0);
            const int dlen2 = snap.df_count - dlen1;
            const size_t db1 = static_cast<size_t>(dlen1) * df_rb;
            const size_t db2 = static_cast<size_t>(dlen2) * df_rb;
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            if (wd.tile_deq_buf && snap.df_bytes.size() <= wd.tile_deq_pool_bytes) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(wd.tile_deq_buf, snap.df_bytes.data(), snap.df_bytes.size(),
                                                   cudaMemcpyHostToDevice, wd.stream));
                const uint8_t* d_src = wd.tile_deq_buf;
                for (int l = 0; l < dc.n_layers; ++l) {
                    uint8_t* dk = reinterpret_cast<uint8_t*>(
                        wd.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                    uint8_t* dv = reinterpret_cast<uint8_t*>(
                        wd.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(dr0) * df_rb, d_src, db1,
                                                       cudaMemcpyDeviceToDevice, wd.stream));
                    d_src += db1;
                    if (dlen2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, d_src, db2, cudaMemcpyDeviceToDevice, wd.stream));
                        d_src += db2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(dr0) * df_rb, d_src, db1,
                                                       cudaMemcpyDeviceToDevice, wd.stream));
                    d_src += db1;
                    if (dlen2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, d_src, db2, cudaMemcpyDeviceToDevice, wd.stream));
                        d_src += db2;
                    }
                }
            } else {
                const uint8_t* src = snap.df_bytes.data();
                for (int l = 0; l < dc.n_layers; ++l) {
                    uint8_t* dk = reinterpret_cast<uint8_t*>(
                        wd.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                    uint8_t* dv = reinterpret_cast<uint8_t*>(
                        wd.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(slot) * df_slot_stride_elems);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(dr0) * df_rb, src, db1,
                                                       cudaMemcpyHostToDevice, wd.stream));
                    src += db1;
                    if (dlen2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, src, db2, cudaMemcpyHostToDevice, wd.stream));
                        src += db2;
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(dr0) * df_rb, src, db1,
                                                       cudaMemcpyHostToDevice, wd.stream));
                    src += db1;
                    if (dlen2 > 0) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, src, db2, cudaMemcpyHostToDevice, wd.stream));
                        src += db2;
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(wd.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            out_copied_df = true;
        }
    }

    void drop_slot_completely(int slot, bool sync_release) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.parked = false;
        st.retained = false;
        st.suffix_ready = false;
        st.df_ready = false;
        st.df_pos = 0;
        st.df_oldest = 0;
        st.pen_hist.clear();
        if (paged_batch_active) {
            kv_pool.release_from(slot, 0, batch_fence);
            if (sync_release) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
            }
        }
        st.all_tokens.clear();
        st.swa_oldest = 0;
        st.pos = 0;
        st.generated = 0;
        st.online_cal.reset(dflash_temp_scale);
    }

    void publish_and_retain_slot(int slot, bool sync_if_dropped = false) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.parked = false;
        st.pen_hist.clear();
        if (st.ephemeral) {
            drop_slot_completely(slot, sync_if_dropped);
            return;
        }
        const int kv_len = std::min(st.pos, static_cast<int>(st.all_tokens.size()));
        if (radix_reuse_enabled && paged_batch_active && kv_len > 0) {
            if (kv_len >= 64) {
                kv_pool.publish_radix_prefix(slot, st.all_tokens.data(), kv_len);
            }
            st.retained = true;
            st.retained_seq = ++retained_lru_clock;
            return;
        }
        drop_slot_completely(slot, sync_if_dropped);
    }

    bool evict_one_retained_slot(int protected_slot) {
        std::vector<KvSlotCandidate> cands;
        cands.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int64_t pages = kv_pool.active_pages[static_cast<size_t>(s)];
            KvSlotCandidate c{};
            c.slot = s;
            c.active = (st.active || st.prefilling);
            c.cached = (st.retained && pages > 0);
            c.protected_slot = (s == protected_slot) || !st.retained;
            c.last_used = st.retained_seq;
            c.held_pages = std::max<int64_t>(pages, st.retained ? 1 : 0);
            cands.push_back(c);
        }
        const auto order = SharedKvPageCore::pick_idle_evict_order(
            cands, /*prefer_slot=*/-1, evict_hysteresis, retained_lru_clock);
        if (order.empty()) return false;
        const int victim = order.front();
        snapshot_slot_tail_to_host(victim);
        drop_slot_completely(victim, /*sync_release=*/true);
        return true;
    }

    bool evict_ram_kv_to_fit(uint64_t need_bytes, uint64_t protect_min_lru) {
        if (ram_kv_budget_bytes == 0 || need_bytes > ram_kv_budget_bytes) return false;
        if (ram_kv_used_bytes + need_bytes <= ram_kv_budget_bytes) return true;
        struct RamVictim {
            KvPageHashKey key;
            uint64_t lru = 0;
            int32_t page_idx = 0;
        };
        std::vector<RamVictim> victims;
        victims.reserve(ram_kv_map.size());
        for (const auto& kv : ram_kv_map) {
            if (kv.second.lru_seq < protect_min_lru) {
                victims.push_back(RamVictim{kv.first, kv.second.lru_seq, kv.second.logical_page_idx});
            }
        }
        if (victims.empty()) return false;
        std::sort(victims.begin(), victims.end(), [](const RamVictim& a, const RamVictim& b) {
            if (a.lru != b.lru) return a.lru < b.lru;
            return a.page_idx > b.page_idx;
        });
        // Batch-evict up to ~64 MiB (or 1/16 budget) per sort so steady-state spill stays O(1) amortized.
        const uint64_t deficit = (ram_kv_used_bytes + need_bytes) - ram_kv_budget_bytes;
        const uint64_t batch_target = std::max<uint64_t>(
            deficit, std::min<uint64_t>(64ull * kMiB, ram_kv_budget_bytes / 16u));
        uint64_t freed_bytes = 0;
        for (const auto& v : victims) {
            if (freed_bytes >= batch_target && ram_kv_used_bytes + need_bytes <= ram_kv_budget_bytes) break;
            auto it = ram_kv_map.find(v.key);
            if (it == ram_kv_map.end()) continue;
            const uint64_t b = static_cast<uint64_t>(it->second.bytes.size());
            if (ram_kv_freelist.size() < 128u && b == ram_kv_page_total_bytes) {
                ram_kv_freelist.push_back(std::move(it->second.bytes));
            }
            ram_kv_map.erase(it);
            ram_kv_used_bytes = (ram_kv_used_bytes > b) ? (ram_kv_used_bytes - b) : 0ull;
            freed_bytes += b;
            ++ram_kv_evictions;
        }
        return (ram_kv_used_bytes + need_bytes <= ram_kv_budget_bytes);
    }

    bool spill_vram_page_to_ram_async(const KvPageHashKey& key, int32_t phys, int32_t page_idx,
                                      uint64_t protect_min_lru) {
        if (ram_kv_budget_bytes == 0 || ram_kv_page_total_bytes == 0 || phys < 0) return false;
        auto it = ram_kv_map.find(key);
        if (it != ram_kv_map.end()) {
            it->second.lru_seq = ++ram_kv_lru_clock;
            return false; // Already cached in Tier-1 RAM: zero PCIe transfer!
        }
        if (!evict_ram_kv_to_fit(ram_kv_page_total_bytes, protect_min_lru)) return false;
        RamKvPage page;
        page.key = key;
        page.logical_page_idx = page_idx;
        page.lru_seq = ++ram_kv_lru_clock;
        if (!ram_kv_freelist.empty()) {
            page.bytes = std::move(ram_kv_freelist.back());
            ram_kv_freelist.pop_back();
            if (page.bytes.size() != ram_kv_page_total_bytes) page.bytes.resize(ram_kv_page_total_bytes);
        } else {
            page.bytes.resize(ram_kv_page_total_bytes);
        }
        auto& w = ws[0];
        const size_t lpb = ram_kv_layer_page_bytes;
        const size_t phys_off = static_cast<size_t>(phys) * lpb;
        uint8_t* dst = page.bytes.data();
        for (int g = 0; g < n_global_layers; ++g) {
            const uint8_t* pk = static_cast<const uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]) + phys_off;
            const uint8_t* pv = static_cast<const uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]) + phys_off;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pk, lpb, cudaMemcpyDeviceToHost, w.stream));
            dst += lpb;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, pv, lpb, cudaMemcpyDeviceToHost, w.stream));
            dst += lpb;
        }
        ram_kv_used_bytes += ram_kv_page_total_bytes;
        ram_kv_map.emplace(key, std::move(page));
        ++ram_kv_spills;
        return true;
    }

    void wait_ram_kv_stage_slot(int slot) {
        if (slot < 0 || slot > 1 || !ram_kv_stage_busy[slot]) return;
        if (ws[0].ev_ram_kv_done[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_ram_kv_done[slot].get()));
        }
        ram_kv_stage_busy[slot] = false;
    }

    int64_t evict_idle_vram_to_ram(int64_t need_pages, uint64_t protect_min_lru = UINT64_MAX) {
        if (need_pages <= 0 || kv_pool.free_pages() >= need_pages) return 0;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        auto& w = ws[0];
        if (ram_kv_budget_bytes > 0 && ram_kv_page_total_bytes > 0 &&
            ram_kv_stage_half_bytes >= ram_kv_page_total_bytes && ram_kv_stage[0] && ram_kv_stage[1]) {
            struct SpillItem {
                KvPageHashKey key;
                int32_t phys = -1;
                int32_t page_idx = 0;
            };
            std::vector<SpillItem> items;
            const int64_t freed = kv_pool.evict_idle_cached(
                need_pages, 0,
                [&](const KvPageHashKey& key, int32_t phys, int32_t page_idx, uint64_t /*lru*/) {
                    if (phys < 0) return;
                    auto it = ram_kv_map.find(key);
                    if (it != ram_kv_map.end()) {
                        it->second.lru_seq = ++ram_kv_lru_clock;
                        return;
                    }
                    items.push_back(SpillItem{key, phys, page_idx});
                });
            if (items.empty()) return freed;
            // Pre-filter to evictable + free Tier-1 RAM capacity so we never waste PCIe DMA on un-admittable pages.
            uint64_t avail_ram_b = (ram_kv_budget_bytes > ram_kv_used_bytes) ? (ram_kv_budget_bytes - ram_kv_used_bytes) : 0ull;
            for (const auto& kv : ram_kv_map) {
                if (kv.second.lru_seq < protect_min_lru) {
                    avail_ram_b += static_cast<uint64_t>(kv.second.bytes.size());
                }
            }
            const size_t max_admit = static_cast<size_t>(avail_ram_b / ram_kv_page_total_bytes);
            if (max_admit == 0u) return freed;
            if (items.size() > max_admit) items.resize(max_admit);

            const size_t max_per_chunk = std::max<size_t>(1u, ram_kv_stage_half_bytes / ram_kv_page_total_bytes);
            const size_t lpb = ram_kv_layer_page_bytes;
            cudaStream_t cstream = (ram_kv_async_env && w.ram_kv_stream) ? w.ram_kv_stream : w.stream;
            if (cstream != w.stream) {
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ram_kv_src.get(), w.stream));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(cstream, w.ev_ram_kv_src.get(), 0));
            }
            struct PendingChunk {
                int slot = -1;
                size_t start = 0;
                size_t count = 0;
            };
            PendingChunk prev{};
            auto drain_chunk = [&](const PendingChunk& pc) {
                if (pc.slot < 0 || pc.count == 0) return;
                wait_ram_kv_stage_slot(pc.slot);
                const uint8_t* stage_base = ram_kv_stage[pc.slot].get();
                for (size_t i = 0; i < pc.count; ++i) {
                    const auto& itm = items[pc.start + i];
                    if (ram_kv_map.find(itm.key) != ram_kv_map.end()) continue;
                    if (!evict_ram_kv_to_fit(ram_kv_page_total_bytes, protect_min_lru)) continue;
                    RamKvPage page;
                    page.key = itm.key;
                    page.logical_page_idx = itm.page_idx;
                    page.lru_seq = ++ram_kv_lru_clock;
                    if (!ram_kv_freelist.empty()) {
                        page.bytes = std::move(ram_kv_freelist.back());
                        ram_kv_freelist.pop_back();
                        if (page.bytes.size() != ram_kv_page_total_bytes) page.bytes.resize(ram_kv_page_total_bytes);
                    } else {
                        page.bytes.resize(ram_kv_page_total_bytes);
                    }
                    std::memcpy(page.bytes.data(),
                                stage_base + i * ram_kv_page_total_bytes,
                                ram_kv_page_total_bytes);
                    ram_kv_used_bytes += ram_kv_page_total_bytes;
                    ram_kv_map.emplace(itm.key, std::move(page));
                    ++ram_kv_spills;
                }
            };
            int cur_slot = 0;
            for (size_t off = 0; off < items.size(); off += max_per_chunk) {
                const size_t cnt = std::min(max_per_chunk, items.size() - off);
                wait_ram_kv_stage_slot(cur_slot);
                uint8_t* stage_base = ram_kv_stage[cur_slot].get();
                for (int g = 0; g < n_global_layers; ++g) {
                    const uint8_t* pk_base = static_cast<const uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                    const uint8_t* pv_base = static_cast<const uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                    const size_t k_off = static_cast<size_t>(g) * 2u * lpb;
                    const size_t v_off = k_off + lpb;
                    for (size_t i = 0; i < cnt; ++i) {
                        const size_t phys_off = static_cast<size_t>(items[off + i].phys) * lpb;
                        uint8_t* page_dst = stage_base + i * ram_kv_page_total_bytes;
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            page_dst + k_off, pk_base + phys_off, lpb, cudaMemcpyDeviceToHost, cstream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            page_dst + v_off, pv_base + phys_off, lpb, cudaMemcpyDeviceToHost, cstream));
                    }
                }
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ram_kv_done[cur_slot].get(), cstream));
                ram_kv_stage_busy[cur_slot] = true;
                // Overlap CPU drain of previous chunk with GPU DMA of current chunk!
                drain_chunk(prev);
                prev = PendingChunk{cur_slot, off, cnt};
                cur_slot ^= 1;
            }
            drain_chunk(prev);
            return freed;
        }

        bool spilled_any = false;
        const int64_t freed = kv_pool.evict_idle_cached(
            need_pages, 0,
            [&](const KvPageHashKey& key, int32_t phys, int32_t page_idx, uint64_t /*lru*/) {
                if (spill_vram_page_to_ram_async(key, phys, page_idx, protect_min_lru)) {
                    spilled_any = true;
                }
            });
        if (spilled_any) {
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        }
        return freed;
    }

    void log_poor_reuse(const char* path, int slot, const std::vector<int32_t>& prompt_ids,
                        int reused, int chosen_snap) const {
        const int n = static_cast<int>(prompt_ids.size());
        if (n < 20000 || reused >= n / 2) return;
        int longest = 0, longest_swa = 0, boundaries = 0;
        for (const auto& snap : swa_snapshots) {
            if (snap.is_boundary) ++boundaries;
            const int lim = std::min(snap.snap_pos, n);
            int m = 0;
            while (m < lim && snap.tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m > longest) { longest = m; longest_swa = snap.swa_count; }
        }
        std::fprintf(stderr,
                     "[glimmer] poor reuse: path=%s slot=%d prompt=%d slot_match=%d chosen_snap=%d "
                     "longest_snap_match=%d (swa_count=%d) snapshots=%zu/%d boundary=%d thinned=%llu\n",
                     path, slot, n, reused, chosen_snap, longest, longest_swa,
                     swa_snapshots.size(), max_swa_snapshots, boundaries,
                     static_cast<unsigned long long>(snapshots_thinned));
    }

    bool try_restore_snapshot_radix_or_ram(int slot, const std::vector<int32_t>& prompt_ids,
                                           int best_snap_idx, int match_toks, int min_reused,
                                           int& out_reused, int64_t& out_swa_oldest,
                                           bool& out_copied_df, int64_t* out_df_oldest = nullptr) {
        out_copied_df = false;
        if (best_snap_idx < 0 || best_snap_idx >= static_cast<int>(swa_snapshots.size())) return false;
        const int snap_pos = swa_snapshots[static_cast<size_t>(best_snap_idx)].snap_pos;
        const int snap_swa_count = swa_snapshots[static_cast<size_t>(best_snap_idx)].swa_count;
        const int snap_df_count = swa_snapshots[static_cast<size_t>(best_snap_idx)].df_count;
        const uint64_t snap_tag = ++snapshot_lru_clock;
        swa_snapshots[static_cast<size_t>(best_snap_idx)].lru_seq = snap_tag;
        swa_snapshots[static_cast<size_t>(best_snap_idx)].hot = true;

        std::vector<KvPageHashKey> keys;
        kv_pool.compute_prefix_keys(prompt_ids.data(), match_toks, keys, nullptr);
        const int64_t need_pages = static_cast<int64_t>(keys.size());
        if (need_pages <= 0) return false;
        const auto reject = [&](const char* why) {
            std::fprintf(stderr,
                         "[glimmer] snapshot restore rejected: %s slot=%d snap_pos=%d need_pages=%lld min_reused=%d\n",
                         why, slot, snap_pos, static_cast<long long>(need_pages), min_reused);
            return false;
        };

        int64_t vram_contig = 0;
        int64_t avail_pages = 0;
        int64_t ram_missing = 0;
        bool vram_broken = false;
        for (int64_t p = 0; p < need_pages; ++p) {
            const bool in_vram = (kv_pool.radix_map.find(keys[static_cast<size_t>(p)]) != kv_pool.radix_map.end());
            const bool in_ram = !in_vram && !ram_kv_map.empty() &&
                                (ram_kv_map.find(keys[static_cast<size_t>(p)]) != ram_kv_map.end());
            if (!in_vram && !in_ram) break;
            ++avail_pages;
            if (!vram_broken) {
                if (in_vram) ++vram_contig;
                else vram_broken = true;
            }
            if (!in_vram) ++ram_missing;
        }

        const int avail_toks = static_cast<int>(avail_pages * 64);
        const int64_t snap_swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(snap_pos) - snap_swa_count);
        const int64_t need_swa_avail = (target_sw_win > 0)
                                           ? std::max<int64_t>(0, static_cast<int64_t>(avail_toks) - target_sw_win)
                                           : 0;
        if (avail_pages <= 0 || avail_toks <= min_reused || snap_swa_oldest > need_swa_avail) {
            // Only prune snapshot when pages are missing from BOTH VRAM Radix and Tier-1 host RAM.
            if (avail_pages < need_pages) {
                for (auto it = swa_snapshots.begin(); it != swa_snapshots.end(); ++it) {
                    if (it->lru_seq == snap_tag) {
                        swa_snapshots.erase(it);
                        break;
                    }
                }
            }
            return reject("pages_missing_or_swa_gap");
        }

        if (ram_missing == 0) {
            // Fast path: 100% of required prefix pages already reside in VRAM Radix (0 H2D copies).
            const int64_t matched_pages = kv_pool.match_and_bind_radix_prefix(
                slot, prompt_ids.data(), avail_toks, nullptr, batch_fence);
            if (matched_pages != avail_pages) {
                if (matched_pages > 0) kv_pool.release_from(slot, 0, batch_fence);
                return reject("vram_bind_short");
            }
            upload_slot_page_table_range(slot, 0, matched_pages - 1);
        } else {
            // Tier-1 Host RAM -> VRAM restore path: verify feasibility against other active slots first.
            std::vector<uint8_t> other_active(static_cast<size_t>(parallel_slots), 0u);
            for (int s = 0; s < parallel_slots; ++s) {
                if (s == slot) continue;
                const auto& cand = batch_slots_state[static_cast<size_t>(s)];
                if (cand.active || cand.prefilling) other_active[static_cast<size_t>(s)] = 1u;
            }
            std::vector<KvPageHashKey> restore_keys(keys.begin(), keys.begin() + static_cast<size_t>(avail_pages));
            const int64_t pinned_union = kv_pool.count_pinned_pages(other_active, &restore_keys);
            if (pinned_union + ram_missing > kv_pool.total_pages) {
                return reject("pinned_by_active_slots"); // Active slots currently pin too many pages; keep snapshot intact and retry later.
            }

            // Protect every RAM page we are about to restore before spilling any idle VRAM pages into RAM.
            const uint64_t protect_seq = ++ram_kv_lru_clock;
            for (int64_t p = 0; p < avail_pages; ++p) {
                auto it = ram_kv_map.find(restore_keys[static_cast<size_t>(p)]);
                if (it != ram_kv_map.end()) it->second.lru_seq = ++ram_kv_lru_clock;
            }

            if (batch_slots_state[static_cast<size_t>(slot)].retained) {
                snapshot_slot_tail_to_host(slot);
            }
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);

            // Pass 1: Bind all VRAM-resident pages first so their refcount >= 2 prevents self-eviction.
            int64_t remaining_ram = 0;
            for (int64_t p = 0; p < avail_pages; ++p) {
                if (kv_pool.bind_cached_page(slot, p, restore_keys[static_cast<size_t>(p)]) < 0) {
                    ++remaining_ram;
                }
            }

            // Pass 2: Allocate VRAM pages for RAM-resident misses (spilling idle VRAM pages to RAM as needed).
            struct H2dRestoreJob {
                int32_t phys = -1;
                const uint8_t* src = nullptr;
            };
            std::vector<H2dRestoreJob> h2d_jobs;
            h2d_jobs.reserve(static_cast<size_t>(remaining_ram));
            int32_t* pt = kv_pool.slot_pt(slot);
            for (int64_t p = 0; p < avail_pages; ++p) {
                if (pt[p] >= 0) continue;
                if (kv_pool.free_pages() < 1) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    kv_pool.complete_release(batch_fence);
                    const int64_t want = std::max<int64_t>(1, remaining_ram);
                    evict_idle_vram_to_ram(want, protect_seq);
                    while (kv_pool.free_pages() < 1 && evict_one_retained_slot(slot)) {
                        evict_idle_vram_to_ram(want, protect_seq);
                    }
                }
                bool was_cached = false;
                const int32_t phys = kv_pool.alloc_and_cache_page(slot, p, restore_keys[static_cast<size_t>(p)], was_cached);
                if (phys < 0) {
                    kv_pool.release_from(slot, 0, batch_fence);
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    kv_pool.complete_release(batch_fence);
                    return reject("no_free_vram_page");
                }
                if (!was_cached) {
                    auto it = ram_kv_map.find(restore_keys[static_cast<size_t>(p)]);
                    if (it == ram_kv_map.end() || it->second.bytes.size() != ram_kv_page_total_bytes) {
                        kv_pool.release_from(slot, 0, batch_fence);
                        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                        kv_pool.complete_release(batch_fence);
                        return reject("ram_page_missing");
                    }
                    h2d_jobs.push_back(H2dRestoreJob{phys, it->second.bytes.data()});
                    if (remaining_ram > 0) --remaining_ram;
                }
            }

            // Copy all restored pages layer-major into VRAM paged_global_k/v and order before attention.
            const double t_h2d0 = now_sec();
            auto& w = ws[0];
            const size_t lpb = ram_kv_layer_page_bytes;
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (!h2d_jobs.empty() && ram_kv_stage_half_bytes >= ram_kv_page_total_bytes &&
                ram_kv_stage[0] && ram_kv_stage[1]) {
                const size_t max_per_chunk = std::max<size_t>(1u, ram_kv_stage_half_bytes / ram_kv_page_total_bytes);
                cudaStream_t cstream = (ram_kv_async_env && w.ram_kv_stream) ? w.ram_kv_stream : w.stream;
                if (cstream != w.stream) {
                    GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ram_kv_src.get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(cstream, w.ev_ram_kv_src.get(), 0));
                }
                int cur_slot = 0;
                int last_slot = -1;
                for (size_t off = 0; off < h2d_jobs.size(); off += max_per_chunk) {
                    const size_t cnt = std::min(max_per_chunk, h2d_jobs.size() - off);
                    wait_ram_kv_stage_slot(cur_slot);
                    uint8_t* stage_base = ram_kv_stage[cur_slot].get();
                    for (size_t i = 0; i < cnt; ++i) {
                        std::memcpy(stage_base + i * ram_kv_page_total_bytes,
                                    h2d_jobs[off + i].src,
                                    ram_kv_page_total_bytes);
                    }
                    for (int g = 0; g < n_global_layers; ++g) {
                        uint8_t* pk_base = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                        uint8_t* pv_base = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                        const size_t k_off_in_page = static_cast<size_t>(g) * 2u * lpb;
                        const size_t v_off_in_page = k_off_in_page + lpb;
                        for (size_t i = 0; i < cnt; ++i) {
                            const size_t phys_off = static_cast<size_t>(h2d_jobs[off + i].phys) * lpb;
                            const uint8_t* page_src = stage_base + i * ram_kv_page_total_bytes;
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                                pk_base + phys_off, page_src + k_off_in_page, lpb, cudaMemcpyHostToDevice, cstream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                                pv_base + phys_off, page_src + v_off_in_page, lpb, cudaMemcpyHostToDevice, cstream));
                        }
                    }
                    GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ram_kv_done[cur_slot].get(), cstream));
                    ram_kv_stage_busy[cur_slot] = true;
                    last_slot = cur_slot;
                    cur_slot ^= 1;
                }
                upload_slot_page_table_range(slot, 0, avail_pages - 1);
                if (last_slot >= 0) {
                    if (cstream != w.stream) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ram_kv_done[last_slot].get(), 0));
                    } else {
                        wait_ram_kv_stage_slot(last_slot);
                    }
                }
            } else {
                for (int g = 0; g < n_global_layers; ++g) {
                    uint8_t* pk_base = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                    uint8_t* pv_base = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                    const size_t k_off_in_page = static_cast<size_t>(g) * 2u * lpb;
                    const size_t v_off_in_page = k_off_in_page + lpb;
                    for (const auto& job : h2d_jobs) {
                        const size_t phys_off = static_cast<size_t>(job.phys) * lpb;
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            pk_base + phys_off, job.src + k_off_in_page, lpb, cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            pv_base + phys_off, job.src + v_off_in_page, lpb, cudaMemcpyHostToDevice, w.stream));
                    }
                }
                upload_slot_page_table_range(slot, 0, avail_pages - 1);
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            }
            const double h2d_ms = (now_sec() - t_h2d0) * 1000.0;
            ram_kv_restores += static_cast<uint64_t>(h2d_jobs.size());
            std::fprintf(stderr,
                         "[glimmer] ram_kv_swap restore: slot=%d restored=%zu/%lld pages (%.1f MiB H2D in %.1f ms, reused=%d)\n",
                         slot, h2d_jobs.size(), static_cast<long long>(avail_pages),
                         static_cast<double>(h2d_jobs.size() * ram_kv_page_total_bytes) / (1024.0 * 1024.0),
                         h2d_ms, avail_toks);
        }

        // Re-locate snapshot by unique `snap_tag` (safe even if swa_snapshots grew during evict_one_retained_slot).
        const SwaRadixSnapshot* snap_ptr = nullptr;
        for (const auto& s : swa_snapshots) {
            if (s.lru_seq == snap_tag) {
                snap_ptr = &s;
                break;
            }
        }
        if (!snap_ptr) {
            kv_pool.release_from(slot, 0, batch_fence);
            return reject("snapshot_evicted_during_restore");
        }
        bool snap_df_copied = false;
        restore_slot_tail_from_host(slot, *snap_ptr, snap_df_copied);
        if (snap_df_copied) {
            const int64_t snap_df_oldest = std::max<int64_t>(0, static_cast<int64_t>(snap_pos) - snap_df_count);
            const int64_t need_df_from = (draft_sw_win > 0)
                                             ? std::max<int64_t>(0, static_cast<int64_t>(avail_toks) - draft_sw_win)
                                             : 0;
            out_copied_df = (snap_df_oldest <= need_df_from);
            if (out_copied_df && out_df_oldest) *out_df_oldest = snap_df_oldest;
        }
        out_reused = avail_toks;
        out_swa_oldest = snap_swa_oldest;
        ++snapshot_radix_hits;
        return true;
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            // Reclaim deferred releases after GPU sync, spill/evict idle Radix pages to RAM, and lazily evict retained idle slots.
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) evict_idle_vram_to_ram(need);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            while (!prep.ok && evict_one_retained_slot(slot)) {
                const int64_t need2 = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
                if (need2 > 0) evict_idle_vram_to_ram(need2);
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok && slot != 0 && !batch_slots_state.empty() &&
                !batch_slots_state[0].active && !batch_slots_state[0].parked && kv_pool.active_pages[0] > 0) {
                release_solo_paged_slot0();
                invalidate_cache();
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok && drop_parked(slot)) {
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok) {
                err = prep.err;
                return false;
            }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }


    void copy_slot_dflash_ring(int from_slot, int to_slot) {
        if (from_slot == to_slot || !model.df_cfg.enabled || df_kv_slots_alloc <= 1) return;
        if (from_slot < 0 || from_slot >= df_kv_slots_alloc || to_slot < 0 || to_slot >= df_kv_slots_alloc) return;
        auto& w = ws[model.draft_device];
        const auto& dc = model.df_cfg;
        const size_t slot_bytes = df_slot_stride_elems * sizeof(__half);
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        for (int l = 0; l < dc.n_layers; ++l) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(to_slot) * df_slot_stride_elems,
                w.df_cache_k[static_cast<size_t>(l)] + static_cast<size_t>(from_slot) * df_slot_stride_elems,
                slot_bytes, cudaMemcpyDeviceToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(to_slot) * df_slot_stride_elems,
                w.df_cache_v[static_cast<size_t>(l)] + static_cast<size_t>(from_slot) * df_slot_stride_elems,
                slot_bytes, cudaMemcpyDeviceToDevice, w.stream));
        }
    }

    void ingest_draft_taps_slot(int slot, int T, int pos0) {
        if (!model.df_cfg.enabled || T <= 0 || df_kv_slots_alloc <= 1) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;
        wait_h_df_tap();
        for (int i = 0; i < T; ++i) {
            h_df_tap_slots.get()[i] = slot;
            h_df_tap_pos.get()[i] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        if (can_small_copy() && h_df_tap_slots.dev_ptr() && h_df_tap_pos.dev_ptr()) {
            const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T) * sizeof(int32_t));
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_df_row_slots, h_df_tap_slots.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_df_row_pos, h_df_tap_pos.dev_ptr(), tb},
                {}, {}, 2);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_slots, h_df_tap_slots.get(), static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_pos, h_df_tap_pos.get(), static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_df_tap_h2d.get(), w.stream));
        h_df_tap_busy = true;
        project(w, model.df_fc, w.taps, w.df_ctx, T, false, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, l > 0, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            project(w, dl.wv, w.df_ctx, w.v, T, true, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            kernels::k_qk_norm_rope_kv_batched_df<<<
                dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l],
                w.d_df_row_slots, w.d_df_row_pos, df_slot_stride_elems,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, dcap, false);
        }
    }

    void ingest_draft_taps_batched(int T_exec, const int32_t* src_rows, const int32_t* slots,
                                   const int32_t* abs_pos, int total_commit) {
        if (!model.df_cfg.enabled || total_commit <= 0 || df_kv_slots_alloc <= 1) return;
        const auto& dc = model.df_cfg;
        const int H = model.cfg.n_embd;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;
        const int row_floats = 5 * H;

        const bool pad_graph16 = !ref_f32_mode && !prof_ops_active && total_commit >= 4 && total_commit <= 16 &&
                                 ((row_floats & 31) == 0) &&
                                 will_use_q8_1_proj(w, model.df_fc, 16, /*is_batched_decode=*/true);
        const int T_tap = pad_graph16 ? 16 : total_commit;
        const bool use_fused_q8 = !ref_f32_mode && ((row_floats & 31) == 0) &&
                                  will_use_q8_1_proj(w, model.df_fc, T_tap, /*is_batched_decode=*/true);

        wait_h_df_tap();
        for (int i = 0; i < total_commit; ++i) {
            h_df_tap_src_rows.get()[i] = src_rows[i];
            h_df_tap_slots.get()[i] = slots[i];
            h_df_tap_pos.get()[i] = abs_pos[i];
        }
        for (int i = total_commit; i < T_tap; ++i) {
            h_df_tap_src_rows.get()[i] = -1;
            h_df_tap_slots.get()[i] = -1;
            h_df_tap_pos.get()[i] = -1;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        if (can_small_copy() && h_df_tap_src_rows.dev_ptr() && h_df_tap_slots.dev_ptr() && h_df_tap_pos.dev_ptr()) {
            const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_tap) * sizeof(int32_t));
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_df_tap_src_rows, h_df_tap_src_rows.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_df_row_slots, h_df_tap_slots.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_df_row_pos, h_df_tap_pos.dev_ptr(), tb},
                {}, 3);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_tap_src_rows, h_df_tap_src_rows.get(), static_cast<size_t>(T_tap) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_slots, h_df_tap_slots.get(), static_cast<size_t>(T_tap) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_pos, h_df_tap_pos.get(), static_cast<size_t>(T_tap) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_df_tap_h2d.get(), w.stream));
        h_df_tap_busy = true;

        bool tap_kv_q8 = !ref_f32_mode && ((dc.n_embd & 31) == 0);
        for (int l = 0; l < dc.n_layers && tap_kv_q8; ++l) {
            const auto& dl = model.df_layers[l];
            if (!will_use_q8_1_proj(w, dl.wk, T_tap, /*is_batched_decode=*/true) ||
                !will_use_q8_1_proj(w, dl.wv, T_tap, /*is_batched_decode=*/true)) {
                tap_kv_q8 = false;
            }
        }

        auto run_tap_body = [&]() {
            if (use_fused_q8) {
                const int n_blks = row_floats >> 5;
                kernels::k_compact_f32_to_q8_1<<<
                    dim3(static_cast<unsigned>((n_blks + 7) / 8), static_cast<unsigned>(T_tap)),
                    256, 0, w.stream>>>(
                    w.taps, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), w.d_df_tap_src_rows, row_floats);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, model.df_fc, w.taps, w.df_ctx, T_tap, /*reuse_q8_1=*/true, /*is_batched_decode=*/true);
            } else {
                if (T_exec + T_tap > w.taps_rows) {
                    throw std::runtime_error("ingest_draft_taps_batched: taps scratch overflow");
                }
                float* compact_taps = w.taps + static_cast<size_t>(T_exec) * static_cast<size_t>(row_floats);
                kernels::k_compact_f32_rows<<<
                    dim3(static_cast<unsigned>(((row_floats >> 2) + 255) / 256), static_cast<unsigned>(T_tap)),
                    256, 0, w.stream>>>(w.taps, compact_taps, w.d_df_tap_src_rows, row_floats);
                project(w, model.df_fc, compact_taps, w.df_ctx, T_tap, false, /*is_batched_decode=*/true);
            }
            if (tap_kv_q8) {
                kernels::launch_rmsnorm_q8_1(
                    w.df_ctx, model.df_hidden_norm.d_ptr, nullptr,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T_tap, dc.n_embd, dc.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                kernels::launch_rmsnorm(
                    w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T_tap, dc.n_embd, dc.rms_eps, w.stream);
            }
            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[l];
                project(w, dl.wk, w.df_ctx, w.k, T_tap, tap_kv_q8 || (l > 0), /*is_batched_decode=*/true);
                project(w, dl.wv, w.df_ctx, w.v, T_tap, true, /*is_batched_decode=*/true);
                kernels::k_qk_norm_rope_kv_batched_df<<<
                    dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T_tap)),
                    static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                    nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[l], w.df_cache_v[l],
                    w.d_df_row_slots, w.d_df_row_pos, df_slot_stride_elems,
                    dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, dcap, false);
            }
        };

        if (pad_graph16) {
            if (!run_or_capture_graph(model.draft_device, w.stream, graph_df_tap_ingest16,
                                      graph_df_tap_ingest16_state, run_tap_body, nullptr, /*warmup_first=*/true)) {
                run_tap_body();
            }
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            run_tap_body();
        }
    }

    void draft_propose_batched_body_gpu(DeviceWorkspace& w, int B_df, int M, int offer_k,
                                        bool gpu_anchor_emb, bool gpu_sel_in_graph,
                                        bool use_tree = false) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int T_df = B_df * M;
        const int K_tot = B_df * offer_k;
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        const int df_splits = (T_df <= 32) ? 8 : 4;
        const bool can_q8_df = (T_df <= 64);

        if (gpu_anchor_emb) {
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.df_anchor, w.res,
                B_df, H, cfg.vocab_size, w.stream, /*rms_norm=*/false, 0.0f);
        }
        kernels::k_init_df_x_batched<<<
            dim3(static_cast<unsigned>(((H >> 2) + 255) / 256), static_cast<unsigned>(B_df)),
            256, 0, w.stream>>>(w.res, w.df_mask_emb, w.df_x, M, H);
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, T_df, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, T_df, false, /*is_batched_decode=*/true);
            const bool qkv_quant = !ref_f32_mode && can_q8_df && ((H & 31) == 0) &&
                                   will_use_q8_1_proj(w, dl.wq, T_df, /*is_batched_decode=*/true) &&
                                   will_use_q8_1_proj(w, dl.wk, T_df, /*is_batched_decode=*/true) &&
                                   will_use_q8_1_proj(w, dl.wv, T_df, /*is_batched_decode=*/true);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                T_df, H, 0, w.stream, M);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            bool df_qkv_fused = false;
            if (!ref_f32_mode && qkv_quant && allow_tc16(w) && T_df >= 4 && T_df <= 16 &&
                dl.wq.qtype == dl.wk.qtype && dl.wq.qtype == dl.wv.qtype &&
                dl.wq.nvfp4_scale == 1.0f && dl.wk.nvfp4_scale == 1.0f && dl.wv.nvfp4_scale == 1.0f) {
                df_qkv_fused = hip_wmma::dispatch_triple_grid_int8(
                    dl.wq.qtype,
                    dl.wq.d_ptr, w.q, dl.wq.n_out,
                    dl.wk.d_ptr, w.k, dl.wk.n_out,
                    dl.wv.d_ptr, w.v, dl.wv.n_out,
                    w.q8_1, dl.wq.n_in, T_df, w.stream,
                    w.kv_part_o, w.kv_part_o_floats);
            }
            if (!df_qkv_fused) {
                project(w, dl.wq, w.df_prep, w.q, T_df, qkv_quant, /*is_batched_decode=*/true);
                project(w, dl.wk, w.df_prep, w.k, T_df, qkv_quant, /*is_batched_decode=*/true);
                project(w, dl.wv, w.df_prep, w.v, T_df, qkv_quant, /*is_batched_decode=*/true);
            }

            kernels::k_qk_norm_rope_kv_batched_df<<<
                dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(T_df)),
                static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l],
                w.d_df_row_slots, w.d_df_row_pos, df_slot_stride_elems,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, dcap, false);

            const dim3 df_g1(static_cast<unsigned>(dc.n_kv),
                             static_cast<unsigned>(B_df * ((M + 1) / 2)),
                             static_cast<unsigned>(df_splits));
            if (use_fast_exp2 && !ref_f32_mode) {
                kernels::k_gqa4_attention_fp16_split_batched_df_s1<true><<<df_g1, 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l],
                    w.kv_part_o, w.kv_part_m, w.kv_part_l,
                    w.d_df_batch_slots, w.d_df_batch_kv_len, df_slot_stride_elems,
                    M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, df_splits, df_splits);
            } else {
                kernels::k_gqa4_attention_fp16_split_batched_df_s1<false><<<df_g1, 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l],
                    w.kv_part_o, w.kv_part_m, w.kv_part_l,
                    w.d_df_batch_slots, w.d_df_batch_kv_len, df_slot_stride_elems,
                    M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, df_splits, df_splits);
            }
            static const bool fuse_reduce_q8_df = []() {
                const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8");
                return !(e && e[0] == '0');
            }();
            const bool df_wo_q8 = fuse_reduce_q8_df && can_q8_df &&
                                  ((dc.n_head * dc.head_dim) & 31) == 0 && dc.head_dim <= 128 &&
                                  will_use_q8_1_proj(w, dl.wo, T_df, /*is_batched_decode=*/true);
            kernels::launch_gqa_split_reduce(
                w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                T_df, dc.n_head, dc.head_dim, df_splits, df_splits, w.stream,
                nullptr, nullptr, nullptr, nullptr,
                df_wo_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr);
            if (df_wo_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            project(w, dl.wo, w.attn_out, w.branch, T_df, df_wo_q8, /*is_batched_decode=*/true);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, T_df, H, 1, dc.rms_eps, w.stream, 0, M, 0);

            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, T_df, false, /*is_batched_decode=*/true);
            const bool gu_quant = !ref_f32_mode && can_q8_df && ((H & 31) == 0) &&
                                  will_use_q8_1_proj(w, dl.wffn_gate, T_df, /*is_batched_decode=*/true) &&
                                  will_use_q8_1_proj(w, dl.wffn_up, T_df, /*is_batched_decode=*/true);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                T_df, H, 0, w.stream, M);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool dn_quant = !ref_f32_mode && can_q8_df && ((I & 31) == 0) &&
                                  will_use_q8_1_proj(w, dl.wffn_down, T_df, /*is_batched_decode=*/true);
            static const bool fuse_ffn_wmma_df = []() {
                const char* e = std::getenv("GLIMMER_FUSE_FFN_WMMA");
                return !(e && *e && std::atoi(e) == 0);
            }();
            bool df_ffn_fused_done = false;
            if (fuse_ffn_wmma_df && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                T_df >= 4 && T_df <= 16 && allow_tc16(w) &&
                hip_wmma::supports_ffn_fused_q8_1(dl.wffn_gate.qtype, dl.wffn_up.qtype, H, I) &&
                will_use_q8_1_proj(w, dl.wffn_down, T_df, /*is_batched_decode=*/true)) {
                if (hip_wmma::dispatch_ffn_swiglu_to_q8_1(
                        dl.wffn_gate.qtype, dl.wffn_up.qtype, dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr,
                        w.q8_1, w.ffn_q8_1, H, I, T_df, w.stream)) {
                    if (!hip_wmma::dispatch_int8(dl.wffn_down.qtype, dl.wffn_down.d_ptr,
                                                 w.ffn_q8_1, w.branch, I, H, T_df, w.stream,
                                                 w.kv_part_o, w.kv_part_o_floats,
                                                 w.splitk_counters, w.sm_count)) {
                        if (!glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr,
                                               w.ffn_q8_1, w.branch, I, H, T_df, w.stream)) {
                            throw std::runtime_error("glimmer_gemv_q8_1 batched draft down failed on layer " + std::to_string(l));
                        }
                    }
                    maybe_apply_nvfp4_scale(w, dl.wffn_down, w.branch, T_df);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    df_ffn_fused_done = true;
                }
            }
            if (!df_ffn_fused_done) {
                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, T_df, gu_quant, /*is_batched_decode=*/true);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, T_df, gu_quant, /*is_batched_decode=*/true);

                if (dn_quant) {
                    kernels::launch_swiglu_quant_q8_1(
                        w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T_df * I, false, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::k_swiglu_inplace<<<(((T_df * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, T_df * I);
                }
                project(w, dl.wffn_down, w.ffn_act, w.branch, T_df, dn_quant, /*is_batched_decode=*/true);
            }

            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const bool lm_q8 = !ref_f32_mode && last_df && ((H & 31) == 0) &&
                               will_use_q8_1_proj(w, model.output_weight_draft, K_tot, /*is_batched_decode=*/true);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                T_df, H, 1, dc.rms_eps, w.stream, 0, M, last_df ? offer_k : 0);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        // Score ONLY K_tot = B_df * offer_k rows through the 202K LM head + selector!
        const bool reuse_lm_q8 = !ref_f32_mode && ((H & 31) == 0) &&
                                 will_use_q8_1_proj(w, model.output_weight_draft, K_tot, /*is_batched_decode=*/true);
        bool df_lm_fused_done = false;
        if (fuse_lm_topk && !ref_f32_mode && allow_tc16(w) && K_tot >= 4 && K_tot <= 16 &&
            w.logits != nullptr &&
            hip_wmma::supports_lm_head_fused_qtype(model.output_weight_draft.qtype, H)) {
            if (!reuse_lm_q8 || !w.q8_1_valid) {
                glimmer_quantize_q8_1(w.df_norm, w.q8_1, H, K_tot, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const size_t scratch_b = static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
            df_lm_fused_done = hip_wmma::dispatch_lm_head_topk16(
                model.output_weight_draft.qtype, model.output_weight_draft.d_ptr, w.q8_1,
                w.logits, scratch_b, w.df_cands, w.df_cand_cnt,
                H, cfg.vocab_size, K_tot, dc.logit_scale, dc.logit_softcap, w.sm_count, w.stream);
        }
        if (!df_lm_fused_done) {
            project(w, model.output_weight_draft, w.df_norm, w.logits, K_tot, reuse_lm_q8, /*is_batched_decode=*/true);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                K_tot, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream);
        }
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, K_tot,
                reuse_lm_q8 && w.q8_1_valid && will_use_q8_1_proj(w, model.df_sel_hidden, K_tot, /*is_batched_decode=*/true),
                /*is_batched_decode=*/true);
        if (gpu_sel_in_graph) {
            if (use_tree && B_df == 1 && offer_k == 15 && w.d_tree_meta != nullptr) {
                kernels::k_dflash_selector_tree16<<<1, 512, 0, w.stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.d_tree_meta, w.d_tree_cand_q, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.df_sample_state,
                    dflash_tree_max_sib, dflash_tree_temp_inv, dflash_tree_alpha,
                    use_dflash_graft ? w.d_df_graft : nullptr,
                    dflash_tree_beta0, dflash_tree_beta_deep,
                    dflash_online_cal ? w.d_tree_cand_scores : nullptr,
                    dflash_tree_adapt ? 1 : 0, dflash_tree_sharp);
            } else {
                float* batch_cand_sc = (dflash_online_cal || env_batch_df_adapt()) ? w.df_cand_scores : nullptr;
                kernels::k_dflash_selector_chain_batched<<<static_cast<unsigned>(B_df), 512, 0, w.stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.df_anchor,
                    offer_k, dc.selector_rank, cfg.vocab_size, w.df_cand_cnt,
                    w.df_cand_q, w.df_sample_state, batch_cand_sc);
            }
        }
    }

    // Propose offer_k draft tokens per slot across B_df active slots in ONE batched DFlash-2 forward pass.
    // Writes [B_df * (offer_k + 1)] IDs into out_ids (out_ids[b*(offer_k+1) + 0] == anchors[b]).
    bool draft_propose_batched(const std::vector<int>& slots,
                               const std::vector<int>& df_pos,
                               const std::vector<int32_t>& anchors,
                               int offer_k,
                               std::vector<int32_t>& out_ids,
                               std::vector<float>* out_conf = nullptr,
                               const std::vector<float>* inv_temps = nullptr,
                               bool* out_used_stochastic = nullptr) {
        if (out_used_stochastic) *out_used_stochastic = false;
        const auto& dc = model.df_cfg;
        const int B_df = static_cast<int>(slots.size());
        const int min_even_m = ((offer_k + 1) + 1) & ~1;
        // Default M targets T_df = B_df * M <= 16 (keeps Q4_K draft locked on the ~4.3ms BM=16 WMMA tile!).
        const int auto_m = std::clamp(((16 / std::max(1, B_df)) & ~1), min_even_m, dc.block_size);
        const int M = (batch_df_m_override > 0)
                          ? std::clamp(batch_df_m_override, min_even_m, dc.block_size)
                          : auto_m;
        const int T_df = B_df * M;
        const int K_tot = B_df * offer_k;
        const int H = dc.n_embd;
        if (!dc.enabled || B_df < 1 || B_df > 8 || offer_k < 1 || offer_k > 15 || K_tot > 32) return false;

        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        bool any_stoch = false;
        for (int b = 0; b < B_df; ++b) {
            const int s = slots[static_cast<size_t>(b)];
            h_df_anchors.get()[b] = anchors[static_cast<size_t>(b)];
            h_df_batch_slots.get()[b] = s;
            h_df_batch_kv_len.get()[b] = df_pos[static_cast<size_t>(b)] + M;
            if (draft_kv_ring_cap > 0 && s >= 0 && s < parallel_slots) {
                auto& sst = batch_slots_state[static_cast<size_t>(s)];
                const int64_t ev_df = static_cast<int64_t>(df_pos[static_cast<size_t>(b)] + M) - draft_kv_ring_cap;
                if (ev_df > sst.df_oldest) sst.df_oldest = ev_df;
            }
            if (gpu_sel_in_graph && w.df_sample_state && s >= 0 && s < parallel_slots) {
                auto& sst = batch_slots_state[static_cast<size_t>(s)];
                const float ts = dflash_online_cal ? sst.online_cal.current_scale(dflash_temp_scale) : dflash_temp_scale;
                auto ds = make_draft_sample_state(&sst.opts, &sst.rng, static_cast<uint32_t>(sst.pos), ts);
                if (ds.inv_temp > 0.0f) any_stoch = true;
                h_df_sample_state.get()[b] = ds;
            }
            for (int m = 0; m < M; ++m) {
                h_df_row_slots.get()[b * M + m] = s;
                h_df_row_pos.get()[b * M + m] = df_pos[static_cast<size_t>(b)] + m;
            }
        }
        if (out_used_stochastic) *out_used_stochastic = (gpu_sel_in_graph && any_stoch);

        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.df_anchor, h_df_anchors.get(), static_cast<size_t>(B_df) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (gpu_sel_in_graph && w.df_sample_state) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.df_sample_state, h_df_sample_state.get(),
                static_cast<size_t>(B_df) * sizeof(kernels::DraftSampleState),
                cudaMemcpyHostToDevice, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_df_batch_slots, h_df_batch_slots.get(), static_cast<size_t>(B_df) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_df_batch_kv_len, h_df_batch_kv_len.get(), static_cast<size_t>(B_df) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_df_row_slots, h_df_row_slots.get(), static_cast<size_t>(T_df) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_df_row_pos, h_df_row_pos.get(), static_cast<size_t>(T_df) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (!gpu_anchor_emb) {
            wait_h_emb();
            model.dequant_embeddings_to_f32(anchors.data(), B_df, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(B_df) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
        }

        auto run_body = [&]() {
            draft_propose_batched_body_gpu(w, B_df, M, offer_k, gpu_anchor_emb, gpu_sel_in_graph);
        };
        const int gidx = B_df - 1;
        if (!prof_ops_active && gpu_anchor_emb && gpu_sel_in_graph && gidx >= 0 && gidx < 8) {
            if (graph_draft_batch[gidx] &&
                (graph_draft_batch_k[gidx] != offer_k || graph_draft_batch_m[gidx] != M)) {
                cudaGraphExecDestroy(graph_draft_batch[gidx]);
                graph_draft_batch[gidx] = nullptr;
                graph_draft_batch_state[gidx] = 0;
            }
            graph_draft_batch_k[gidx] = offer_k;
            graph_draft_batch_m[gidx] = M;
            if (!run_or_capture_graph(model.draft_device, w.stream, graph_draft_batch[gidx],
                                      graph_draft_batch_state[gidx], run_body, nullptr, /*warmup_first=*/true)) {
                run_body();
            }
        } else {
            run_body();
        }

        out_ids.resize(static_cast<size_t>(B_df) * static_cast<size_t>(offer_k + 1));
        if (gpu_sel_in_graph) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_out_ids.get(), w.df_ids, out_ids.size() * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            const bool copy_conf = (out_conf != nullptr && h_df_cands.get() != nullptr && K_tot <= 32);
            if (copy_conf) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_df_cands.get(), w.df_cands, static_cast<size_t>(K_tot) * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyDeviceToHost, w.stream));
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            std::memcpy(out_ids.data(), h_out_ids.get(), out_ids.size() * sizeof(int32_t));
            if (copy_conf) {
                out_conf->assign(static_cast<size_t>(K_tot), 0.0f);
                for (int b = 0; b < B_df; ++b) {
                    const float inv_t = (inv_temps && b < static_cast<int>(inv_temps->size()) && (*inv_temps)[static_cast<size_t>(b)] > 0.0f)
                                            ? std::clamp((*inv_temps)[static_cast<size_t>(b)], 0.5f, 4.0f)
                                            : 1.0f;
                    for (int d = 0; d < offer_k; ++d) {
                        const int k_row = b * offer_k + d;
                        const kernels::DraftCand* c = h_df_cands.get() + static_cast<size_t>(k_row) * 16u;
                        float mx = -1e30f;
                        for (int j = 0; j < 16; ++j) {
                            if (c[j].id >= 0 && std::isfinite(c[j].score)) {
                                mx = std::max(mx, c[j].score);
                            }
                        }
                        if (mx > -1e29f) {
                            // Unbiased distribution-only confidence h(q_d) = max_c q_d(c) = 1 / sum_e:
                            // strictly independent of the sampled token x_d so adaptive verify width is 0-KLD exact!
                            float sum_e = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                if (c[j].id >= 0 && std::isfinite(c[j].score)) {
                                    sum_e += std::exp((c[j].score - mx) * inv_t);
                                }
                            }
                            const float h_max = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                            (*out_conf)[static_cast<size_t>(k_row)] = h_max;
                        }
                    }
                }
            }
        } else if (host_selector.ready() && K_tot <= 15) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, static_cast<size_t>(K_tot) * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, static_cast<size_t>(K_tot) * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, static_cast<size_t>(K_tot) * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            // Pad single-slot chain15 call per batch item (takes first offer_k entries).
            std::vector<kernels::DraftCand> tmp_cands(15u * 16u);
            std::vector<uint8_t> tmp_cnt(15u, 0);
            std::vector<float> tmp_gate(15u * static_cast<size_t>(dc.selector_rank), 0.0f);
            for (int b = 0; b < B_df; ++b) {
                std::fill(tmp_cnt.begin(), tmp_cnt.end(), 0);
                std::memcpy(tmp_cands.data(), h_df_cands.get() + static_cast<size_t>(b * offer_k) * 16u,
                            static_cast<size_t>(offer_k) * 16u * sizeof(kernels::DraftCand));
                std::memcpy(tmp_cnt.data(), h_df_cand_cnt.get() + static_cast<size_t>(b * offer_k),
                            static_cast<size_t>(offer_k) * sizeof(uint8_t));
                std::memcpy(tmp_gate.data(), h_df_gate.get() + static_cast<size_t>(b * offer_k) * static_cast<size_t>(dc.selector_rank),
                            static_cast<size_t>(offer_k) * static_cast<size_t>(dc.selector_rank) * sizeof(float));
                host_selector.select_chain15(
                    tmp_cands.data(), tmp_gate.data(),
                    h_df_ids_sel.get(), h_df_cand_q_sel.get(),
                    anchors[static_cast<size_t>(b)], tmp_cnt.data());
                std::memcpy(out_ids.data() + static_cast<size_t>(b * (offer_k + 1)),
                            h_df_ids_sel.get(), static_cast<size_t>(offer_k + 1) * sizeof(int32_t));
            }
        } else {
            return false;
        }
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const size_t copy_tokens = static_cast<size_t>(std::min(n_tokens, batch_swa_cap));
        const size_t copy_bytes = copy_tokens * swa_rb;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
            auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pk + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pk + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pv + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pv + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
        }
    }

    // Cheap O(1) page-table probe deciding whether cross-slot Shared-Page allrows_wmma wins over
    // per-group split_wmma. Shared prefixes (n_uniq ~ 1) gain 2-4x KV bandwidth reduction in allrows;
    // divergent multi-agent contexts (n_uniq = 2..4) avoid 67-75% wave idling by routing to split_wmma.
    bool should_use_allrows_attn(const std::vector<int>& slots_vec) const {
        static const int shared_mode = []() {
            const char* e = std::getenv("GLIMMER_SHARED_PAGE_ATTN");
            if (!e || !*e) return 1;  // 1=auto, 0=always split_wmma, 2=always allrows_wmma
            return std::atoi(e);
        }();
        if (shared_mode == 0) return false;
        if (shared_mode == 2) return true;
        const int n_s = static_cast<int>(slots_vec.size());
        if (n_s <= 0) return false;
        if (n_s == 1) {
            static const bool b1_allrows = []() {
                const char* e = std::getenv("GLIMMER_SHARED_PAGE_B1");
                return e && e[0] == '1';
            }();
            return b1_allrows;
        }
        int64_t max_p = 0;
        for (int s : slots_vec) {
            if (s >= 0 && s < parallel_slots) {
                max_p = std::max(max_p, kv_pool.active_pages[static_cast<size_t>(s)]);
            }
        }
        if (max_p <= 0) return false;
        constexpr int kSamples = 32;
        const int64_t step = std::max<int64_t>(1, max_p / kSamples);
        int tot_mapped = 0;
        int tot_uniq = 0;
        int32_t seen[16];
        for (int64_t p = 0; p < max_p; p += step) {
            int nu = 0;
            for (int s : slots_vec) {
                if (s < 0 || s >= parallel_slots) continue;
                if (p >= kv_pool.active_pages[static_cast<size_t>(s)]) continue;
                const int32_t pg = kv_pool.slot_pt(s)[p];
                if (pg < 0) continue;
                ++tot_mapped;
                bool dup = false;
                for (int u = 0; u < nu; ++u) {
                    if (seen[u] == pg) { dup = true; break; }
                }
                if (!dup && nu < 16) seen[nu++] = pg;
            }
            tot_uniq += nu;
        }
        if (tot_mapped <= 0) return false;
        const int saved = tot_mapped - tot_uniq;
        // Require >=50% deduplication savings (e.g. avg_uniq <= 2.0 at B=4, <= 1.5 at B=3, == 1.0 at B=2).
        return (saved * 2 >= tot_mapped);
    }

    struct PackedPrefillSeg {
        int slot = -1;
        int pos0 = 0;
        int row0 = 0;
        int T = 0;
        bool want_taps = false;
    };

    void ingest_draft_taps_packed(const std::vector<PackedPrefillSeg>& segs, int T_total) {
        if (!model.df_cfg.enabled || T_total <= 0 || df_kv_slots_alloc <= 1) return;
        bool any_taps = false;
        for (const auto& sg : segs) {
            if (sg.want_taps && sg.T > 0) { any_taps = true; break; }
        }
        if (!any_taps) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;
        wait_h_df_tap();
        for (int i = 0; i < T_total; ++i) {
            h_df_tap_slots.get()[i] = -1;
            h_df_tap_pos.get()[i] = -1;
        }
        for (const auto& sg : segs) {
            if (!sg.want_taps) continue;
            for (int i = 0; i < sg.T; ++i) {
                h_df_tap_slots.get()[sg.row0 + i] = sg.slot;
                h_df_tap_pos.get()[sg.row0 + i] = sg.pos0 + i;
            }
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        if (can_small_copy() && h_df_tap_slots.dev_ptr() && h_df_tap_pos.dev_ptr()) {
            const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_total) * sizeof(int32_t));
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_df_row_slots, h_df_tap_slots.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_df_row_pos, h_df_tap_pos.dev_ptr(), tb},
                {}, {}, 2);
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_slots, h_df_tap_slots.get(), static_cast<size_t>(T_total) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_df_row_pos, h_df_tap_pos.get(), static_cast<size_t>(T_total) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_df_tap_h2d.get(), w.stream));
        h_df_tap_busy = true;
        project(w, model.df_fc, w.taps, w.df_ctx, T_total, false, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T_total, dc.n_embd, dc.rms_eps, w.stream);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T_total, l > 0, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            project(w, dl.wv, w.df_ctx, w.v, T_total, true, false, true, hip_wmma::Bf16GemmCaller::DraftIngest);
            kernels::k_qk_norm_rope_kv_batched_df<<<
                dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T_total)),
                static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l],
                w.d_df_row_slots, w.d_df_row_pos, df_slot_stride_elems,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, dcap, false);
        }
    }

    // Core single-GPU paged forward body used for BOTH paged prefill (T tokens of 1..N packed slots) and batched decode/verify.
    void forward_paged_body(int B, const int32_t* d_sids, const int32_t* d_spos,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode,
                            int n_attn_groups = 0, int prefill_slot = -1, int prefill_pos0 = -1,
                            bool prefer_allrows_attn = true, bool use_solo_argmax = false,
                            int max_attn_group_len = 4,
                            const uint16_t* d_tree_mask = nullptr,
                            const int32_t* d_tree_depth = nullptr,
                            const std::vector<PackedPrefillSeg>* packed_segs = nullptr) {
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (will_use_q8_1_proj(w, model.layers[0].wq, B, is_batched_decode)) {
            const bool l0_all_q8 = layer_attn_all_q8_1(w, 0, B, is_batched_decode);
            kernels::launch_rmsnorm_q8_1(
                w.res, model.layers[0].attn_norm.d_ptr, l0_all_q8 ? nullptr : w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else if (can_prefill_emit_bf16_attn(w, 0, B, is_batched_decode)) {
            kernels::launch_rmsnorm_bf16(
                w.res, model.layers[0].attn_norm.d_ptr, nullptr,
                reinterpret_cast<__nv_bfloat16*>(w.x_f16), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Bf16;
        } else {
            kernels::launch_rmsnorm(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        bool last_layer_fast_done = false;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            const hip_wmma::Bf16GemmCaller paged_caller =
                is_batched_decode ? hip_wmma::Bf16GemmCaller::BatchedDecode : hip_wmma::Bf16GemmCaller::TargetPrefill;
            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode, true, paged_caller);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode, true, paged_caller);
                    project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode, true, paged_caller);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                break;
            }
            // Phase 5A: Paged Final-Chunk Layer-52 Fast Path (strictly LastRaw / LastGreedyArgmax, never AllRaw/TailNRaw).
            static const bool last_layer_fast_paged = []() {
                const char* e = std::getenv("GLIMMER_LAST_LAYER_FAST");
                return !(e && e[0] == '0');
            }();
            if (last_layer_fast_paged && last_layer && !is_tap_layer && !ref_f32_mode &&
                !is_batched_decode && !lw.host_ffn.active() && !w.q8_1_valid && B > 64 &&
                (logit_mode == LogitMode::LastRaw || logit_mode == LogitMode::LastGreedyArgmax)) {
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, false, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, false, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    project(w, lw.wv, w.x_norm, w.v, B, true, false, true, hip_wmma::Bf16GemmCaller::TargetPrefill);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

                const float* x_last = w.x_norm + static_cast<size_t>(B - 1) * static_cast<size_t>(H);
                const float* res_last = w.res + static_cast<size_t>(B - 1) * static_cast<size_t>(H);
                const float* kv_last = kv_buf + static_cast<size_t>(B - 1) * static_cast<size_t>(2 * kv_dim);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                project(w, lw.wq, x_last, w.q, 1, false, false);
                project(w, lw.wgate, x_last, w.attn_gate, 1, true, false);
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, w.q, kv_last, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids + (B - 1), d_spos + (B - 1), w.d_page_tables, max_pages_per_slot, 64,
                    1, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                bool last_attn_done = false;
                bool last_wo_reuse_q8 = false;
                const bool gqa16_std_last = (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128);
                if (!is_local && w.has_wmma && gqa16_std_last && w.kv_part_o != nullptr && paged_wmma_split_mode > 0) {
                    const size_t row_floats = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
                    const int max_sp_fit = (row_floats > 0) ? static_cast<int>(w.kv_part_o_floats / row_floats) : 0;
                    const int eff_kv_splits = (kv_splits_align && w.sm_count > 0)
                                                  ? (kv_splits_t16_explicit
                                                         ? std::min(kv_splits_t16, w.sm_count)
                                                         : std::min(DeviceWorkspace::kMaxKvSplits, w.sm_count))
                                                  : kv_splits_t16;
                    const int num_sp = std::min(max_sp_fit, eff_kv_splits);
                    if (num_sp >= 1) {
                        last_attn_done = hip_fa::launch_paged_flash_split_allrows_wmma(
                            static_cast<int>(lfmt), w.q, ck, cv,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_sids + (B - 1), d_spos + (B - 1),
                            w.d_page_tables, max_pages_per_slot, 64,
                            1, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            attn_scale, num_sp, w.stream, num_sp);
                        if (last_attn_done) {
                            static const bool fuse_reduce_q8_last = []() {
                                const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8");
                                return !(e && e[0] == '0');
                            }();
                            const bool direct_wo_q8 = fuse_reduce_q8_last &&
                                                      ((cfg.n_head * cfg.head_dim) & 31) == 0 &&
                                                      cfg.head_dim <= 128 &&
                                                      will_use_q8_1_proj(w, lw.wo, 1, false);
                            kernels::launch_gqa_split_reduce(
                                w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                                1, cfg.n_head, cfg.head_dim, num_sp, num_sp, w.stream,
                                nullptr, nullptr, nullptr, w.attn_gate,
                                direct_wo_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                                d_sids + (B - 1));
                            if (direct_wo_q8) {
                                w.q8_1_valid = true;
                                w.x_f16_fmt = ActBufFormat::Invalid;
                                last_wo_reuse_q8 = true;
                            }
                        }
                    }
                }
                if (!last_attn_done) {
                    kernels::launch_gqa_paged_batched_decode(
                        lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                        d_sids + (B - 1), d_spos + (B - 1), w.d_page_tables, max_pages_per_slot, 64,
                        1, cfg.n_head, cfg.n_kv, cfg.head_dim,
                        sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);
                }
                project(w, lw.wo, w.attn_out, w.branch, 1, last_wo_reuse_q8, false);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, res_last, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                const bool ffn_in_q8 = will_use_q8_1_proj(w, lw.wffn_gate, 1, false);
                if (ffn_in_q8) {
                    const bool ffn_all_q8 = layer_ffn_all_q8_1(w, l, 1, false);
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                        ffn_all_q8 ? nullptr : w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        1, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        1, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool emit_next_q8 = next_lm_wants_q8_1(w, 1, logit_mode, false);
                run_ffn_and_post_norm(w, l, lw, 1, model.output_norm.d_ptr,
                                      /*is_batched_decode=*/false, emit_next_q8, !emit_next_q8);
                last_layer_fast_done = true;
                break;
            }

            // Q, K+V, Gate projections.
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            const float* kv_buf = w.k;
            if (!ref_f32_mode && kv_stacked && B >= 1 && B <= 3 &&
                !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                const bool time_qkvg = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(B);
                if (time_qkvg) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool ok_qkvg = glimmer_gemv_qkvg_q8_1(
                    lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                    lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                    lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                    w.q8_1, lw.wq.n_in, B, w.stream);
                if (ok_qkvg && time_qkvg) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wkv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms;
                    op_stats[0].calls += 3;
                    op_stats[0].bytes += btot;
                    if (btot > 0.0) {
                        const GpuMatrix* ms_arr[3] = {&lw.wq, &lw.wkv, &lw.wgate};
                        for (const GpuMatrix* m : ms_arr) {
                            if (m->qtype >= 0 && m->qtype < 64) {
                                qtype_stats[m->qtype].ms += ms * (static_cast<double>(m->bytes) / btot);
                                qtype_stats[m->qtype].calls += 1;
                                qtype_stats[m->qtype].bytes += static_cast<double>(m->bytes);
                            }
                        }
                    }
                } else if (!ok_qkvg) {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
            } else if (kv_stacked) {
                static const bool fuse_q_gate = []() {
                    const char* e = std::getenv("GLIMMER_FUSE_Q_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                bool qg_done = false;
                if (!ref_f32_mode && fuse_q_gate && B >= 4 && B <= 16 && allow_tc16(w) &&
                    lw.wq.n_in == lw.wgate.n_in &&
                    !lw.wq.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                    lw.wq.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f &&
                    hip_wmma::supports_pair_grid_int8(lw.wq.qtype, lw.wgate.qtype, lw.wq.n_in)) {
                    const bool time_qg = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(B);
                    if (time_qg) cudaEventRecord(ev_op0.get(), w.stream);
                    if (!reuse_in_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    }
                    qg_done = hip_wmma::dispatch_pair_grid_int8(
                        lw.wq.qtype, lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.qtype, lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, B, w.stream,
                        w.kv_part_o, w.kv_part_o_floats);
                    if (qg_done && time_qg) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wq.bytes + lw.wgate.bytes);
                        op_stats[0].ms += ms;
                        op_stats[0].calls += 2;
                        op_stats[0].bytes += btot;
                        if (lw.wq.qtype == lw.wgate.qtype && lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                            qtype_stats[lw.wq.qtype].ms += ms;
                            qtype_stats[lw.wq.qtype].calls += 2;
                            qtype_stats[lw.wq.qtype].bytes += btot;
                        } else if (btot > 0.0) {
                            const double fq = static_cast<double>(lw.wq.bytes) / btot;
                            const double fg = static_cast<double>(lw.wgate.bytes) / btot;
                            if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                                qtype_stats[lw.wq.qtype].ms += ms * fq;
                                qtype_stats[lw.wq.qtype].calls += 1;
                                qtype_stats[lw.wq.qtype].bytes += static_cast<double>(lw.wq.bytes);
                            }
                            if (lw.wgate.qtype >= 0 && lw.wgate.qtype < 64) {
                                qtype_stats[lw.wgate.qtype].ms += ms * fg;
                                qtype_stats[lw.wgate.qtype].calls += 1;
                                qtype_stats[lw.wgate.qtype].bytes += static_cast<double>(lw.wgate.bytes);
                            }
                        }
                    }
                }
                if (qg_done) {
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode, true, paged_caller);
                } else if (try_prefill_fused_wq_wkv(w, lw, B, is_batched_decode)) {
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode, true, paged_caller);
                } else {
                    const bool reuse_in_act = reuse_in_q8 || (w.x_f16_fmt == ActBufFormat::Bf16);
                    const bool qg_would_be_unsplit =
                        !ref_f32_mode && fuse_q_gate && B >= 4 && B <= 16 && allow_tc16(w) &&
                        lw.wq.n_in == lw.wgate.n_in &&
                        !lw.wq.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                        lw.wq.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f &&
                        (glimmer_canonical_logical_qtype(lw.wq.qtype) ==
                             glimmer_canonical_logical_qtype(lw.wgate.qtype) ||
                         lw.wq.n_out <= 512 || lw.wgate.n_out <= 512) &&
                        hip_wmma::supports_pair_grid_int8(
                            glimmer_canonical_logical_qtype(lw.wq.qtype),
                            glimmer_canonical_logical_qtype(lw.wgate.qtype), lw.wq.n_in);
                    project(w, lw.wq, w.x_norm, w.q, B, reuse_in_act, is_batched_decode, !qg_would_be_unsplit, paged_caller);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode, true, paged_caller);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode, !qg_would_be_unsplit, paged_caller);
                }
            } else {
                const bool reuse_in_act = reuse_in_q8 || (w.x_f16_fmt == ActBufFormat::Bf16);
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_act, is_batched_decode, true, paged_caller);
                project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode, true, paged_caller);
                project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode, true, paged_caller);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode, true, paged_caller);
                k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                       256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }
            prof_op_cat = -1;

            // QK-norm + RoPE + paged/per-slot-ring KV write + Attention.
            const bool time_pattn = prof_ops_active && ev_op0 && w.dev == 0 && prof_t_matches(B);
            if (time_pattn) cudaEventRecord(ev_op0.get(), w.stream);
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream, true, d_tree_depth);

            // Paged/SWA batched GQA attention WITH fused attn_gate sigmoid multiplication!
            const bool gqa16_std = (cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128);
            bool attn_done = false;
            bool wo_reuse_q8 = false;
            if (packed_segs != nullptr && !packed_segs->empty()) {
                const int q_dim = cfg.n_head * cfg.head_dim;
                for (const auto& seg : *packed_segs) {
                    if (seg.T <= 0) continue;
                    const float* seg_q = w.q + static_cast<size_t>(seg.row0) * static_cast<size_t>(q_dim);
                    const float* seg_gate = w.attn_gate + static_cast<size_t>(seg.row0) * static_cast<size_t>(q_dim);
                    float* seg_out = w.attn_out + static_cast<size_t>(seg.row0) * static_cast<size_t>(q_dim);
                    bool seg_ok = false;
                    if (!ref_f32_mode && seg.T >= 16 && paged_wmma_split_mode > 0 && w.has_wmma && gqa16_std) {
                        seg_ok = hip_fa::launch_paged_flash_prefill_wmma(
                            static_cast<int>(lfmt), seg_q, ck, cv, seg_gate, seg_out,
                            seg.slot, seg.pos0, w.d_page_tables, max_pages_per_slot, 64,
                            seg.T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale, w.stream,
                            w.tile_deq_buf, w.tile_deq_pool_bytes);
                    }
                    if (!seg_ok) {
                        kernels::launch_gqa_paged_batched_decode(
                            lfmt, seg_q, ck, cv, seg_gate, seg_out,
                            d_sids + seg.row0, d_spos + seg.row0,
                            w.d_page_tables, max_pages_per_slot, 64,
                            seg.T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            sw_win, swa_cap, attn_scale, ref_f32_mode ? false : use_fast_exp2, w.stream);
                    }
                }
                attn_done = true;
            } else if (!ref_f32_mode && d_tree_mask == nullptr && prefill_slot >= 0 && B >= 16 &&
                paged_wmma_split_mode > 0 && w.has_wmma && gqa16_std) {
                attn_done = hip_fa::launch_paged_flash_prefill_wmma(
                    static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                    prefill_slot, prefill_pos0, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale, w.stream,
                    w.tile_deq_buf, w.tile_deq_pool_bytes);
            } else if (!ref_f32_mode && n_attn_groups > 0 && w.has_wmma && gqa16_std && w.kv_part_o != nullptr &&
                       ((d_tree_mask != nullptr) || (paged_wmma_split_mode >= 2) ||
                        (paged_wmma_split_mode == 1 && !is_local))) {
                const size_t row_floats = static_cast<size_t>(B) * static_cast<size_t>(cfg.n_head) *
                                          static_cast<size_t>(cfg.head_dim);
                const int max_sp_fit = (row_floats > 0)
                                           ? static_cast<int>(w.kv_part_o_floats / row_floats)
                                           : 0;
                const int eff_kv_splits_t16 = (kv_splits_align && w.sm_count > 0)
                                                  ? (kv_splits_t16_explicit
                                                         ? std::min(kv_splits_t16, w.sm_count)
                                                         : std::min(DeviceWorkspace::kMaxKvSplits, w.sm_count))
                                                  : kv_splits_t16;
                const int want_sp = is_local
                                        ? (kv_splits_swa_explicit ? std::min(DeviceWorkspace::kMaxKvSplits, kv_splits_swa)
                                                                  : std::min(eff_kv_splits_t16, 8))
                                        : ((B <= 16) ? eff_kv_splits_t16 : 16);
                const int num_sp = std::min(max_sp_fit, want_sp);
                if (num_sp >= 1) {
                    if (d_tree_mask == nullptr && !is_local && prefer_allrows_attn && n_attn_groups >= 2 && B <= 16) {
                        attn_done = hip_fa::launch_paged_flash_split_allrows_wmma(
                            static_cast<int>(lfmt), w.q, ck, cv,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            d_sids, d_spos,
                            w.d_page_tables, max_pages_per_slot, 64,
                            B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            attn_scale, num_sp, w.stream, num_sp);
                    }
                    if (!attn_done) {
                        attn_done = hip_fa::launch_paged_flash_split_wmma(
                            static_cast<int>(lfmt), w.q, ck, cv,
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len,
                            w.d_page_tables, max_pages_per_slot, 64,
                            n_attn_groups, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            sw_win, swa_cap, attn_scale, num_sp, w.stream, num_sp, max_attn_group_len,
                            d_tree_mask, d_tree_depth);
                    }
                    if (attn_done) {
                        static const bool fuse_reduce_q8 = []() {
                            const char* e = std::getenv("GLIMMER_FUSE_REDUCE_Q8");
                            return !(e && e[0] == '0');
                        }();
                        const bool direct_wo_q8 = fuse_reduce_q8 &&
                                                  ((cfg.n_head * cfg.head_dim) & 31) == 0 &&
                                                  cfg.head_dim <= 128 &&
                                                  will_use_q8_1_proj(w, lw.wo, B, is_batched_decode);
                        kernels::launch_gqa_split_reduce(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            B, cfg.n_head, cfg.head_dim, num_sp, num_sp, w.stream,
                            nullptr, nullptr, nullptr, w.attn_gate,
                            direct_wo_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                            d_sids);
                        if (direct_wo_q8) {
                            w.q8_1_valid = true;
                            w.x_f16_fmt = ActBufFormat::Invalid;
                            wo_reuse_q8 = true;
                        }
                    }
                }
            }
            if (!attn_done && d_tree_mask != nullptr) {
                throw std::runtime_error("Paged tree attention requested without supported WMMA split-KV path");
            }
            if (!attn_done) {
                kernels::launch_gqa_paged_batched_decode(
                    lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sw_win, swa_cap, attn_scale, ref_f32_mode ? false : use_fast_exp2, w.stream);
            }
            if (time_pattn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            // Output projection + post-attn residual norm (1e-8f) + FFN pre-norm (1e-5f) + fused Q8_1 or BF16!
            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, B, wo_reuse_q8, is_batched_decode, true, paged_caller);
            prof_op_cat = -1;
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
            if (ffn_in_q8) {
                const bool ffn_all_q8 = layer_ffn_all_q8_1(w, l, B, is_batched_decode);
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                    ffn_all_q8 ? nullptr : w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (can_prefill_emit_bf16_ffn(w, l, B, is_batched_decode)) {
                kernels::launch_residual_rmsnorm_bf16(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr,
                    nullptr, reinterpret_cast<__nv_bfloat16*>(w.x_f16),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Bf16;
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            // FFN + post-FFN residual norm (1e-8f) + fused Q8_1 or BF16!
            const float* next_w = last_layer ? model.output_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr;
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                           : will_use_q8_1_proj(w, model.layers[l + 1].wq, B, is_batched_decode);
            const bool next_all_q8 = emit_next_q8 &&
                                     (last_layer ? true : layer_attn_all_q8_1(w, l + 1, B, is_batched_decode));
            const bool emit_next_bf16 = !emit_next_q8 && !last_layer &&
                                        can_prefill_emit_bf16_attn(w, l + 1, B, is_batched_decode);
            run_ffn_and_post_norm(w, l, lw, B, next_w, is_batched_decode, emit_next_q8, !next_all_q8, emit_next_bf16);

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    w.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    w.res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                    cudaMemcpyDeviceToDevice, w.stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            emit_target_logits(w, last_layer_fast_done ? 1 : B, logit_mode, is_batched_decode, use_solo_argmax);
        }
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (T <= 0) return true;
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        if (slot == 0 && batch_swa_cap > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - batch_swa_cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        const bool fast_solo_decode = (slot == 0 && T >= 1 && T <= kMaxDraft &&
                                       logit_mode != LogitMode::None &&
                                       !has_cpu_ffn && model.num_gpus == 1);
        if (fast_solo_decode) {
            const bool gpu_emb = can_gpu_embed();
            if (gpu_emb) {
                wait_h_tok();
                std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, pos0);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.d_tok_ids, h_tok_ids.get(),
                    static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
            } else {
                wait_h_emb();
                model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, pos0);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, h_emb.get(),
                    static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
            const bool use_w16_solo = attn_split_w16 && w.has_wmma && paged_wmma_split_mode >= 2 && T >= 5 && T <= 16;
            const int grp_sz_solo = use_w16_solo ? 16 : 4;
            const int n_groups = (T + grp_sz_solo - 1) / grp_sz_solo;
            auto run_solo_paged = [&]() {
                kernels::k_fill_solo_paged_meta<<<1, 32, 0, w.stream>>>(
                    w.d_pos, w.d_slot_ids, w.d_slot_pos,
                    w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len, 0, T, grp_sz_solo);
                if (gpu_emb) {
                    kernels::launch_gather_embed_f32(
                        d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                        T, H, model.cfg.vocab_size, w.stream, /*rms_norm=*/true, model.cfg.rms_eps);
                }
                forward_paged_body(T, w.d_slot_ids, w.d_slot_pos, logit_mode, capture_taps,
                                   /*is_batched_decode=*/true, /*n_attn_groups=*/n_groups,
                                   /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                                   /*prefer_allrows_attn=*/false, /*use_solo_argmax=*/true,
                                   /*max_attn_group_len=*/grp_sz_solo);
            };
            const int gidx = width_to_graph_idx(T);
            if (!prof_ops_active && gidx >= 0 && capture_taps == model.df_cfg.enabled) {
                const bool is_greedy_mode =
                    (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                    (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
                const bool is_raw_mode =
                    (T == 1 && logit_mode == LogitMode::LastRaw) ||
                    (T > 1  && logit_mode == LogitMode::AllRaw);
                const bool is_raw_unsc_mode = (T > 1 && logit_mode == LogitMode::AllRawUnscaled);
                if (is_greedy_mode) {
                    if (run_or_capture_graph(0, w.stream, graph_paged_solo_greedy[gidx],
                                             graph_paged_solo_greedy_state[gidx], run_solo_paged, nullptr, T >= 16)) {
                        return true;
                    }
                } else if (is_raw_mode) {
                    if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw[gidx],
                                             graph_paged_solo_raw_state[gidx], run_solo_paged, nullptr, T >= 16)) {
                        return true;
                    }
                } else if (is_raw_unsc_mode) {
                    if (run_or_capture_graph(0, w.stream, graph_paged_solo_raw_unsc[gidx],
                                             graph_paged_solo_raw_unsc_state[gidx], run_solo_paged, nullptr, T >= 16)) {
                        return true;
                    }
                }
            }
            run_solo_paged();
            return true;
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_fill_paged_prefill_meta<<<static_cast<unsigned>((T + 255) / 256), 256, 0, w.stream>>>(
            w.d_prefill_slot_ids, w.d_prefill_slot_pos, slot, pos0, T);
        static const bool gpu_emb_prefill = []() {
            const char* e = std::getenv("GLIMMER_GPU_EMBED_PREFILL");
            return !(e && e[0] == '0');
        }();
        if (gpu_emb_prefill && can_gpu_embed() && model.num_gpus == 1 && T <= std::max(kMaxChunk, kMaxSoloVerify)) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                T, H, model.cfg.vocab_size, w.stream, /*rms_norm=*/true, model.cfg.rms_eps,
                /*exact_f64=*/true);
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false,
                           /*n_attn_groups=*/0, /*prefill_slot=*/slot, /*prefill_pos0=*/pos0);
        return true;
    }

    // Packed multi-slot warm-delta / suffix prefill: shares dense GEMMs (RMSNorm/QKV/O/FFN) across 2..N slots in
    // one T_total <= kMaxChunk forward pass while executing exact per-segment paged flash prefill attention.
    bool forward_paged_tokens_packed(const std::vector<PackedPrefillSeg>& segs,
                                     const int32_t* packed_ids, int T_total,
                                     bool capture_taps, std::string& err) {
        if (T_total <= 0 || segs.empty()) return true;
        if (T_total > kMaxChunk) {
            err = "packed prefill T_total exceeds kMaxChunk";
            return false;
        }
        for (const auto& sg : segs) {
            if (sg.T <= 0) continue;
            if (!prepare_slot_pages(sg.slot, sg.pos0, sg.T, err)) return false;
            if (sg.slot == 0 && batch_swa_cap > 0) {
                const int64_t evicted = static_cast<int64_t>(sg.pos0) + sg.T - batch_swa_cap;
                if (evicted > target_swa_oldest) target_swa_oldest = evicted;
            }
        }
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (const auto& sg : segs) {
            if (sg.T <= 0) continue;
            kernels::k_fill_paged_prefill_meta<<<static_cast<unsigned>((sg.T + 255) / 256), 256, 0, w.stream>>>(
                w.d_prefill_slot_ids + sg.row0, w.d_prefill_slot_pos + sg.row0, sg.slot, sg.pos0, sg.T);
        }
        static const bool gpu_emb_prefill = []() {
            const char* e = std::getenv("GLIMMER_GPU_EMBED_PREFILL");
            return !(e && e[0] == '0');
        }();
        if (gpu_emb_prefill && can_gpu_embed() && model.num_gpus == 1 && T_total <= std::max(kMaxChunk, kMaxSoloVerify)) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), packed_ids, static_cast<size_t>(T_total) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(),
                static_cast<size_t>(T_total) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
            kernels::launch_gather_embed_f32(
                d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                T_total, H, model.cfg.vocab_size, w.stream, /*rms_norm=*/true, model.cfg.rms_eps,
                /*exact_f64=*/true);
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(packed_ids, T_total, h_emb.get());
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(T_total) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }
        forward_paged_body(T_total, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           LogitMode::None, capture_taps, /*is_batched_decode=*/false,
                           /*n_attn_groups=*/0, /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                           /*prefer_allrows_attn=*/false, /*use_solo_argmax=*/false, 4,
                           nullptr, nullptr, &segs);
        if (capture_taps) {
            ingest_draft_taps_packed(segs, T_total);
        }
        return true;
    }

    // Opt-in GLIMMER_BCO=1: Lockstep-to-LCP shared prefix prefill + packed multi-slot suffix/warm-delta prefill.
    bool batch_prefill_coalesced_impl(
        int lead_slot, const std::vector<int32_t>& lead_ids,
        const std::vector<GlimmerEngine::CoalescePrompt>& followers,
        double& out_coalesce_ms, int& out_lead_true_reused,
        std::vector<GlimmerEngine::CoalesceResult>& out_follower_results,
        std::string& out_err,
        const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill_slice) {
        out_coalesce_ms = 0.0;
        out_lead_true_reused = -1;
        out_follower_results.clear();
        out_err.clear();
        if (!paged_batch_active || followers.empty()) return false;
        if (lead_slot < 0 || lead_slot >= parallel_slots) { out_err = "lead slot out of range"; return false; }
        if (lead_ids.size() < 2 || static_cast<int>(lead_ids.size()) > max_ctx) { out_err = "invalid lead prompt"; return false; }
        if (batch_slots_state[static_cast<size_t>(lead_slot)].active) { out_err = "lead slot active"; return false; }

        struct Job {
            int slot = -1;
            const std::vector<int32_t>* ids = nullptr;
            int n_prompt = 0;
            int prefix_end = 0;
            int init_reused = 0;
            int off = 0;
            int64_t swa_oldest = 0;
            bool seed_df = false;
            int df_tap_start = 0;
            bool df_taps_complete = false;
            int df_valid_pos = 0;
            int64_t df_valid_from = 0;
        };
        std::vector<Job> jobs;
        jobs.reserve(1u + followers.size());
        auto add_job = [&](int sl, const std::vector<int32_t>& ids) -> bool {
            if (sl < 0 || sl >= parallel_slots || ids.size() < 2 || static_cast<int>(ids.size()) > max_ctx) return false;
            if (batch_slots_state[static_cast<size_t>(sl)].active) return false;
            for (const auto& ex : jobs) { if (ex.slot == sl) return false; }
            Job j{};
            j.slot = sl;
            j.ids = &ids;
            j.n_prompt = static_cast<int>(ids.size());
            j.prefix_end = j.n_prompt - 1;
            j.seed_df = (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1);
            j.df_tap_start = (j.seed_df && draft_sw_win > 0 && j.prefix_end > draft_sw_win) ? (j.prefix_end - draft_sw_win) : 0;
            jobs.push_back(j);
            return true;
        };
        if (!add_job(lead_slot, lead_ids)) { out_err = "invalid lead job"; return false; }
        for (const auto& f : followers) {
            (void)add_job(f.slot, f.prompt_ids); // Skip invalid/1-token followers cleanly instead of aborting the burst.
        }
        if (jobs.size() < 2) { out_err = "no valid followers"; return false; }

        const double t0 = now_sec();
        double yield_decode_s = 0.0;
        StreamDrainOnUnwind drain_on_err(this);

        // Compute longest common prefix across all jobs (page-aligned to 64, strictly < min prefix_end).
        int raw_lcp = jobs[0].prefix_end;
        for (size_t k = 1; k < jobs.size(); ++k) {
            raw_lcp = std::min(raw_lcp, jobs[k].prefix_end);
            int m = 0;
            while (m < raw_lcp && (*jobs[0].ids)[static_cast<size_t>(m)] == (*jobs[k].ids)[static_cast<size_t>(m)]) ++m;
            raw_lcp = m;
        }
        const int lcp = (raw_lcp / 64) * 64;

        // Up-front physical-page feasibility check across currently active slots + coalesced jobs (counting shared LCP once).
        {
            std::vector<uint8_t> active_mask(static_cast<size_t>(parallel_slots), 0u);
            for (int s = 0; s < parallel_slots; ++s) {
                if (batch_slots_state[static_cast<size_t>(s)].active) active_mask[static_cast<size_t>(s)] = 1u;
            }
            const int64_t active_pinned = kv_pool.count_pinned_pages(active_mask, nullptr);
            int64_t need_pages = (lcp >= 64) ? (lcp / 64) : 0;
            for (const auto& j : jobs) {
                const int own_toks = (lcp >= 64) ? std::max(0, j.prefix_end - lcp) : j.prefix_end;
                need_pages += (own_toks + 63) / 64;
            }
            if (active_pinned + need_pages > kv_pool.total_pages) {
                out_err = "insufficient KV pool pages for coalesced batch";
                return false;
            }
        }

        // Mark all participating slots prefilling (protects against self/peer eviction) and drop leaked pages on exception unwind.
        struct PrefillGuard {
            Impl* self;
            std::vector<int> slots_vec;
            int uncaught0 = 0;
            ~PrefillGuard() noexcept {
                const bool unwinding = (std::uncaught_exceptions() > uncaught0);
                for (int s : slots_vec) {
                    if (unwinding) {
                        try { self->drop_slot_completely(s, /*sync_release=*/true); } catch (...) {}
                    }
                    self->batch_slots_state[static_cast<size_t>(s)].prefilling = false;
                }
            }
        } pguard{this, {}, std::uncaught_exceptions()};
        for (const auto& j : jobs) {
            batch_slots_state[static_cast<size_t>(j.slot)].prefilling = true;
            pguard.slots_vec.push_back(j.slot);
        }

        auto finish_accounting_and_retain = [&]() {
            const double total_ms = std::max(0.0, (now_sec() - t0 - yield_decode_s) * 1000.0);
            int64_t tot_computed = 0;
            for (const auto& j : jobs) tot_computed += std::max(0, j.off - j.init_reused);
            const double lead_share = (tot_computed > 0)
                                          ? (static_cast<double>(std::max(0, jobs[0].off - jobs[0].init_reused)) / static_cast<double>(tot_computed))
                                          : (1.0 / static_cast<double>(jobs.size()));
            out_coalesce_ms = total_ms * lead_share;
            out_follower_results.clear();
            for (size_t k = 0; k < jobs.size(); ++k) {
                const auto& j = jobs[k];
                auto& st = batch_slots_state[static_cast<size_t>(j.slot)];
                if (j.off >= 64) {
                    // Trim any uninitialized tail pages allocated by a partial packed-prefill failure.
                    kv_pool.release_from(j.slot, (j.off + 63) / 64, batch_fence);
                    st.all_tokens.assign(j.ids->begin(), j.ids->begin() + j.off);
                    st.pos = j.off;
                    st.swa_oldest = std::max<int64_t>(
                        j.swa_oldest, std::max<int64_t>(0, static_cast<int64_t>(j.off) - batch_swa_cap));
                    const int64_t need_df = (draft_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(j.off) - draft_sw_win) : 0;
                    st.df_ready = j.df_taps_complete && (j.df_valid_pos == j.off) && (j.df_valid_from <= need_df);
                    st.df_pos = st.df_ready ? j.off : 0;
                    st.df_oldest = st.df_ready ? j.df_valid_from : 0;
                    publish_and_retain_slot(j.slot, /*sync_if_dropped=*/true);
                    if (k > 0) {
                        const double f_share = (tot_computed > 0)
                                                   ? (static_cast<double>(std::max(0, j.off - j.init_reused)) / static_cast<double>(tot_computed))
                                                   : (1.0 / static_cast<double>(jobs.size()));
                        out_follower_results.push_back(GlimmerEngine::CoalesceResult{j.slot, j.init_reused, total_ms * f_share});
                    }
                } else {
                    drop_slot_completely(j.slot, /*sync_release=*/true);
                }
            }
        };

        // Step 1: Per-job Case A (active/retained) & Case B (Radix/SWA snapshot) reuse before any compute.
        for (auto& j : jobs) {
            auto& st = batch_slots_state[static_cast<size_t>(j.slot)];
            if (st.active || (!st.retained && kv_pool.active_pages[static_cast<size_t>(j.slot)] > 0)) {
                kv_pool.release_from(j.slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
            }
            int reused = 0, best_src = -1;
            bool best_df = false;
            int64_t copied_swa = 0;
            for (int s = 0; s < parallel_slots; ++s) {
                const auto& cand = batch_slots_state[static_cast<size_t>(s)];
                if (s == j.slot && !cand.retained) continue;
                if (s != j.slot && !cand.active && !cand.retained) continue;
                const int clen = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
                const int lim = std::min(j.prefix_end, clen);
                if (lim <= reused) continue;
                int m = 0;
                while (m < lim && cand.all_tokens[static_cast<size_t>(m)] == (*j.ids)[static_cast<size_t>(m)]) ++m;
                if (m <= reused) continue;
                const int64_t need_swa = (target_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(m) - target_sw_win) : 0;
                if (cand.swa_oldest > need_swa) continue;
                if (kv_pool.active_pages[static_cast<size_t>(s)] < (m + 63) / 64) continue;
                bool has_df = false;
                if (j.seed_df && cand.df_ready && cand.df_pos >= m) {
                    const int64_t src_df_old = std::max<int64_t>(cand.df_oldest, std::max<int64_t>(0, static_cast<int64_t>(cand.df_pos) - draft_kv_ring_cap));
                    const int64_t need_df = (draft_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(m) - draft_sw_win) : 0;
                    has_df = (src_df_old <= need_df);
                }
                reused = m; best_src = s; best_df = has_df; copied_swa = cand.swa_oldest;
            }
            if (st.retained && (st.next_ephemeral || best_src != j.slot || reused + 256 < st.pos)) {
                snapshot_slot_tail_to_host(j.slot);
            }
            st.ephemeral = st.next_ephemeral;
            int best_snap_idx = -1, best_snap_pos = reused;
            if (radix_reuse_enabled && !swa_snapshots.empty()) {
                for (int si = 0; si < static_cast<int>(swa_snapshots.size()); ++si) {
                    const auto& snap = swa_snapshots[static_cast<size_t>(si)];
                    const int lim = std::min(snap.snap_pos, j.prefix_end);
                    if (lim <= best_snap_pos) continue;
                    int m = 0;
                    while (m < lim && snap.tokens[static_cast<size_t>(m)] == (*j.ids)[static_cast<size_t>(m)]) ++m;
                    const int ma = (m / 64) * 64;
                    if (ma <= best_snap_pos) continue;
                    const int64_t snap_swa_old = std::max<int64_t>(0, static_cast<int64_t>(snap.snap_pos) - snap.swa_count);
                    const int64_t need_swa = (target_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(ma) - target_sw_win) : 0;
                    if (snap_swa_old > need_swa) continue;
                    best_snap_pos = ma; best_snap_idx = si;
                }
            }
            bool copied_df = false, restored = false;
            int64_t copied_df_old = 0;
            if (best_snap_idx >= 0) {
                restored = try_restore_snapshot_radix_or_ram(
                    j.slot, *j.ids, best_snap_idx, best_snap_pos, reused,
                    reused, copied_swa, copied_df, &copied_df_old);
            }
            if (!restored) log_poor_reuse("batch", j.slot, *j.ids, reused, best_snap_idx);
            if (!restored && reused > 0 && best_src >= 0) {
                int64_t shared_pages = 0;
                std::string serr;
                if (kv_pool.share_prefix(best_src, j.slot, reused, shared_pages, serr, batch_fence)) {
                    upload_slot_page_table_range(j.slot, 0, shared_pages - 1);
                    if (best_src != j.slot) {
                        copy_slot_swa_prefix(best_src, j.slot, reused);
                        if (best_df) {
                            copy_slot_dflash_ring(best_src, j.slot);
                            copied_df = true;
                            const auto& src_st = batch_slots_state[static_cast<size_t>(best_src)];
                            copied_df_old = std::max<int64_t>(src_st.df_oldest, std::max<int64_t>(0, static_cast<int64_t>(src_st.df_pos) - draft_kv_ring_cap));
                        }
                    } else if (best_df) {
                        copied_df = true;
                        copied_df_old = std::max<int64_t>(st.df_oldest, std::max<int64_t>(0, static_cast<int64_t>(st.df_pos) - draft_kv_ring_cap));
                    }
                } else {
                    reused = 0; copied_swa = 0;
                }
            }
            if (reused == 0) {
                kv_pool.release_from(j.slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
            }
            st.retained = false;
            j.init_reused = reused;
            j.off = reused;
            j.swa_oldest = copied_swa;
            j.df_taps_complete = j.seed_df && (reused <= j.df_tap_start || copied_df);
            j.df_valid_pos = copied_df ? reused : 0;
            j.df_valid_from = copied_df ? copied_df_old : 0;
        }
        out_lead_true_reused = jobs[0].init_reused;

        // Step 2: Lockstep-to-LCP shared prefill + O(1) page & intact SWA/DFlash fan-out (including warm-lead fan-out!).
        const int64_t need_swa_lcp = (target_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(lcp) - target_sw_win) : 0;
        bool any_below_lcp = false;
        int warm_lcp_src = -1;
        for (size_t k = 0; k < jobs.size(); ++k) {
            if (jobs[k].off < lcp) {
                any_below_lcp = true;
            } else if (warm_lcp_src < 0 && jobs[k].swa_oldest <= need_swa_lcp) {
                warm_lcp_src = static_cast<int>(k);
            }
        }
        if (lcp >= 256 && any_below_lcp) {
            int lcp_src_idx = warm_lcp_src;
            if (lcp_src_idx < 0) {
                lcp_src_idx = 0;
                auto& lead = jobs[0];
                int min_lcp_df_tap = lead.df_tap_start;
                bool any_lcp_seed_df = lead.seed_df;
                for (size_t k = 1; k < jobs.size(); ++k) {
                    if (jobs[k].off < lcp && jobs[k].seed_df) {
                        any_lcp_seed_df = true;
                        min_lcp_df_tap = std::min(min_lcp_df_tap, jobs[k].df_tap_start);
                    }
                }
                while (lead.off < lcp) {
                    const int step = wddm_safe_prefill_step(batch_prefill_chunk, lead.off);
                    const int chunk = std::min(step, lcp - lead.off);
                    const bool want_taps = any_lcp_seed_df && (lead.off + chunk > min_lcp_df_tap);
                    if (!forward_paged_tokens_slot(lead.slot, lead.ids->data() + lead.off, chunk, lead.off,
                                                   LogitMode::None, want_taps, out_err)) {
                        finish_accounting_and_retain();
                        return false;
                    }
                    if (want_taps) {
                        ingest_draft_taps_slot(lead.slot, chunk, lead.off);
                        if (lead.off > lead.df_valid_pos) lead.df_valid_from = lead.off;
                        lead.df_valid_pos = lead.off + chunk;
                        if (draft_kv_ring_cap > 0) {
                            lead.df_valid_from = std::max<int64_t>(lead.df_valid_from, static_cast<int64_t>(lead.df_valid_pos) - draft_kv_ring_cap);
                        }
                    }
                    lead.off += chunk;
                    lead.swa_oldest = std::max<int64_t>(lead.swa_oldest, std::max<int64_t>(0, static_cast<int64_t>(lead.off) - batch_swa_cap));
#ifdef _WIN32
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                    if (want_taps && model.draft_device != 0) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.draft_device].stream));
                    }
#endif
                    if (on_prefill_slice) {
                        const double ys0 = now_sec();
                        const bool keep = on_prefill_slice(lead.off, lead.n_prompt, (ys0 - t0 - yield_decode_s) * 1000.0);
                        yield_decode_s += (now_sec() - ys0);
                        if (!keep) {
                            finish_accounting_and_retain();
                            out_err = "cancelled";
                            return false;
                        }
                    }
                }
            }
            const auto& src = jobs[static_cast<size_t>(lcp_src_idx)];
            kv_pool.publish_radix_prefix(src.slot, src.ids->data(), lcp);
            if (swa_checkpoint_enabled && lcp >= 256 && src.swa_oldest <= need_swa_lcp) {
                snapshot_slot_tail_to_host(src.slot, lcp, /*is_boundary=*/true, src.ids, src.swa_oldest,
                                           src.df_taps_complete, src.df_valid_pos, src.df_valid_from);
            }
            if (src.swa_oldest <= need_swa_lcp) {
                for (size_t k = 0; k < jobs.size(); ++k) {
                    if (static_cast<int>(k) == lcp_src_idx) continue;
                    auto& fj = jobs[k];
                    if (fj.off >= lcp) continue;
                    int64_t shared_pages = 0;
                    std::string serr;
                    if (kv_pool.share_prefix(src.slot, fj.slot, lcp, shared_pages, serr, batch_fence)) {
                        upload_slot_page_table_range(fj.slot, 0, shared_pages - 1);
                        copy_slot_swa_prefix(src.slot, fj.slot, lcp);
                        fj.off = lcp;
                        fj.swa_oldest = src.swa_oldest;
                        const int64_t need_df = (draft_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(lcp) - draft_sw_win) : 0;
                        if (fj.seed_df && src.df_valid_pos >= lcp && src.df_valid_from <= need_df) {
                            copy_slot_dflash_ring(src.slot, fj.slot);
                            fj.df_taps_complete = true;
                            fj.df_valid_pos = lcp;
                            fj.df_valid_from = src.df_valid_from;
                        } else {
                            fj.df_taps_complete = fj.seed_df && (lcp <= fj.df_tap_start);
                            fj.df_valid_pos = 0;
                            fj.df_valid_from = 0;
                        }
                    }
                }
            }
        }

        // Step 3: Packed multi-slot suffix / warm-delta prefill (T_total <= batch_prefill_chunk).
        std::vector<int32_t> packed_ids;
        packed_ids.reserve(static_cast<size_t>(std::max(256, kMaxChunk)));
        std::vector<PackedPrefillSeg> segs;
        std::vector<size_t> seg_job_idx;
        while (true) {
            std::vector<size_t> active_k;
            int max_pos = 0;
            for (size_t k = 0; k < jobs.size(); ++k) {
                if (jobs[k].off < jobs[k].prefix_end) {
                    active_k.push_back(k);
                    max_pos = std::max(max_pos, jobs[k].off);
                }
            }
            if (active_k.empty()) break;
            const int win_cap = std::min(kMaxChunk, wddm_safe_prefill_step(batch_prefill_chunk, max_pos));
            const size_t n_pack = std::min<size_t>(active_k.size(), 4u);
            const int per_slot_cap = std::max(1, win_cap / static_cast<int>(n_pack));

            segs.clear();
            seg_job_idx.clear();
            packed_ids.clear();
            int row_cursor = 0;
            bool any_want_taps = false;
            for (size_t i = 0; i < n_pack; ++i) {
                const size_t k = active_k[i];
                const auto& j = jobs[k];
                const int rem = j.prefix_end - j.off;
                const int avail = win_cap - row_cursor;
                if (avail <= 0) break;
                const int take = std::min(rem, (i + 1 == n_pack) ? avail : std::min(per_slot_cap, avail));
                if (take <= 0) continue;
                const bool wt = j.df_taps_complete && (j.off + take > j.df_tap_start);
                if (wt) any_want_taps = true;
                segs.push_back(PackedPrefillSeg{j.slot, j.off, row_cursor, take, wt});
                seg_job_idx.push_back(k);
                packed_ids.insert(packed_ids.end(), j.ids->begin() + j.off, j.ids->begin() + j.off + take);
                row_cursor += take;
            }
            if (segs.size() == 1) {
                const auto& sg = segs[0];
                auto& j = jobs[seg_job_idx[0]];
                if (!forward_paged_tokens_slot(sg.slot, j.ids->data() + sg.pos0, sg.T, sg.pos0,
                                               LogitMode::None, sg.want_taps, out_err)) {
                    finish_accounting_and_retain();
                    return false;
                }
                if (sg.want_taps) {
                    ingest_draft_taps_slot(sg.slot, sg.T, sg.pos0);
                }
            } else {
                if (!forward_paged_tokens_packed(segs, packed_ids.data(), row_cursor, any_want_taps, out_err)) {
                    finish_accounting_and_retain();
                    return false;
                }
            }
            for (size_t i = 0; i < segs.size(); ++i) {
                const auto& sg = segs[i];
                auto& j = jobs[seg_job_idx[i]];
                if (sg.want_taps) {
                    if (j.off > j.df_valid_pos) j.df_valid_from = j.off;
                    j.df_valid_pos = j.off + sg.T;
                    if (draft_kv_ring_cap > 0) {
                        j.df_valid_from = std::max<int64_t>(j.df_valid_from, static_cast<int64_t>(j.df_valid_pos) - draft_kv_ring_cap);
                    }
                }
                j.off += sg.T;
                j.swa_oldest = std::max<int64_t>(j.swa_oldest, std::max<int64_t>(0, static_cast<int64_t>(j.off) - batch_swa_cap));
            }
#ifdef _WIN32
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            if (any_want_taps && model.draft_device != 0) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.draft_device].stream));
            }
#endif
            if (on_prefill_slice) {
                const double ys0 = now_sec();
                const bool keep = on_prefill_slice(jobs[0].off, jobs[0].n_prompt, (ys0 - t0 - yield_decode_s) * 1000.0);
                yield_decode_s += (now_sec() - ys0);
                if (!keep) {
                    finish_accounting_and_retain();
                    out_err = "cancelled";
                    return false;
                }
            }
        }

        // Retain all jobs (lead + followers) at [0 .. prefix_end - 1] so each slot's BGEN hits Case A instantly.
        finish_accounting_and_retain();
        return true;
    }


    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (T <= 0) return true;
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        if (slot == 0 && batch_swa_cap > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - batch_swa_cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_fill_paged_prefill_meta<<<static_cast<unsigned>((T + 255) / 256), 256, 0, w.stream>>>(
            w.d_prefill_slot_ids, w.d_prefill_slot_pos, slot, pos0, T);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false,
                           /*n_attn_groups=*/0, /*prefill_slot=*/slot, /*prefill_pos0=*/pos0);
        return true;
    }

    // Prefix reuse for solo GEN when running on a paged (--parallel > 1) server.
    // Reuses retained slots (Case A) and Radix + host SWA/DFlash snapshots (Case B) into slot 0
    // without disturbing sibling conversations in slots 1..parallel_slots-1.
    int solo_paged_reuse_prefix(const std::vector<int32_t>& prompt_ids, bool& use_dflash) {
        if (!paged_batch_active || prompt_ids.size() < 2) return 0;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        const int slot = 0;
        auto& st = batch_slots_state[0];
        if (kv_pool.pending_release_pages > 0) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        int reused = 0;
        int best_src_slot = -1;
        bool best_src_has_df = false;
        int64_t copied_swa_oldest = 0;
        int64_t copied_df_oldest = 0;
        const int max_share_lim = n_prompt - 1;
        for (int s = 0; s < parallel_slots; ++s) {
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            if (!cand.retained) continue;
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim < reused) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= 0 || m < reused) continue;
            const int64_t need_swa_from = (target_sw_win > 0)
                                              ? std::max<int64_t>(0, static_cast<int64_t>(m) - target_sw_win)
                                              : 0;
            if (cand.swa_oldest > need_swa_from) continue;
            const int64_t need_pages = (m + 63) / 64;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < need_pages) continue;

            bool cand_has_df = false;
            int64_t cand_df_oldest = 0;
            if (use_dflash && cand.df_ready && cand.df_pos >= m) {
                const int64_t src_df_oldest = std::max<int64_t>(
                    cand.df_oldest,
                    std::max<int64_t>(0, static_cast<int64_t>(cand.df_pos) - draft_kv_ring_cap));
                const int64_t need_df_from = (draft_sw_win > 0)
                    ? std::max<int64_t>(0, static_cast<int64_t>(m) - draft_sw_win)
                    : 0;
                cand_has_df = (src_df_oldest <= need_df_from);
                if (cand_has_df) cand_df_oldest = src_df_oldest;
            }
            const bool better =
                (m > reused) ||
                (m == reused && s == slot && best_src_slot != slot) ||
                (m == reused && best_src_slot != slot && cand_has_df && !best_src_has_df);
            if (!better) continue;
            reused = m;
            best_src_slot = s;
            best_src_has_df = cand_has_df;
            copied_swa_oldest = cand.swa_oldest;
            copied_df_oldest = cand_df_oldest;
        }

        if (st.retained && (st.next_ephemeral || best_src_slot != slot || reused + 256 < st.pos)) {
            snapshot_slot_tail_to_host(slot);
        }
        st.ephemeral = st.next_ephemeral;

        int best_snap_idx = -1;
        int best_snap_pos = reused;
        if (radix_reuse_enabled && !swa_snapshots.empty()) {
            for (int si = 0; si < static_cast<int>(swa_snapshots.size()); ++si) {
                const auto& snap = swa_snapshots[static_cast<size_t>(si)];
                const int lim = std::min(snap.snap_pos, max_share_lim);
                if (lim <= best_snap_pos) continue;
                int m = 0;
                while (m < lim && snap.tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
                const int m_aligned = (m / 64) * 64;
                if (m_aligned <= best_snap_pos) continue;
                const int64_t snap_swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(snap.snap_pos) - snap.swa_count);
                const int64_t need_swa_from = (target_sw_win > 0)
                                                  ? std::max<int64_t>(0, static_cast<int64_t>(m_aligned) - target_sw_win)
                                                  : 0;
                if (snap_swa_oldest > need_swa_from) continue;
                best_snap_pos = m_aligned;
                best_snap_idx = si;
            }
        }

        bool copied_df_ring = false;
        bool restored_from_snapshot = false;
        if (best_snap_idx >= 0) {
            restored_from_snapshot = try_restore_snapshot_radix_or_ram(
                slot, prompt_ids, best_snap_idx, best_snap_pos, reused,
                reused, copied_swa_oldest, copied_df_ring, &copied_df_oldest);
        }
        if (!restored_from_snapshot) log_poor_reuse("solo", slot, prompt_ids, reused, best_snap_idx);

        if (!restored_from_snapshot && reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                if (best_src_slot != slot) {
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                    if (best_src_has_df) {
                        copy_slot_dflash_ring(best_src_slot, slot);
                        copied_df_ring = true;
                    }
                } else {
                    if (best_src_has_df) copied_df_ring = true;
                }
                ++retained_slot_hits;
            } else {
                reused = 0;
                copied_swa_oldest = 0;
            }
        }
        st.retained = false;

        // If DFlash-2 is enabled and we could not clone an intact draft KV ring, roll back to df_tap_start
        // when SWA covers it; otherwise keep any large (>= 2048) target KV hit and skip DFlash for this turn
        // rather than discarding tens of thousands of cached tokens to a cold re-prefill!
        if (use_dflash && reused > 0 && !copied_df_ring) {
            const int df_tap_start = (draft_sw_win > 0 && n_prompt > draft_sw_win)
                                         ? (n_prompt - draft_sw_win)
                                         : 0;
            if (reused > df_tap_start) {
                const int64_t need_swa_rb = (target_sw_win > 0)
                                                ? std::max<int64_t>(0, static_cast<int64_t>(df_tap_start) - target_sw_win)
                                                : 0;
                if (copied_swa_oldest <= need_swa_rb && df_tap_start > 0) {
                    reused = df_tap_start;
                    kv_pool.release_from(slot, (reused + 63) / 64, batch_fence);
                } else if (reused >= 2048) {
                    use_dflash = false;
                } else {
                    reused = 0;
                    copied_swa_oldest = 0;
                }
            }
        }

        if (reused == 0) {
            drop_slot_completely(slot, /*sync_release=*/true);
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            return 0;
        }
        total_reused_prompt_tokens += static_cast<uint64_t>(reused);
        target_swa_oldest = copied_swa_oldest;
        draft_kv_oldest = (use_dflash && copied_df_ring) ? copied_df_oldest : 0;
        draft_kv_valid_from = (use_dflash && copied_df_ring) ? 0 : static_cast<int64_t>(reused);
        return reused;
    }

    // Retain slot 0's KV, SWA, and DFlash-2 rings after solo GEN finishes on a paged server,
    // publishing full pages into Radix so subsequent solo GEN or BGEN turns reuse 95-99% of KV!
    void retain_solo_paged_slot0(const std::vector<int32_t>& prompt_ids,
                                 const std::vector<int32_t>& generated,
                                 int pos, bool use_dflash) {
        if (!paged_batch_active || pos <= 0) return;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        const int max_kv_len = n_prompt + std::max(0, static_cast<int>(generated.size()) - 1);
        const int valid_kv_len = std::min(pos, max_kv_len);
        if (valid_kv_len <= 0) {
            drop_slot_completely(0, /*sync_release=*/true);
            return;
        }
        auto& st = batch_slots_state[0];
        st.active = false;
        st.all_tokens.clear();
        st.all_tokens.reserve(static_cast<size_t>(valid_kv_len));
        const int p_copy = std::min(n_prompt, valid_kv_len);
        st.all_tokens.insert(st.all_tokens.end(), prompt_ids.begin(), prompt_ids.begin() + p_copy);
        const int g_copy = valid_kv_len - p_copy;
        if (g_copy > 0) {
            st.all_tokens.insert(st.all_tokens.end(), generated.begin(), generated.begin() + g_copy);
        }
        const int ring_hwm = std::max(pos, valid_kv_len);
        const int64_t df_hwm = std::max<int64_t>(
            ring_hwm,
            (draft_kv_ring_cap > 0 && draft_kv_oldest > 0)
                ? (draft_kv_oldest + draft_kv_ring_cap)
                : static_cast<int64_t>(ring_hwm));
        st.pos = valid_kv_len;
        st.df_pos = static_cast<int>(df_hwm);
        st.df_oldest = use_dflash
            ? std::max<int64_t>(draft_kv_oldest, std::max<int64_t>(0, df_hwm - draft_kv_ring_cap))
            : 0;
        st.df_ready = use_dflash;
        st.swa_oldest = std::max<int64_t>(
            target_swa_oldest,
            std::max<int64_t>(0, static_cast<int64_t>(ring_hwm) - batch_swa_cap));
        const int64_t keep_pages = (static_cast<int64_t>(valid_kv_len) + 63) / 64;
        if (kv_pool.active_pages[0] > keep_pages) {
            kv_pool.release_from(0, keep_pages, batch_fence);
        }
        publish_and_retain_slot(0, /*sync_if_dropped=*/false);
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        // Solo prefill/multimodal ops only write to slot 0; preserve slot 0's prior retained prefix
        // in Radix+SWA snapshots and keep sibling slots 1..parallel_slots-1 warm.
        if (batch_slots_state[0].retained) {
            snapshot_slot_tail_to_host(0);
        }
        batch_slots_state[0].ephemeral = batch_slots_state[0].next_ephemeral;
        drop_slot_completely(0, /*sync_release=*/true);
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
    }

    /// #11028: Leaves the first `n` tokens of a prompt parked in `slot` for a later BGEN there to continue from.
    void park_slot_state(int slot, const std::vector<int32_t>& prompt_ids, int n,
                         int64_t swa_old = 0, bool df_ready = false, int df_pos = 0, int64_t df_old = 0) {
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.all_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + n);
        st.pos = n;
        st.swa_oldest = std::max<int64_t>(swa_old, std::max<int64_t>(0, static_cast<int64_t>(n) - batch_swa_cap));
        st.df_ready = df_ready;
        st.df_pos = df_ready ? df_pos : 0;
        st.df_oldest = df_ready ? df_old : 0;
        st.generated = 0;
        st.active = false;
        st.retained = false;
        st.parked = true;
    }

    /// #11028: A solo read (slot 0) parked in `slot`: shares global pages and copies the SWA window ring.
    bool park_solo(int slot, const std::vector<int32_t>& prompt_ids, int n) {
        if (!paged_batch_active || slot < 0 || slot >= parallel_slots || n <= 0) return false;
        if (slot != 0) {
            int64_t pages = 0;
            std::string err;
            if (!kv_pool.share_prefix(0, slot, n, pages, err, batch_fence)) return false;
            upload_slot_page_table_range(slot, 0, pages - 1);
            copy_slot_swa_prefix(0, slot, n);
            release_solo_paged_slot0();
        }
        invalidate_cache();   // slot 0 no longer holds the last solo conversation
        park_slot_state(slot, prompt_ids, n, target_swa_oldest);
        return true;
    }

    /// #11028: Gives back the pages of parked reads other than `keep`; their admission then reads from the start.
    bool drop_parked(int keep) {
        bool any = false;
        for (int s = 0; s < parallel_slots; ++s) {
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (s == keep || !st.parked) continue;
            kv_pool.release_from(s, 0, batch_fence);
            st.all_tokens.clear();
            st.pos = 0;
            st.swa_oldest = 0;
            st.df_ready = false;
            st.df_pos = 0;
            st.df_oldest = 0;
            st.parked = false;
            any = true;
        }
        if (any) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }
        return any;
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    // Phase 5B: Adaptive Windows WDDM TDR-safe prefill step size.
    // Allows 2048-token chunks at pos < 64K (+12-18% speedup) while automatically stepping down to
    // 1024 at 64K..192K and 512 at >= 192K so no single GPU submission approaches the 2s WDDM TDR limit.
    static int wddm_safe_prefill_step(int max_chunk, int pos) noexcept {
#ifdef _WIN32
        static const int t1 = []() {
            const char* e = std::getenv("GLIMMER_WDDM_T1");
            return (e && *e) ? std::max(0, std::atoi(e)) : 65536;
        }();
        static const int c1 = []() {
            const char* e = std::getenv("GLIMMER_WDDM_C1");
            return (e && *e) ? std::clamp(std::atoi(e), 256, 4096) : 1024;
        }();
        static const int t2 = []() {
            const char* e = std::getenv("GLIMMER_WDDM_T2");
            return (e && *e) ? std::max(0, std::atoi(e)) : 196608;
        }();
        static const int c2 = []() {
            const char* e = std::getenv("GLIMMER_WDDM_C2");
            return (e && *e) ? std::clamp(std::atoi(e), 256, 4096) : 512;
        }();
        if (max_chunk > c1 && pos >= t1) max_chunk = c1;
        if (max_chunk > c2 && pos >= t2) max_chunk = c2;
#else
        (void)pos;
#endif
        return std::max(1, max_chunk);
    }

    // ---- Batching Public API Implementations ----

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) {
            if (s.active) ++n;
        }
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (paged_batch_active) {
            // Retain finished/stopped slot state for instant Turn-2 multi-turn reuse (lazily evicted under pressure).
            if (slot == 0) { cached_prompt.clear(); kv_valid_end = 0; }
            publish_and_retain_slot(slot, /*sync_if_dropped=*/true);
        } else {
            st.active = false;
            st.retained = false;
            st.suffix_ready = false;
            st.df_ready = false;
            st.df_pos = 0;
            st.df_oldest = 0;
            st.pen_hist.clear();
            invalidate_cache();
            st.all_tokens.clear();
            st.pos = 0;
            st.generated = 0;
            st.online_cal.reset(dflash_temp_scale);
        }
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err,
                          const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill_slice = nullptr,
                          ReadHook* hook = nullptr) {
        StreamDrainOnUnwind drain_on_err(this);
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) {
            out_err = "slot out of range";
            return false;
        }
        if (prompt_ids.empty() || max_tokens < 1) {
            out_err = "empty prompt or invalid max_tokens";
            return false;
        }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) {
            out_err = "prompt exceeds max_context";
            return false;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) {
                out_err = "prompt token id out of vocab range";
                return false;
            }
        }
        if (opts.penalties_active()) {
            validate_penalties(opts);
        }

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);
        if (slot == 0) invalidate_cache();
        // #11028: This prompt's own part read, parked here via BYIELD: go on where it stopped.
        int resume = 0;
        int64_t resume_swa_oldest = 0;
        bool resume_df_ready = false;
        int64_t resume_df_oldest = 0;
        if (st.parked && paged_batch_active && st.pos > 0 && st.pos < n_prompt &&
            st.pos == static_cast<int>(st.all_tokens.size()) &&
            std::equal(st.all_tokens.begin(), st.all_tokens.end(), prompt_ids.begin())) {
            resume = st.pos;
            resume_swa_oldest = st.swa_oldest;
            resume_df_ready = st.df_ready && st.df_pos == resume;
            resume_df_oldest = st.df_oldest;
        }
        st.parked = false;
        auto boundary = [&](int read) -> char {
            if (hook == nullptr || !hook->at_chunk) return 0;
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.num_gpus - 1].stream));
            const char what = hook->at_chunk(read, n_prompt);
            if (what == 0 || (what == 'y' && !paged_batch_active)) return 0;
            hook->ended = what;
            hook->read = (what == 'y') ? read : 0;
            return what;
        };
        // Windows WDDM pressure guard: auto-evict IQ repack first if local usage approaches DXGI budget.
        if (!ws[0].is_uma && !repacked_entries.empty()) {
            uint64_t wddm_b = 0, wddm_u = 0;
            if (hip_compat::query_wddm_local_vram(0, wddm_b, wddm_u) && wddm_b > 0) {
                const uint64_t guard = 1536ull << 20;
                if (wddm_u + guard > wddm_b) {
                    evict_repacked_for_vram(0, static_cast<size_t>((wddm_u + (2048ull << 20)) - wddm_b));
                }
            }
        }

        // Solo C1 fallback when paged_batch_active == false (parallel_slots == 1).
        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            // Grow elastic KV as decoding advances, not for the requested output budget (#11629).
            ensure_kv_mapped(std::min(max_ctx, n_prompt + 64));

            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
            for (int off = 0; off < n_prompt; ) {
                const int step = wddm_safe_prefill_step(kMaxChunk, off);
                const int chunk = std::min(step, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                             : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
                off += chunk;
                if (!is_last && boundary(off)) {
                    invalidate_cache();
                    return false;
                }
#ifdef _WIN32
                if (!is_last) {
                    const int td = model.num_gpus - 1;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
                }
#endif
            }
            st.opts = opts;
            st.rng.seed(opts.seed ? opts.seed : 42ULL);
            st.ze_seed = opts.seed ? opts.seed : 42ULL;
            st.online_cal.reset(dflash_temp_scale);
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());

            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
            }
            if (pen_on) st.pen_hist.push_back(tok);

            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        // Paged multi-request C2..C64 admission with Retained-Slot + Radix/SWA-Snapshot CoW prefix sharing
        // and interleaved prefill slicing!
        struct PrefillGuard {
            BatchSlotRuntime& s;
            explicit PrefillGuard(BatchSlotRuntime& r) : s(r) { s.prefilling = true; }
            ~PrefillGuard() { s.prefilling = false; }
        } prefill_guard(st);

        if (kv_pool.pending_release_pages > 0) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        int reused = resume;
        int best_src_slot = -1;
        bool best_src_has_df = false;
        int64_t copied_swa_oldest = resume_swa_oldest;
        // Case A: Search active AND retained idle slots (including s == slot!) for longest exact prefix
        // with BOTH valid global pages and intact trailing SWA window.
        const int max_share_lim = n_prompt - 1; // Always run at least the final prompt token to emit exact logits.
        for (int s = 0; s < parallel_slots && resume == 0; ++s) {
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            if (s == slot && !cand.retained) continue;
            if (s != slot && !cand.active && !cand.retained) continue;
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim < reused) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= 0 || m < reused) continue;
            // Verify source SWA ring still holds [max(0, m - target_sw_win) .. m - 1] un-evicted!
            const int64_t need_swa_from = (target_sw_win > 0)
                                              ? std::max<int64_t>(0, static_cast<int64_t>(m) - target_sw_win)
                                              : 0;
            if (cand.swa_oldest > need_swa_from) continue;
            // Verify source slot has mapped global pages for the matched prefix.
            const int64_t need_pages = (m + 63) / 64;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < need_pages) continue;

            bool cand_has_df = false;
            if (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1 &&
                cand.df_ready && cand.df_pos >= m) {
                const int64_t src_df_oldest = std::max<int64_t>(
                    cand.df_oldest,
                    std::max<int64_t>(0, static_cast<int64_t>(cand.df_pos) - draft_kv_ring_cap));
                const int64_t need_df_from = (draft_sw_win > 0)
                    ? std::max<int64_t>(0, static_cast<int64_t>(m) - draft_sw_win)
                    : 0;
                cand_has_df = (src_df_oldest <= need_df_from);
            }
            const bool better =
                (m > reused) ||
                (m == reused && s == slot && best_src_slot != slot) ||
                (m == reused && best_src_slot != slot && cand_has_df && !best_src_has_df);
            if (!better) continue;
            reused = m;
            best_src_slot = s;
            best_src_has_df = cand_has_df;
            copied_swa_oldest = cand.swa_oldest;
        }

        // Before overwriting/truncating a retained slot's conversation, snapshot its SWA+DFlash tail to host RAM.
        if (st.retained && (st.next_ephemeral || best_src_slot != slot || reused + 256 < st.pos)) {
            snapshot_slot_tail_to_host(slot);
        }
        st.ephemeral = st.next_ephemeral;

        // Case B: Check host SWA/DFlash snapshots backed by kv_pool.match_and_bind_radix_prefix() for a longer exact match.
        // Supports both exact snap_pos matches AND page-aligned sub-prefix matches within the saved SWA headroom!
        int best_snap_idx = -1;
        int best_snap_pos = reused;
        if (resume == 0 && radix_reuse_enabled && !swa_snapshots.empty()) {
            for (int si = 0; si < static_cast<int>(swa_snapshots.size()); ++si) {
                const auto& snap = swa_snapshots[static_cast<size_t>(si)];
                const int lim = std::min(snap.snap_pos, max_share_lim);
                if (lim <= best_snap_pos) continue;
                int m = 0;
                while (m < lim && snap.tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
                const int m_aligned = (m / 64) * 64;
                if (m_aligned <= best_snap_pos) continue;
                const int64_t snap_swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(snap.snap_pos) - snap.swa_count);
                const int64_t need_swa_from = (target_sw_win > 0)
                                                  ? std::max<int64_t>(0, static_cast<int64_t>(m_aligned) - target_sw_win)
                                                  : 0;
                if (snap_swa_oldest > need_swa_from) continue;
                best_snap_pos = m_aligned;
                best_snap_idx = si;
            }
        }

        bool copied_df_ring = resume_df_ready;
        bool restored_from_snapshot = false;
        int64_t copied_df_oldest = resume_df_oldest;
        if (resume > 0) {
            out_reused_tokens = resume;
        }
        if (best_snap_idx >= 0) {
            restored_from_snapshot = try_restore_snapshot_radix_or_ram(
                slot, prompt_ids, best_snap_idx, best_snap_pos, reused,
                reused, copied_swa_oldest, copied_df_ring, &copied_df_oldest);
            if (restored_from_snapshot) {
                out_reused_tokens = reused;
            }
        }

        if (!restored_from_snapshot && reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                if (best_src_slot != slot) {
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                    if (best_src_has_df) {
                        copy_slot_dflash_ring(best_src_slot, slot);
                        copied_df_ring = true;
                        const auto& src_st = batch_slots_state[static_cast<size_t>(best_src_slot)];
                        copied_df_oldest = std::max<int64_t>(
                            src_st.df_oldest,
                            std::max<int64_t>(0, static_cast<int64_t>(src_st.df_pos) - draft_kv_ring_cap));
                    }
                } else {
                    // Self-slot Turn-2 hit: SWA & DFlash rings are already in place with zero copy!
                    if (best_src_has_df) {
                        copied_df_ring = true;
                        copied_df_oldest = std::max<int64_t>(
                            st.df_oldest,
                            std::max<int64_t>(0, static_cast<int64_t>(st.df_pos) - draft_kv_ring_cap));
                    }
                }
                out_reused_tokens = reused;
                if (best_src_slot == slot || batch_slots_state[static_cast<size_t>(best_src_slot)].retained) {
                    ++retained_slot_hits;
                }
            } else {
                reused = 0;
                copied_swa_oldest = 0;
            }
        }
        st.retained = false;
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
        const bool seed_df_taps = (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1);
        // Only capture DFlash-2 taps within the trailing draft_sw_win (2048) prompt tokens:
        // earlier tokens in a 512K prompt would be immediately evicted from the 2048-token DFlash-2 window!
        const int df_tap_start = (draft_sw_win > 0 && n_prompt > draft_sw_win)
                                     ? (n_prompt - draft_sw_win)
                                     : 0;
        // If a prefix-sharing slot could not clone an intact source DFlash ring, roll back reused to df_tap_start
        // ONLY when the source SWA ring is still intact at df_tap_start (otherwise never corrupt target SWA!).
        if (seed_df_taps && !copied_df_ring && reused > df_tap_start) {
            const int64_t need_swa_rb = (target_sw_win > 0)
                                            ? std::max<int64_t>(0, static_cast<int64_t>(df_tap_start) - target_sw_win)
                                            : 0;
            if (copied_swa_oldest <= need_swa_rb) {
                reused = df_tap_start;
                out_reused_tokens = reused;
                kv_pool.release_from(slot, (reused + 63) / 64, batch_fence);
            }
        }
        // Up-front physical page feasibility check: if currently active/prefilling slots plus this prompt's
        // newly needed pages cannot possibly fit in total_phys_pages (even after evicting all idle Radix/retained
        // slots), reject immediately (<1 ms) instead of spending minutes prefilling into a guaranteed mid-prefill OOM.
        {
            std::vector<uint8_t> pinned_mask(static_cast<size_t>(parallel_slots), 0u);
            pinned_mask[static_cast<size_t>(slot)] = 1u;
            for (int s = 0; s < parallel_slots; ++s) {
                if (s == slot) continue;
                const auto& cand = batch_slots_state[static_cast<size_t>(s)];
                if (cand.active || cand.prefilling) pinned_mask[static_cast<size_t>(s)] = 1u;
            }
            const int64_t pinned_now = kv_pool.count_pinned_pages(pinned_mask);
            const int64_t need_new = kv_pool.estimate_write_pages(slot, reused, n_prompt - reused);
            const int64_t cow_slack = (reused > 0 && (reused % 64) != 0) ? 1 : 0;
            if (pinned_now + need_new - cow_slack > kv_pool.total_pages) {
                // If this was a self-slot Turn-2 hit that skipped the pre-Case-B snapshot, save its prefix first.
                if (reused >= 256 && best_src_slot == slot) {
                    st.all_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + reused);
                    st.pos = reused;
                    st.swa_oldest = copied_swa_oldest;
                    st.df_ready = copied_df_ring;
                    st.df_pos = copied_df_ring ? reused : 0;
                    st.df_oldest = copied_df_ring ? copied_df_oldest : 0;
                    snapshot_slot_tail_to_host(slot);
                }
                drop_slot_completely(slot, /*sync_release=*/true);
                out_err = "glimmer_kv_pool: out of physical pages (" + std::to_string(pinned_now) +
                          "/" + std::to_string(kv_pool.total_pages) + " pinned, need " +
                          std::to_string(need_new) + ")";
                return false;
            }
        }

        if (reused > 0) {
            total_reused_prompt_tokens += static_cast<uint64_t>(reused);
        }
        const bool df_taps_complete = seed_df_taps && (reused <= df_tap_start || copied_df_ring);
        int df_valid_pos = copied_df_ring ? reused : 0;
        int64_t df_valid_from = copied_df_ring ? copied_df_oldest : 0;
        auto preserve_partial_prefill = [&](int done_toks, bool retain_slot) {
            if (done_toks >= 64) {
                st.all_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_toks);
                st.pos = done_toks;
                st.swa_oldest = std::max<int64_t>(
                    copied_swa_oldest,
                    std::max<int64_t>(0, static_cast<int64_t>(done_toks) - batch_swa_cap));
                const int64_t need_df_from = (draft_sw_win > 0)
                                                 ? std::max<int64_t>(0, static_cast<int64_t>(done_toks) - draft_sw_win)
                                                 : 0;
                st.df_ready = df_taps_complete && (df_valid_pos == done_toks) && (df_valid_from <= need_df_from);
                st.df_pos = st.df_ready ? done_toks : 0;
                st.df_oldest = st.df_ready ? df_valid_from : 0;
                if (!st.ephemeral) kv_pool.publish_radix_prefix(slot, st.all_tokens.data(), done_toks);
                if (radix_reuse_enabled && done_toks >= 256) {
                    snapshot_slot_tail_to_host(slot);
                }
                if (retain_slot && radix_reuse_enabled) {
                    publish_and_retain_slot(slot, /*sync_if_dropped=*/true);
                    return;
                }
            }
            drop_slot_completely(slot, /*sync_release=*/true);
        };

        // Split [reused .. n_prompt-2] (prefill chunks) and [n_prompt-1] (T=1) so Slot 0 and
        // prefix-reusing Slots 1..N evaluate the final prompt token through the exact same T=1 path.
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        int next_swa_ckpt = swa_checkpoint_enabled ? (((reused / 16384) + 1) * 16384) : INT32_MAX;
        double yield_decode_s = 0.0;
        for (int off = reused; off < prefix_end; ) {
            const int step = wddm_safe_prefill_step(batch_prefill_chunk, off);
            const int chunk = std::min(step, prefix_end - off);
            const bool want_taps = df_taps_complete && (off + chunk > df_tap_start);
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, want_taps, out_err)) {
                preserve_partial_prefill(off, /*retain_slot=*/false);
                return false;
            }
            if (want_taps) {
                ingest_draft_taps_slot(slot, chunk, off);
                if (off > df_valid_pos) df_valid_from = off;
                df_valid_pos = off + chunk;
                if (draft_kv_ring_cap > 0) {
                    df_valid_from = std::max<int64_t>(df_valid_from, static_cast<int64_t>(df_valid_pos) - draft_kv_ring_cap);
                }
            }
            off += chunk;
#ifdef _WIN32
            if (off < prefix_end || on_prefill_slice) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                if (want_taps && model.draft_device != 0) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.draft_device].stream));
                }
            }
#endif
            if (swa_checkpoint_enabled && off >= next_swa_ckpt && off < prefix_end && off >= 256) {
                const int64_t cur_swa_old = std::max<int64_t>(
                    copied_swa_oldest,
                    std::max<int64_t>(0, static_cast<int64_t>(off) - batch_swa_cap));
                snapshot_slot_tail_to_host(slot, off, /*is_boundary=*/true, &prompt_ids, cur_swa_old);
                next_swa_ckpt = ((off / 16384) + 1) * 16384;
            }
            if (on_prefill_slice) {
                const double ys0 = now_sec();
                const bool keep_going = on_prefill_slice(off, n_prompt, (ys0 - t0 - yield_decode_s) * 1000.0);
                yield_decode_s += (now_sec() - ys0);
                if (!keep_going) {
                    out_prompt_ms = std::max(0.0, (now_sec() - t0 - yield_decode_s) * 1000.0);
                    preserve_partial_prefill(off, /*retain_slot=*/true);
                    out_err = "cancelled";
                    return false;
                }
            }
            if (off < prefix_end) {
                const char what = boundary(off);
                if (what == 'y') {
                    const int64_t need_df_from = (draft_sw_win > 0)
                                                     ? std::max<int64_t>(0, static_cast<int64_t>(off) - draft_sw_win)
                                                     : 0;
                    const bool df_ok = df_taps_complete && (df_valid_pos == off) && (df_valid_from <= need_df_from);
                    park_slot_state(slot, prompt_ids, off, copied_swa_oldest, df_ok, off, df_valid_from);
                    return false;
                }
                if (what != 0) {
                    preserve_partial_prefill(off, /*retain_slot=*/true);
                    out_err = "cancelled";
                    return false;
                }
            }
        }
        {
            const LogitMode lm = greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw;
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1, lm, df_taps_complete, out_err)) {
                preserve_partial_prefill(prefix_end, /*retain_slot=*/false);
                return false;
            }
            if (df_taps_complete) {
                ingest_draft_taps_slot(slot, 1, n_prompt - 1);
                if (n_prompt - 1 > df_valid_pos) df_valid_from = n_prompt - 1;
                df_valid_pos = n_prompt;
                if (draft_kv_ring_cap > 0) {
                    df_valid_from = std::max<int64_t>(df_valid_from, static_cast<int64_t>(df_valid_pos) - draft_kv_ring_cap);
                }
            }
        }

        st.opts = opts;
        st.rng.seed(opts.seed ? opts.seed : 42ULL);
        st.ze_seed = opts.seed ? opts.seed : 42ULL;
        st.online_cal.reset(dflash_temp_scale);
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) {
            tok = read_argmax_one();
        } else {
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        // Publish immutable full prompt pages into Radix prefix cache and capture a prompt-end SWA+DFlash
        // host snapshot BEFORE decode advances and overwrites the SWA ring! This guarantees ~99.8% Radix+SWA
        // reuse on Turn 2 even after >1,024-token reasoning turns where reasoning is stripped or reformatted.
        if (n_prompt >= 64 && !st.ephemeral) {
            kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);
        }

        st.all_tokens = prompt_ids;
        st.swa_oldest = std::max<int64_t>(
            copied_swa_oldest,
            std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap));
        out_first_token = tok;
        out_prompt_ms = std::max(0.0, (now_sec() - t0 - yield_decode_s) * 1000.0);

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        st.pos = n_prompt;
        st.df_pos = n_prompt;
        st.df_oldest = df_taps_complete ? df_valid_from : 0;
        st.df_ready = df_taps_complete;
        if (radix_reuse_enabled && n_prompt >= 512 && (n_prompt / 64) > (reused / 64)) {
            snapshot_slot_tail_to_host(slot);
        }
        if (!out_done) {
            st.active = true;
            st.retained = false;
            st.generated = 1;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
            if (use_suffix && batch_draft_mode >= 1) {
                st.suffix.reset(prompt_ids, tok);
                st.suffix_ready = true;
            } else {
                st.suffix_ready = false;
            }
        } else {
            publish_and_retain_slot(slot, /*sync_if_dropped=*/true);
        }
        return true;
    }


    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        StreamDrainOnUnwind drain_on_err(this);
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        // Solo C1 fallback when !paged_batch_active.
        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos,
                           greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        // Batched speculative verify fast paths:
        //   Tier 3 (mode>=2): Unified Batched DFlash-2 (B=1..8, incl. dynamic any-slot solo V=16 handoff) + Suffix fast-skip.
        //   Tier 2 (mode==1): Batched 128K SAM Suffix drafting (0 MiB extra VRAM).
        if (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1 &&
            !has_cpu_ffn && static_cast<int>(active.size()) <= 8) {
            if (try_batch_step_spec_dflash(active, out_steps)) {
                return true;
            }
        }
        if (batch_draft_mode >= 1 && use_suffix && !has_cpu_ffn &&
            static_cast<int>(active.size()) <= 8) {
            if (try_batch_step_spec_suffix(active, out_steps)) {
                return true;
            }
        }

        // Single-GPU multi-request batched decode (B in 1..64) with Bucketed CUDA Graphs {1, 2, 4, 8, 16, 32, 64}!
        auto& w = ws[0];
        const int B_actual = static_cast<int>(active.size());
        const int B_pad = batch_bucket(B_actual);
        const int bidx = batch_bucket_idx(B_pad);

        // 1. Prepare 1 new token page per active slot + stage token IDs (GPU gather) or embeddings & slot metadata.
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();
        bool all_greedy_no_pen = true;
        std::vector<int> step_slots;
        step_slots.reserve(static_cast<size_t>(B_actual));
        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            std::string perr;
            if (!prepare_slot_pages(s, st.pos, 1, perr)) {
                // Out of pages: gracefully terminate this slot so others continue safely.
                BatchSlotStep step;
                step.slot = s;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(s);
                continue;
            }
            const int lane = static_cast<int>(step_slots.size());
            step_slots.push_back(s);
            h_slot_ids.get()[lane] = s;
            h_slot_pos.get()[lane] = st.pos;
            h_group_slots.get()[lane] = s;
            h_group_pos0.get()[lane] = st.pos;
            h_group_row0.get()[lane] = lane;
            h_group_len.get()[lane] = 1;
            if (gpu_emb) {
                h_tok_ids.get()[lane] = st.last_token;
            } else {
                model.dequant_embeddings_to_f32(&st.last_token, 1,
                                                h_emb.get() + static_cast<size_t>(lane) * static_cast<size_t>(H));
            }
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
        }
        const int B_run = static_cast<int>(step_slots.size());
        if (B_run == 0) return !out_steps.empty();

        const int B_exec = batch_bucket(B_run);
        const int exec_bidx = batch_bucket_idx(B_exec);
        for (int i = B_run; i < B_exec; ++i) {
            h_slot_ids.get()[i] = -1;
            h_slot_pos.get()[i] = -1;
            h_group_slots.get()[i] = -1;
            h_group_pos0.get()[i] = -1;
            h_group_row0.get()[i] = i;
            h_group_len.get()[i] = 1;
            if (gpu_emb) {
                h_tok_ids.get()[i] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(i) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        (void)bidx;

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_group_slots, h_group_slots.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_group_pos0, h_group_pos0.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_group_row0, h_group_row0.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_group_len, h_group_len.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (gpu_emb) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(B_exec) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        // 2. Execute bucketed CUDA graph (or eager if CPU FFN split / profiling / V=1 DFlash tap preservation active).
        bool want_v1_taps = false;
        if (batch_draft_mode >= 2 && model.df_cfg.enabled && df_kv_slots_alloc > 1) {
            for (int i = 0; i < B_run; ++i) {
                if (batch_slots_state[static_cast<size_t>(step_slots[static_cast<size_t>(i)])].df_ready) {
                    want_v1_taps = true;
                    break;
                }
            }
        }
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        auto run_body = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                    B_exec, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
            }
            forward_paged_body(B_exec, w.d_slot_ids, w.d_slot_pos, lm, want_v1_taps,
                               /*is_batched_decode=*/true, /*n_attn_groups=*/B_exec,
                               /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                               /*prefer_allrows_attn=*/false);
        };
        if (!prof_ops_active && !has_cpu_ffn && !want_v1_taps && exec_bidx >= 0) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_greedy[exec_bidx] : graph_batch_raw[exec_bidx];
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_greedy_state[exec_bidx] : graph_batch_raw_state[exec_bidx];
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/(B_exec >= 16))) {
                run_body();
            }
        } else {
            run_body();
        }

        // 3. Harvest emitted tokens per active slot.
        if (all_greedy_no_pen) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.d_batch_argmax,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        } else if (use_gpu_sample) {
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            bool any_pen = false;
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                if (batch_slots_state[static_cast<size_t>(s)].opts.penalties_active()) {
                    any_pen = true;
                    break;
                }
            }
            if (any_pen) {
                apply_penalties_batch_step_gpu(step_slots, B_run);
            }
            if (B_run > sample_param_cap) {
                if (d_sample_params) {
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
                    cudaFree(d_sample_params);
                    d_sample_params = nullptr;
                }
                const int cap = std::max(B_run, std::max(parallel_slots, 16));
                GLIMMER_CUDA_CHECK(cudaMalloc(&d_sample_params, static_cast<size_t>(cap) * sizeof(kernels::BatchSampleParam)));
                h_sample_params.alloc(static_cast<size_t>(cap));
                sample_param_cap = cap;
            }
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                auto& p = h_sample_params.get()[i];
                p.inv_temp = (st.opts.temperature > 0.0f) ? (1.0f / std::max(1e-5f, st.opts.temperature)) : 0.0f;
                p.top_p = st.opts.top_p;
                p.min_p = st.opts.min_p;
                p.top_k = st.opts.top_k;
                p.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_params, h_sample_params.get(),
                static_cast<size_t>(B_run) * sizeof(kernels::BatchSampleParam),
                cudaMemcpyHostToDevice, tw.stream));
            kernels::k_sample_batch_gpu<<<static_cast<unsigned>(B_run), 256, 0, tw.stream>>>(
                tw.logits, d_sample_params, tw.argmax_ids, cfg.vocab_size, ++gpu_sample_step);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), tw.argmax_ids,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, tw.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
        } else if (use_batch_sync_consolidate) {
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            bool any_sampled = false;
            bool any_greedy = false;
            bool any_pen = false;
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                const auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.temperature > 0.0f) any_sampled = true;
                else any_greedy = true;
                if (st.opts.penalties_active()) any_pen = true;
            }
            if (any_pen) {
                apply_penalties_batch_step_gpu(step_slots, B_run);
            }
            if (any_greedy) {
                if ((cfg.vocab_size & 3) == 0 && tw.topk_part != nullptr) {
                    const int splits = (B_run <= 4) ? 32 : 20;
                    kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(B_run)), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, cfg.vocab_size, splits);
                    kernels::k_argmax_s2<<<static_cast<unsigned>(B_run), 32, 0, tw.stream>>>(
                        tw.topk_part, tw.argmax_ids, splits, cfg.vocab_size);
                } else {
                    kernels::k_argmax<<<static_cast<unsigned>(B_run), 256, 0, tw.stream>>>(
                        tw.logits, tw.argmax_ids, cfg.vocab_size);
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), tw.argmax_ids,
                    static_cast<size_t>(B_run) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
            }
            if (any_sampled) {
                const size_t need_floats = static_cast<size_t>(B_run) * static_cast<size_t>(cfg.vocab_size);
                if (h_batch_logits_cap < need_floats) {
                    const size_t alloc_floats = static_cast<size_t>(std::max(B_run, parallel_slots)) *
                                                static_cast<size_t>(cfg.vocab_size);
                    h_batch_logits.alloc(alloc_floats);
                    h_batch_logits_cap = alloc_floats;
                }
                for (int i = 0; i < B_run; ++i) {
                    const int s = step_slots[static_cast<size_t>(i)];
                    const auto& st = batch_slots_state[static_cast<size_t>(s)];
                    if (st.opts.temperature > 0.0f) {
                        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(cfg.vocab_size);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_batch_logits.get() + off,
                            tw.logits + off,
                            static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, tw.stream));
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.temperature > 0.0f) {
                    const size_t off = static_cast<size_t>(i) * static_cast<size_t>(cfg.vocab_size);
                    h_batch_tokens.get()[i] = sample_from_logits(
                        h_batch_logits.get() + off, cfg.vocab_size, st.opts, st.rng);
                }
            }
        } else {
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                }
                h_batch_tokens.get()[i] = next_token(i, st.opts, st.rng);
            }
        }

        // 4. Advance slot state, emit BatchSlotStep, and defer-release finished slots.
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);

        int32_t v1_tap_src[64];
        int32_t v1_tap_slots[64];
        int32_t v1_tap_pos[64];
        int v1_tap_count = 0;

        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int32_t tok = h_batch_tokens.get()[i];
            st.pos += 1;
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (st.opts.penalties_active()) st.pen_hist.push_back(tok);
            if (use_suffix && st.suffix_ready) st.suffix.commit(1, &tok, -1);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                publish_and_retain_slot(s, /*sync_if_dropped=*/false);
            }
            if (want_v1_taps && st.df_ready && (!step.finished || st.retained) && v1_tap_count < 64) {
                v1_tap_src[v1_tap_count] = i;
                v1_tap_slots[v1_tap_count] = s;
                v1_tap_pos[v1_tap_count] = st.df_pos;
                ++v1_tap_count;
                st.df_pos += 1;
                if (draft_kv_ring_cap > 0) {
                    const int64_t ev_df = static_cast<int64_t>(st.df_pos) - draft_kv_ring_cap;
                    if (ev_df > st.df_oldest) st.df_oldest = ev_df;
                }
            } else if (!want_v1_taps && batch_draft_mode >= 2) {
                st.df_ready = false;
            }
            out_steps.push_back(std::move(step));
        }
        if (v1_tap_count > 0) {
            ingest_draft_taps_batched(B_exec, v1_tap_src, v1_tap_slots, v1_tap_pos, v1_tap_count);
        }
        return true;
    }


    // Batched speculative verify with per-slot 128K SAM Suffix drafting (T_tot <= batch_spec_max_t).
    // Returns true if speculative step executed (at least 1 slot had drafts), false to fall back to V=1 batch step.
    bool try_batch_step_spec_suffix(const std::vector<int>& active, std::vector<BatchSlotStep>& out_steps) {
        StreamDrainOnUnwind drain_on_err(this);
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int B_actual = static_cast<int>(active.size());
        if (B_actual < 1 || B_actual > 8) return false;

        const int max_t = std::min(batch_spec_max_t, std::min(64, max_logit_rows));
        int per_slot_cap = 1;
        if (max_t >= 32) {
            per_slot_cap = (B_actual == 1) ? 32 : (B_actual == 2 ? 16 : (B_actual <= 4 ? 8 : 4));
        } else {
            per_slot_cap = (B_actual == 1) ? 16 : (B_actual == 2 ? 8 : (B_actual <= 4 ? 4 : 2));
        }

        struct SlotPlan {
            int slot = -1;
            int row0 = 0;
            int V = 1;
            int tentative_cursor = -1;
            std::vector<int32_t> toks; // [V]: toks[0]=last_token, toks[1..V-1]=drafts
        };
        std::vector<SlotPlan> plans;
        plans.reserve(static_cast<size_t>(B_actual));
        bool any_draft = false;

        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int rem_gen = st.max_tokens - st.generated;
            const int rem_ctx = max_ctx - st.pos;
            const int cap_v = std::min({per_slot_cap, std::max(1, rem_gen), std::max(1, rem_ctx)});

            SlotPlan pl;
            pl.slot = s;
            pl.toks.push_back(st.last_token);
            if (st.suffix_ready && cap_v >= 2) {
                const SuffixPeekResult sp = st.suffix.peek_result(st.last_token, cap_v);
                if (sp.has_draft() && sp.draft_len >= 1) {
                    const int nd = std::min(cap_v - 1, sp.draft_len);
                    for (int d = 0; d < nd; ++d) {
                        pl.toks.push_back(sp.draft_tokens[static_cast<size_t>(d)]);
                    }
                    pl.V = 1 + nd;
                    pl.tentative_cursor = sp.tentative_cursor;
                    any_draft = true;
                }
            }
            plans.push_back(std::move(pl));
        }
        if (!any_draft) return false;

        // Prepare pages per slot (retrying V=1 if speculative pages hit pool ceiling), build row & group metadata.
        auto& w = ws[0];
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();

        bool all_greedy_no_pen = true;
        std::vector<SlotPlan> run_plans;
        run_plans.reserve(plans.size());
        int T_tot = 0;
        int n_groups = 0;

        for (auto& pl : plans) {
            auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            std::string perr;
            if (!prepare_slot_pages(pl.slot, st.pos, pl.V, perr)) {
                if (pl.V > 1) {
                    pl.V = 1;
                    pl.toks.resize(1);
                    pl.tentative_cursor = -1;
                }
                if (!prepare_slot_pages(pl.slot, st.pos, 1, perr)) {
                    BatchSlotStep step;
                    step.slot = pl.slot;
                    step.token_id = cfg.eos_id;
                    step.finished = true;
                    step.finish_reason = "length";
                    step.generated = st.generated;
                    step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                    out_steps.push_back(std::move(step));
                    batch_cancel_impl(pl.slot);
                    continue;
                }
            }
            pl.row0 = T_tot;
            for (int v = 0; v < pl.V; ++v) {
                const int r = T_tot + v;
                h_slot_ids.get()[r] = pl.slot;
                h_slot_pos.get()[r] = st.pos + v;
                if (gpu_emb) {
                    h_tok_ids.get()[r] = pl.toks[static_cast<size_t>(v)];
                } else {
                    model.dequant_embeddings_to_f32(&pl.toks[static_cast<size_t>(v)], 1,
                                                    h_emb.get() + static_cast<size_t>(r) * static_cast<size_t>(H));
                }
            }
            for (int v0 = 0; v0 < pl.V; v0 += 4) {
                const int glen = std::min(4, pl.V - v0);
                h_group_slots.get()[n_groups] = pl.slot;
                h_group_pos0.get()[n_groups]  = st.pos + v0;
                h_group_row0.get()[n_groups]  = T_tot + v0;
                h_group_len.get()[n_groups]   = glen;
                ++n_groups;
            }
            T_tot += pl.V;
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
            run_plans.push_back(std::move(pl));
        }
        if (run_plans.empty()) return !out_steps.empty();

        const bool use_graph16 = (T_tot <= 16 && n_groups <= 12 && !prof_ops_active);
        const int T_exec = use_graph16 ? 16 : T_tot;
        const int ng_bucket_s = (n_groups <= 4) ? 0 : (n_groups <= 8) ? 1 : 2;
        const int n_groups_exec = use_graph16 ? ((ng_bucket_s + 1) * 4) : n_groups;
        for (int r = T_tot; r < T_exec; ++r) {
            h_slot_ids.get()[r] = -1;
            h_slot_pos.get()[r] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[r] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(r) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        for (int r = T_tot; r < T_exec && n_groups < n_groups_exec; r += 4) {
            const int glen = std::min(4, T_exec - r);
            h_group_slots.get()[n_groups] = -1;
            h_group_pos0.get()[n_groups]  = -1;
            h_group_row0.get()[n_groups]  = r;
            h_group_len.get()[n_groups]   = glen;
            ++n_groups;
        }
        while (n_groups < n_groups_exec) {
            h_group_slots.get()[n_groups] = -1;
            h_group_pos0.get()[n_groups]  = -1;
            h_group_row0.get()[n_groups]  = 0;
            h_group_len.get()[n_groups]   = 0;
            ++n_groups;
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (can_small_copy() && h_slot_ids.dev_ptr() && h_slot_pos.dev_ptr() &&
            h_group_slots.dev_ptr() && h_group_pos0.dev_ptr() &&
            h_group_row0.dev_ptr() && h_group_len.dev_ptr() &&
            (!gpu_emb || h_tok_ids.dev_ptr())) {
            const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_exec) * sizeof(int32_t));
            const uint32_t gb = static_cast<uint32_t>(static_cast<size_t>(n_groups_exec) * sizeof(int32_t));
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_slot_ids, h_slot_ids.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_slot_pos, h_slot_pos.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_group_slots, h_group_slots.dev_ptr(), gb},
                kernels::SmallCopyOp{w.d_group_pos0, h_group_pos0.dev_ptr(), gb},
                4);
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_group_row0, h_group_row0.dev_ptr(), gb},
                kernels::SmallCopyOp{w.d_group_len, h_group_len.dev_ptr(), gb},
                gpu_emb ? kernels::SmallCopyOp{w.d_tok_ids, h_tok_ids.dev_ptr(), tb} : kernels::SmallCopyOp{},
                {}, gpu_emb ? 3 : 2);
            if (gpu_emb) {
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, h_emb.get(), static_cast<size_t>(T_exec) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_slots, h_group_slots.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_pos0, h_group_pos0.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_row0, h_group_row0.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_len, h_group_len.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            if (gpu_emb) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, h_emb.get(), static_cast<size_t>(T_exec) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        }

        std::vector<int> run_slots_suf;
        run_slots_suf.reserve(run_plans.size());
        for (const auto& pl : run_plans) run_slots_suf.push_back(pl.slot);
        const bool use_allrows = should_use_allrows_attn(run_slots_suf);
        const int gslot = ng_bucket_s * 4 + (use_allrows ? 1 : 0);

        // Check whether penalty-free split-Top64 unscaled fast path applies across all active slots.
        bool can_unscaled_s = !all_greedy_no_pen && verify_split_top64 && ws[model.num_gpus - 1].topk_part != nullptr &&
                              T_tot <= kMaxSoloVerify;
        int pre_uni_topk_s = -1;
        for (const auto& pl : run_plans) {
            if (!can_unscaled_s) break;
            const auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            if (st.opts.penalties_active()) { can_unscaled_s = false; break; }
            if (st.opts.temperature > 0.0f) {
                if (st.opts.top_k <= 0 || st.opts.top_k > 64 || st.opts.top_k >= cfg.vocab_size) { can_unscaled_s = false; break; }
                if (pre_uni_topk_s < 0) pre_uni_topk_s = st.opts.top_k;
                else if (pre_uni_topk_s != st.opts.top_k) { can_unscaled_s = false; break; }
            }
        }
        if (pre_uni_topk_s <= 0) can_unscaled_s = false;

        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax
                                               : (can_unscaled_s ? LogitMode::AllRawUnscaled : LogitMode::AllRaw);
        auto run_body = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                    T_exec, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
            }
            forward_paged_body(T_exec, w.d_slot_ids, w.d_slot_pos, lm, /*capture_taps=*/false,
                               /*is_batched_decode=*/true, /*n_attn_groups=*/n_groups_exec,
                               /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                               /*prefer_allrows_attn=*/use_allrows);
        };
        if (use_graph16) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_spec_greedy[gslot]
                                                        : (can_unscaled_s ? graph_batch_spec_raw_unsc[gslot] : graph_batch_spec_raw[gslot]);
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_spec_greedy_state[gslot]
                                                 : (can_unscaled_s ? graph_batch_spec_raw_unsc_state[gslot] : graph_batch_spec_raw_state[gslot]);
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/true)) {
                run_body();
            }
        } else {
            run_body();
        }

        // Verify all T_tot rows with zero logit D2H!
        if (all_greedy_no_pen) {
            if (can_small_copy() && h_batch_tokens.dev_ptr()) {
                small_copy_sync(
                    w.stream,
                    kernels::SmallCopyOp{h_batch_tokens.dev_ptr(), w.d_batch_argmax,
                                         static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(int32_t))},
                    {}, {}, {}, 1);
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), w.d_batch_argmax,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, w.stream));
                wait_stream_fast(w.stream);
            }
            for (const auto& pl : run_plans) {
                for (int v = 0; v < pl.V; ++v) {
                    const int r = pl.row0 + v;
                    h_spec_accept.get()[r] = (v < pl.V - 1 &&
                                              h_batch_tokens.get()[r] == pl.toks[static_cast<size_t>(v + 1)])
                                                 ? 1 : 0;
                }
            }
        } else {
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            for (const auto& pl : run_plans) {
                auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(pl.row0, pl.V, st.pen_hist, pl.toks.data(), st.opts);
                }
                for (int v = 0; v < pl.V; ++v) {
                    auto& p = h_spec_params.get()[pl.row0 + v];
                    p.inv_temp = (st.opts.temperature > 0.0f)
                                     ? (1.0f / std::max(1e-5f, st.opts.temperature))
                                     : 0.0f;
                    p.top_p = st.opts.top_p;
                    p.min_p = st.opts.min_p;
                    p.top_k = st.opts.top_k;
                    p.draft_tok = (v < pl.V - 1) ? pl.toks[static_cast<size_t>(v + 1)] : -1;
                    p.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
                    p.cand_row = -1;
                }
            }
            if (can_small_copy() && h_spec_params.dev_ptr()) {
                small_copy_h2d_async(
                    tw.stream,
                    kernels::SmallCopyOp{d_spec_params, h_spec_params.dev_ptr(),
                                         static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(kernels::BatchSpecVerifyParam))},
                    {}, {}, {}, 1);
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    d_spec_params, h_spec_params.get(),
                    static_cast<size_t>(T_tot) * sizeof(kernels::BatchSpecVerifyParam),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            int uni_topk = -1;
            bool can_split_s = verify_split_top64 && tw.topk_part != nullptr && T_tot <= kMaxSoloVerify;
            for (int r = 0; r < T_tot && can_split_s; ++r) {
                const auto& pr = h_spec_params.get()[r];
                if (pr.inv_temp > 0.0f) {
                    if (pr.top_k <= 0 || pr.top_k > 64 || pr.top_k >= cfg.vocab_size) { can_split_s = false; break; }
                    if (uni_topk < 0) uni_topk = pr.top_k;
                    else if (uni_topk != pr.top_k) { can_split_s = false; break; }
                }
            }
            if (can_split_s && uni_topk > 0) {
                const bool precomputed_top64_s = can_unscaled_s && can_use_fused_lm_top64(tw, T_exec);
                if (precomputed_top64_s) {
                    kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                        tw.topk_part, d_spec_params, tw.argmax_ids, d_spec_accept,
                        cfg.vocab_size, ++gpu_sample_step, uni_topk, /*splits=*/1);
                } else {
                    constexpr int kSplits = 8;
                    const float l_scale = can_unscaled_s ? cfg.logit_scale : 1.0f;
                    const float l_cap   = can_unscaled_s ? cfg.logit_softcap : 0.0f;
                    kernels::k_top64_s1<<<dim3(kSplits, static_cast<unsigned>(T_tot)), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, cfg.vocab_size, uni_topk, kSplits, l_scale, l_cap);
                    kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                        tw.topk_part, d_spec_params, tw.argmax_ids, d_spec_accept,
                        cfg.vocab_size, ++gpu_sample_step, uni_topk, kSplits);
                }
            } else {
                if (can_unscaled_s) {
                    const int total = T_tot * cfg.vocab_size;
                    kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, tw.stream>>>(
                        tw.logits, total, cfg.logit_scale, cfg.logit_softcap);
                }
                kernels::k_verify_batch_spec_gpu<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                    tw.logits, d_spec_params, tw.argmax_ids, d_spec_accept, cfg.vocab_size, ++gpu_sample_step);
            }
            if (can_small_copy() && h_batch_tokens.dev_ptr() && h_spec_accept.dev_ptr()) {
                const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(int32_t));
                small_copy_sync(
                    tw.stream,
                    kernels::SmallCopyOp{h_batch_tokens.dev_ptr(), tw.argmax_ids, tb},
                    kernels::SmallCopyOp{h_spec_accept.dev_ptr(), d_spec_accept, tb},
                    {}, {}, 2);
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), tw.argmax_ids,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_spec_accept.get(), d_spec_accept,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
                wait_stream_fast(tw.stream);
            }
        }

        // Commit accepted tokens + bonus token per slot (implicit zero-cost KV rollback for rejected tail).
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);
        ++batch_spec_rounds;

        std::vector<int32_t> slot_emitted;
        slot_emitted.reserve(32);
        for (const auto& pl : run_plans) {
            auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            int accepted = 0;
            while (accepted < pl.V - 1 && h_spec_accept.get()[pl.row0 + accepted] != 0) {
                ++accepted;
            }
            const int commit_n = accepted + 1;
            const int old_pos = st.pos;
            const int64_t evicted = static_cast<int64_t>(old_pos + pl.V) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;

            batch_spec_offered += static_cast<uint64_t>(pl.V - 1);
            batch_spec_accepted += static_cast<uint64_t>(accepted);
            batch_spec_emitted += static_cast<uint64_t>(commit_n);
            ++batch_spec_suffix_rounds;

            slot_emitted.clear();
            bool finished_slot = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t tok = (i < accepted)
                                        ? pl.toks[static_cast<size_t>(i + 1)]
                                        : h_batch_tokens.get()[pl.row0 + accepted];
                st.pos += 1;
                st.generated += 1;
                st.last_token = tok;
                st.all_tokens.push_back(tok);
                slot_emitted.push_back(tok);
                if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

                const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
                const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

                BatchSlotStep step;
                step.slot = pl.slot;
                step.token_id = tok;
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                if (hit_eos || hit_len) {
                    step.finished = true;
                    step.finish_reason = hit_eos ? "stop" : "length";
                    publish_and_retain_slot(pl.slot, /*sync_if_dropped=*/false);
                    finished_slot = true;
                }
                out_steps.push_back(std::move(step));
                if (finished_slot) break;
            }
            if (!finished_slot && use_suffix && st.suffix_ready && !slot_emitted.empty()) {
                const int next_cur = (pl.V > 1 && accepted >= 1 && pl.tentative_cursor >= 0)
                                         ? (pl.tentative_cursor + static_cast<int>(slot_emitted.size()))
                                         : -1;
                st.suffix.commit(static_cast<int>(slot_emitted.size()), slot_emitted.data(), next_cur);
            }
        }
        return true;
    }

    // Unified Batched DFlash-2 + Suffix fast-skip speculative decode across B=1..8 active slots.
    //   B=1 -> offer_k=15 (V=16, dynamic any-slot solo handoff!)
    //   B=2 -> offer_k=7  (V=8,  T=16)
    //   B=3..4 -> offer_k=3 (V=4, T=16) [or offer_k=7 -> T=32 if GLIMMER_BATCH_SPEC_MAX_T=32]
    //   B=5..8 -> offer_k=1 (V=2, T=16) [or offer_k=3 -> T=32 if GLIMMER_BATCH_SPEC_MAX_T=32]
    bool try_batch_step_spec_dflash(const std::vector<int>& active, std::vector<BatchSlotStep>& out_steps) {
        StreamDrainOnUnwind drain_on_err(this);
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int B_actual = static_cast<int>(active.size());
        if (B_actual < 1 || B_actual > 8 || !model.df_cfg.enabled || df_kv_slots_alloc <= 1) return false;

        const int max_t = std::min(batch_spec_max_t, std::min(64, max_logit_rows));
        int default_k = 1;
        if (B_actual == 1) {
            default_k = std::min(draft_offer_k, 15);
        } else if (B_actual == 2) {
            default_k = (max_t >= 32) ? 15 : 7;
        } else if (B_actual <= 4) {
            default_k = (max_t >= 32) ? 7 : 3;
        } else {
            default_k = (max_t >= 32) ? 3 : 1;
        }
        int offer_k = (batch_dflash_k_override > 0) ? batch_dflash_k_override : default_k;
        // Clamp offer_k so B_actual * (offer_k + 1) <= max_t and B_actual * offer_k <= 32 (topk scratch cap).
        offer_k = std::min(offer_k, std::max(0, (max_t / B_actual) - 1));
        offer_k = std::min(offer_k, 32 / B_actual);
        offer_k = std::min(offer_k, model.df_cfg.block_size - 1);
        if (offer_k < 1) return false;

        // Check per-slot readiness & remaining token/ctx budgets.
        std::vector<int> df_slots;
        std::vector<int> df_pos_vec;
        std::vector<int32_t> df_anchors;
        df_slots.reserve(static_cast<size_t>(B_actual));
        df_pos_vec.reserve(static_cast<size_t>(B_actual));
        df_anchors.reserve(static_cast<size_t>(B_actual));

        struct SlotPlan {
            int slot = -1;
            int row0 = 0;
            int V = 1;
            int cap_v = 1;
            int rem_cap_v = 1;
            int tentative_cursor = -1;
            int df_cand_base = -1; // starting row in tw.df_cands/tw.df_cand_q when stochastic batched DFlash-2 used
            bool from_suffix = false;
            bool df_ready = false;
            std::vector<int32_t> toks;
        };
        std::vector<SlotPlan> plans;
        plans.reserve(static_cast<size_t>(B_actual));

        bool all_strong_suffix = (use_suffix && B_actual >= 1);
        bool any_can_spec = false;
        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int rem_gen = std::max(1, st.max_tokens - st.generated);
            const int rem_ctx = std::max(1, max_ctx - st.pos);
            const int rem_cap_v = std::min(rem_gen, rem_ctx);
            const int cap_v = std::min(offer_k + 1, rem_cap_v);

            SlotPlan pl;
            pl.slot = s;
            pl.cap_v = cap_v;
            pl.rem_cap_v = rem_cap_v;
            pl.df_ready = st.df_ready;
            pl.toks.push_back(st.last_token);

            bool slot_strong_suf = false;
            if (use_suffix && st.suffix_ready && cap_v >= 2) {
                const SuffixPeekResult sp = st.suffix.peek_result(st.last_token, cap_v);
                const int min_ctx_req = (B_actual == 1) ? suffix_min_dflash : 4;
                if (sp.has_draft() && sp.draft_len >= std::min(offer_k, cap_v - 1) &&
                    sp.matched_ctx_len >= min_ctx_req) {
                    const int nd = std::min(cap_v - 1, sp.draft_len);
                    for (int d = 0; d < nd; ++d) pl.toks.push_back(sp.draft_tokens[static_cast<size_t>(d)]);
                    pl.V = 1 + nd;
                    pl.tentative_cursor = sp.tentative_cursor;
                    pl.from_suffix = true;
                    slot_strong_suf = true;
                    any_can_spec = true;
                }
            }
            if (!slot_strong_suf) {
                all_strong_suffix = false;
                if (cap_v >= 2 && st.df_ready) {
                    df_slots.push_back(s);
                    df_pos_vec.push_back(st.df_pos);
                    df_anchors.push_back(st.last_token);
                    any_can_spec = true;
                }
            }
            plans.push_back(std::move(pl));
        }
        if (!any_can_spec) return false;

        const bool prof = prof_rounds;
        const double t0 = prof ? now_sec() : 0.0;

        // Run ONE batched DFlash-2 forward pass for all slots that did not take the strong Suffix fast-skip!
        const bool df_adapt = env_batch_df_adapt();
        static const int df_adapt_k = []() {
            const char* e = std::getenv("GLIMMER_BATCH_DF_ADAPT_K");
            return (e && *e) ? std::clamp(std::atoi(e), 2, 15) : 5;
        }();
        static const float df_min_p = []() {
            const char* e = std::getenv("GLIMMER_BATCH_DF_MIN_P");
            return (e && *e) ? std::clamp(static_cast<float>(std::atof(e)), 0.0f, 0.99f) : 0.0f;
        }();
        bool used_dflash = false;
        bool batch_df_stochastic = false;
        std::vector<SlotPlan> run_plans;
        run_plans.reserve(plans.size());
        int T_exec = 0;
        double t1 = t0;
        double t2 = t0;

        // Phase 3.3: Opt-in Paged BGEN B=1 Tree-16 (slot-agnostic single-graph draft+verify + non-zero-slot KV compaction).
        if (use_dflash_tree && use_dflash_tree_batch1 && B_actual == 1 && !prof_ops_active &&
            !all_strong_suffix && static_cast<int>(df_slots.size()) == 1 &&
            model.num_gpus == 1 && paged_batch_active && d_bzs_meta != nullptr && h_bzs_meta.get() != nullptr &&
            can_gpu_embed() && !model.selector_on_host && !ref_f32_mode && !use_ze_spec &&
            use_kv_split && ws[0].kv_part_o != nullptr && ws[0].has_wmma &&
            ws[0].d_tree_meta != nullptr && ws[0].d_tree_kv_layers != nullptr &&
            cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128 &&
            offer_k == 15 && model.df_cfg.block_size == kMaxDraft) {
            const auto& pl = plans[0];
            auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            const bool greedy_b1 = (st.opts.temperature <= 0.0f);
            const bool stoch_b1 = (st.opts.temperature > 0.0f) && verify_split_top64 &&
                                  ws[0].topk_part != nullptr &&
                                  st.opts.top_k > 0 && st.opts.top_k <= 64 && st.opts.top_k < cfg.vocab_size;
            std::string perr;
            if (!st.opts.penalties_active() && (greedy_b1 || stoch_b1) &&
                pl.cap_v >= kMaxDraft && st.pos + kMaxDraft <= max_ctx &&
                prepare_slot_pages(pl.slot, st.pos, kMaxDraft, perr)) {
                auto& w = ws[0];
                const int slot = pl.slot;
                auto* meta = h_bzs_meta.get();
                std::memset(meta, 0, sizeof(kernels::BatchZeroSyncMeta));
                meta->B_df = 1;
                meta->T_df = kMaxDraft;
                meta->n_df_ids = kMaxDraft;
                meta->verify_rows = kMaxDraft;
                meta->n_groups_exec = 1;
                meta->df_anchors[0] = st.last_token;
                meta->df_batch_slots[0] = slot;
                meta->df_batch_kv_len[0] = st.df_pos + kMaxDraft;
                if (draft_kv_ring_cap > 0) {
                    const int64_t ev_df = static_cast<int64_t>(st.df_pos + kMaxDraft) - draft_kv_ring_cap;
                    if (ev_df > st.df_oldest) st.df_oldest = ev_df;
                }
                const float ts = dflash_online_cal ? st.online_cal.current_scale(dflash_temp_scale) : dflash_temp_scale;
                meta->df_sample_state[0] = make_draft_sample_state(&st.opts, &st.rng, static_cast<uint32_t>(st.pos), ts);
                for (int m = 0; m < kMaxDraft; ++m) {
                    meta->df_row_slots[m] = slot;
                    meta->df_row_pos[m] = st.df_pos + m;
                    meta->slot_ids[m] = slot;
                    meta->slot_pos[m] = st.pos + m;
                }
                meta->group_slots[0] = slot;
                meta->group_pos0[0] = st.pos;
                meta->group_row0[0] = 0;
                meta->group_len[0] = kMaxDraft;

                const bool send_graft = use_dflash_graft && w.d_df_graft != nullptr && h_df_graft.get() != nullptr;
                if (send_graft) {
                    int32_t graft_buf[4] = {-1, -1, -1, -1};
                    const int n_graft = (use_suffix && st.suffix_ready)
                                            ? st.suffix.graft_tokens(st.last_token, graft_buf, 4)
                                            : 0;
                    h_df_graft.get()[0] = std::clamp(n_graft, 0, 4);
                    for (int gi = 0; gi < 4; ++gi) {
                        h_df_graft.get()[1 + gi] = (gi < n_graft) ? graft_buf[gi] : -1;
                    }
                }

                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                if (can_small_copy() && h_bzs_meta.dev_ptr() && (!send_graft || h_df_graft.dev_ptr())) {
                    small_copy_h2d_async(
                        w.stream,
                        kernels::SmallCopyOp{d_bzs_meta, h_bzs_meta.dev_ptr(),
                                             static_cast<uint32_t>(sizeof(kernels::BatchZeroSyncMeta))},
                        send_graft ? kernels::SmallCopyOp{w.d_df_graft, h_df_graft.dev_ptr(),
                                                          static_cast<uint32_t>(5u * sizeof(int32_t))}
                                   : kernels::SmallCopyOp{},
                        {}, {}, send_graft ? 2 : 1);
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        d_bzs_meta, meta, sizeof(kernels::BatchZeroSyncMeta),
                        cudaMemcpyHostToDevice, w.stream));
                    if (send_graft) {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            w.d_df_graft, h_df_graft.get(), 5u * sizeof(int32_t),
                            cudaMemcpyHostToDevice, w.stream));
                    }
                }

                const LogitMode b1_lm = greedy_b1 ? LogitMode::AllGreedyArgmax : LogitMode::AllRawUnscaled;
                auto run_b1_tree_body = [&]() {
                    kernels::k_unpack_batch_zs_meta<<<1, 32, 0, w.stream>>>(
                        d_bzs_meta, w.df_anchor, w.df_sample_state,
                        w.d_df_batch_slots, w.d_df_batch_kv_len,
                        w.d_df_row_slots, w.d_df_row_pos,
                        w.d_slot_ids, w.d_slot_pos,
                        w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len,
                        d_spec_params);
                    draft_propose_batched_body_gpu(w, /*B_df=*/1, /*M=*/kMaxDraft, /*offer_k=*/kMaxDraft - 1,
                                                   /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true,
                                                   /*use_tree=*/true);
                    kernels::launch_gather_embed_f32(
                        d_emb_table, model.tok_embd.qtype, w.df_ids, w.res,
                        kMaxDraft, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
                    forward_paged_body(kMaxDraft, w.d_slot_ids, w.d_slot_pos, b1_lm, /*capture_taps=*/true,
                                       /*is_batched_decode=*/true, /*n_attn_groups=*/1,
                                       /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                                       /*prefer_allrows_attn=*/false, /*use_solo_argmax=*/true,
                                       /*max_attn_group_len=*/kMaxDraft,
                                       &w.d_tree_meta->mask[0], &w.d_tree_meta->depth[0]);
                };
                const int gidx_t = greedy_b1 ? 0 : 1;
                if (!run_or_capture_graph(0, w.stream, graph_batch_b1_tree[gidx_t],
                                          graph_batch_b1_tree_state[gidx_t], run_b1_tree_body,
                                          nullptr, /*warmup_first=*/true)) {
                    run_b1_tree_body();
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;

                const kernels::DflashTreeVerifyOut tout =
                    greedy_b1
                        ? verify_tree_greedy(st.pos, slot)
                        : verify_tree_leviathan(st.pos, st.opts, st.rng, ++gpu_sample_step,
                                                /*unscaled_logits=*/true, slot,
                                                dflash_online_cal ? &st.online_cal : nullptr);
                const uint64_t prev_fence = batch_fence++;
                kv_pool.complete_release(prev_fence);
                ++batch_spec_rounds;
                ++batch_spec_dflash_rounds;

                const int accepted = std::clamp(tout.accepted, 0, kMaxDraft - 1);
                const int commit_n = accepted + 1;
                const int old_pos = st.pos;
                const int64_t evicted = static_cast<int64_t>(old_pos + kMaxDraft) - batch_swa_cap;
                if (evicted > st.swa_oldest) st.swa_oldest = evicted;

                batch_spec_offered += static_cast<uint64_t>(kMaxDraft - 1);
                batch_spec_accepted += static_cast<uint64_t>(accepted);

                std::vector<int32_t> slot_emitted;
                slot_emitted.reserve(static_cast<size_t>(commit_n));
                bool finished_slot = false;
                int emitted_n = 0;
                for (int i = 0; i < commit_n; ++i) {
                    const int32_t tok = tout.emit_tokens[i];
                    st.pos += 1;
                    st.generated += 1;
                    st.last_token = tok;
                    st.all_tokens.push_back(tok);
                    slot_emitted.push_back(tok);
                    ++emitted_n;
                    const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
                    const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
                    BatchSlotStep step;
                    step.slot = slot;
                    step.token_id = tok;
                    step.generated = st.generated;
                    step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                    if (hit_eos || hit_len) {
                        step.finished = true;
                        step.finish_reason = hit_eos ? "stop" : "length";
                        publish_and_retain_slot(slot, /*sync_if_dropped=*/false);
                        finished_slot = true;
                    }
                    out_steps.push_back(std::move(step));
                    if (finished_slot) break;
                }
                batch_spec_emitted += static_cast<uint64_t>(emitted_n);
                if ((!finished_slot || st.retained) && st.df_ready && emitted_n > 0) {
                    int32_t tap_src[16], tap_slots[16], tap_pos[16];
                    for (int i = 0; i < emitted_n; ++i) {
                        tap_src[i] = i;
                        tap_slots[i] = slot;
                        tap_pos[i] = st.df_pos + i;
                    }
                    st.df_pos += emitted_n;
                    if (draft_kv_ring_cap > 0) {
                        const int64_t ev_df = static_cast<int64_t>(st.df_pos) - draft_kv_ring_cap;
                        if (ev_df > st.df_oldest) st.df_oldest = ev_df;
                    }
                    ingest_draft_taps_batched(kMaxDraft, tap_src, tap_slots, tap_pos, emitted_n);
                    if (prof) {
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.draft_device].stream));
                    }
                }
                if (!finished_slot && use_suffix && st.suffix_ready && !slot_emitted.empty()) {
                    st.suffix.commit(static_cast<int>(slot_emitted.size()), slot_emitted.data(), -1);
                }
                return true;
            }
        }

        // Phase 3B + 4C + Sprint G: 1-Sync Full-Step Batch-1..8 Super-Graph (T=16 or T=32, 1 H2D + 1 HIP Graph + 1 D2H + 1 Sync!).
        // Exact RNG & token parity with the 2-sync path; supports both uniform width and unbiased GPU-side dynamic k_i knapsack (GLIMMER_BATCH_DF_ADAPT=1).
        bool zs_executed = false;
        bool batch_cal_ready = false;
        const float* batch_cal_ptr = nullptr;
        if (batch_zero_sync && !prof_ops_active && !all_strong_suffix &&
            model.num_gpus == 1 && d_bzs_meta != nullptr && d_bzs_out != nullptr &&
            can_gpu_embed() && !model.selector_on_host &&
            static_cast<int>(df_slots.size()) == B_actual && B_actual >= 1 && B_actual <= 8) {
            const auto& dc = model.df_cfg;
            const int B_df = B_actual;
            const bool zs_use_adapt = df_adapt && B_df >= 2;
            const int max_even_k = std::max(1, (((32 / std::max(1, B_df)) & ~1) - 1));
            const int zs_offer_k = zs_use_adapt
                                       ? std::min({std::max(offer_k, df_adapt_k), max_even_k, dc.block_size - 1})
                                       : offer_k;
            const int zs_vr = (max_t > 16 && (zs_use_adapt || B_df * (zs_offer_k + 1) > 16)) ? 32 : 16;
            const int min_even_m = ((zs_offer_k + 1) + 1) & ~1;
            const int auto_m = std::clamp(((zs_vr / std::max(1, B_df)) & ~1), min_even_m, dc.block_size);
            const int M = (batch_df_m_override > 0)
                              ? std::clamp(batch_df_m_override, min_even_m, dc.block_size)
                              : auto_m;
            const int T_df = B_df * M;
            const int K_tot = B_df * zs_offer_k;
            const int n_df_ids = B_df * (zs_offer_k + 1);
            auto& w = ws[0];

            bool zs_ok = (zs_offer_k >= 1 && zs_offer_k <= 15 && K_tot <= 32 && K_tot <= max_logit_rows &&
                          zs_vr <= max_logit_rows && T_df <= 32 && n_df_ids <= 32);
            bool zs_all_greedy = true;
            int zs_uni_topk = -1;
            int zs_T_tot = 0;
            int zs_max_v = 0;
            auto zs_slot_max_v = [&](const SlotPlan& pl) -> int {
                return zs_use_adapt
                           ? std::min({zs_offer_k + 1, pl.rem_cap_v, zs_vr - (B_df - 1)})
                           : (1 + std::min(zs_offer_k, pl.cap_v - 1));
            };
            for (int b = 0; b < B_df && zs_ok; ++b) {
                const auto& pl = plans[static_cast<size_t>(b)];
                const auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                const int V_b = zs_slot_max_v(pl);
                zs_T_tot += zs_use_adapt ? 1 : V_b;
                zs_max_v = std::max(zs_max_v, V_b);
                if (st.opts.penalties_active()) { zs_ok = false; break; }
                if (st.opts.temperature > 0.0f) {
                    zs_all_greedy = false;
                    if (!verify_split_top64 || w.topk_part == nullptr ||
                        st.opts.top_k <= 0 || st.opts.top_k > 64 || st.opts.top_k >= cfg.vocab_size) {
                        zs_ok = false;
                        break;
                    }
                    if (zs_uni_topk < 0) zs_uni_topk = st.opts.top_k;
                    else if (zs_uni_topk != st.opts.top_k) { zs_ok = false; break; }
                }
            }
            if (zs_ok && !zs_all_greedy && zs_uni_topk <= 0) zs_ok = false;
            if (zs_ok && (zs_T_tot <= 0 || zs_T_tot > zs_vr)) zs_ok = false;

            const bool zs_use_w16 = zs_ok && attn_split_w16 && w.has_wmma &&
                                    paged_wmma_split_mode >= 2 && B_df <= 2 &&
                                    zs_max_v >= 5 && zs_max_v <= 16;
            const int zs_grp_sz = zs_use_w16 ? 16 : 4;
            int zs_n_groups = 0;
            if (zs_ok) {
                if (zs_use_adapt) {
                    zs_n_groups = zs_use_w16 ? B_df : (B_df + (zs_vr - B_df) / 4);
                } else {
                    for (int b = 0; b < B_df; ++b) {
                        const int V_b = zs_slot_max_v(plans[static_cast<size_t>(b)]);
                        zs_n_groups += (V_b + zs_grp_sz - 1) / zs_grp_sz;
                    }
                }
                if (zs_n_groups > 16) zs_ok = false;
            }
            if (zs_ok) {
                // Pre-prepare physical pages for the MAXIMUM possible V_b each slot could receive on GPU!
                for (int b = 0; b < B_df; ++b) {
                    const auto& pl = plans[static_cast<size_t>(b)];
                    const auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                    const int max_v_b = zs_slot_max_v(pl);
                    std::string perr;
                    if (!prepare_slot_pages(pl.slot, st.pos, max_v_b, perr)) {
                        zs_ok = false;
                        break;
                    }
                }
            }

            if (zs_ok) {
                auto* meta = h_bzs_meta.get();
                std::memset(meta, 0, sizeof(kernels::BatchZeroSyncMeta));
                meta->B_df = B_df;
                meta->T_df = T_df;
                meta->n_df_ids = n_df_ids;
                meta->verify_rows = zs_vr;

                const int zs_n_groups_exec = zs_use_w16
                                                 ? B_df
                                                 : (((zs_n_groups + 3) / 4) * 4);
                meta->n_groups_exec = zs_n_groups_exec;

                // Step 1: exact same RNG order as draft_propose_batched() -> make_draft_sample_state() per slot.
                bool zs_any_stoch = false;
                for (int b = 0; b < B_df; ++b) {
                    const int s = df_slots[static_cast<size_t>(b)];
                    auto& sst = batch_slots_state[static_cast<size_t>(s)];
                    meta->df_anchors[b] = df_anchors[static_cast<size_t>(b)];
                    meta->df_batch_slots[b] = s;
                    meta->df_batch_kv_len[b] = df_pos_vec[static_cast<size_t>(b)] + M;
                    if (draft_kv_ring_cap > 0) {
                        const int64_t ev_df = static_cast<int64_t>(df_pos_vec[static_cast<size_t>(b)] + M) - draft_kv_ring_cap;
                        if (ev_df > sst.df_oldest) sst.df_oldest = ev_df;
                    }
                    const float ts = dflash_online_cal ? sst.online_cal.current_scale(dflash_temp_scale) : dflash_temp_scale;
                    auto ds = make_draft_sample_state(&sst.opts, &sst.rng, static_cast<uint32_t>(sst.pos), ts);
                    if (ds.inv_temp > 0.0f) zs_any_stoch = true;
                    meta->df_sample_state[b] = ds;
                    for (int m = 0; m < M; ++m) {
                        meta->df_row_slots[b * M + m] = s;
                        meta->df_row_pos[b * M + m] = df_pos_vec[static_cast<size_t>(b)] + m;
                    }
                }

                // Step 2: populate target verify metadata (fixed layout OR GPU-side knapsack inputs).
                int cur_r = 0;
                int cur_g = 0;
                std::vector<int> zs_run_slots;
                zs_run_slots.reserve(static_cast<size_t>(B_df));
                if (zs_use_adapt) {
                    meta->adapt_min_p = df_min_p;
                    meta->propose_k = zs_offer_k;
                    meta->adapt_grp_sz = zs_grp_sz;
                    meta->adapt_uni_topk = (zs_uni_topk > 0) ? zs_uni_topk : 1;
                    for (int b = 0; b < B_df; ++b) {
                        auto pl = plans[static_cast<size_t>(b)];
                        auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                        const int max_v_b = zs_slot_max_v(pl);
                        pl.V = max_v_b; // overwritten from GPU out->slot_v[b] after sync
                        pl.row0 = 0;    // overwritten from GPU out->slot_row0[b] after sync
                        pl.df_cand_base = zs_any_stoch ? (b * zs_offer_k) : -1;
                        zs_run_slots.push_back(pl.slot);
                        meta->adapt_slot_id[b] = pl.slot;
                        meta->adapt_slot_pos0[b] = st.pos;
                        meta->adapt_max_v[b] = max_v_b;
                        const bool sl_stoch = zs_any_stoch && (st.opts.temperature > 0.0f);
                        meta->adapt_use_stoch[b] = sl_stoch ? 1 : 0;
                        meta->adapt_conf_inv_t[b] = (st.opts.temperature > 0.0f)
                                                        ? std::clamp(1.0f / std::max(1e-5f, st.opts.temperature), 0.5f, 4.0f)
                                                        : 1.0f;
                        auto& bp = meta->adapt_slot_param[b];
                        bp.inv_temp = (st.opts.temperature > 0.0f)
                                          ? (1.0f / std::max(1e-5f, st.opts.temperature))
                                          : 0.0f;
                        bp.top_p = st.opts.top_p;
                        bp.min_p = st.opts.min_p;
                        bp.top_k = st.opts.top_k;
                        bp.draft_tok = -1;
                        bp.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
                        bp.cand_row = -1;
                        run_plans.push_back(std::move(pl));
                    }
                    cur_r = zs_vr;
                } else {
                    for (int b = 0; b < B_df; ++b) {
                        auto pl = plans[static_cast<size_t>(b)];
                        auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                        const int nd = std::min(zs_offer_k, pl.cap_v - 1);
                        pl.V = 1 + nd;
                        pl.row0 = cur_r;
                        pl.df_cand_base = zs_any_stoch ? (b * zs_offer_k) : -1;
                        zs_run_slots.push_back(pl.slot);
                        const int df_base = b * (zs_offer_k + 1);
                        for (int v = 0; v < pl.V; ++v) {
                            const int r = cur_r + v;
                            meta->slot_ids[r] = pl.slot;
                            meta->slot_pos[r] = st.pos + v;
                            meta->row_df_src[r] = df_base + v;
                            meta->row_draft_next_src[r] = (v < pl.V - 1) ? (df_base + v + 1) : -1;
                            auto& p = meta->spec_params[r];
                            p.inv_temp = (st.opts.temperature > 0.0f)
                                             ? (1.0f / std::max(1e-5f, st.opts.temperature))
                                             : 0.0f;
                            p.top_p = st.opts.top_p;
                            p.min_p = st.opts.min_p;
                            p.top_k = st.opts.top_k;
                            p.draft_tok = -1; // overwritten by k_scatter_df_to_batch_verify
                            p.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
                            p.cand_row = (v < pl.V - 1 && pl.df_cand_base >= 0 && st.opts.temperature > 0.0f)
                                             ? (pl.df_cand_base + v)
                                             : -1;
                        }
                        for (int v0 = 0; v0 < pl.V; v0 += zs_grp_sz) {
                            const int glen = std::min(zs_grp_sz, pl.V - v0);
                            meta->group_slots[cur_g] = pl.slot;
                            meta->group_pos0[cur_g]  = st.pos + v0;
                            meta->group_row0[cur_g]  = cur_r + v0;
                            meta->group_len[cur_g]   = glen;
                            ++cur_g;
                        }
                        cur_r += pl.V;
                        run_plans.push_back(std::move(pl));
                    }
                    for (int r = cur_r; r < zs_vr; ++r) {
                        meta->slot_ids[r] = -1;
                        meta->slot_pos[r] = -1;
                        meta->row_df_src[r] = -1;
                        meta->row_draft_next_src[r] = -1;
                        auto& p = meta->spec_params[r];
                        p.inv_temp = 0.0f;
                        p.top_p = 1.0f;
                        p.min_p = 0.0f;
                        p.top_k = (zs_uni_topk > 0) ? zs_uni_topk : 1;
                        p.draft_tok = -1;
                        p.seed = 0ULL;
                        p.cand_row = -1;
                    }
                    for (int r = cur_r; r < zs_vr && cur_g < zs_n_groups_exec; r += zs_grp_sz) {
                        const int glen = std::min(zs_grp_sz, zs_vr - r);
                        meta->group_slots[cur_g] = -1;
                        meta->group_pos0[cur_g]  = -1;
                        meta->group_row0[cur_g]  = r;
                        meta->group_len[cur_g]   = glen;
                        ++cur_g;
                    }
                    while (cur_g < zs_n_groups_exec) {
                        meta->group_slots[cur_g] = -1;
                        meta->group_pos0[cur_g]  = -1;
                        meta->group_row0[cur_g]  = 0;
                        meta->group_len[cur_g]   = 0;
                        ++cur_g;
                    }
                }
                meta->step_idx = zs_all_greedy ? 0u : ++gpu_sample_step;

                const bool zs_use_allrows = (zs_vr <= 16) && should_use_allrows_attn(zs_run_slots);
                const bool zs_precomp_top64 = !zs_all_greedy && can_use_fused_lm_top64(w, zs_vr);
                const LogitMode zs_lm = zs_all_greedy ? LogitMode::AllGreedyArgmax : LogitMode::AllRawUnscaled;
                const kernels::DraftCand* zs_cands = zs_any_stoch ? w.df_cands : nullptr;
                const float* zs_candq = zs_any_stoch ? w.df_cand_q : nullptr;
                const bool zs_use_cal = dflash_online_cal && !zs_all_greedy && zs_any_stoch &&
                                        w.df_cand_scores != nullptr && w.d_cal_acc != nullptr;
                const float* zs_candsc = zs_use_cal ? w.df_cand_scores : nullptr;
                float* zs_cal_out = zs_use_cal ? w.d_cal_acc : nullptr;
                const uint32_t* d_bzs_step_idx = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(d_bzs_meta) +
                    offsetof(kernels::BatchZeroSyncMeta, step_idx));

                // 1 H2D copy (~3.5 KiB, 100% compute-stream via k_small_copy_4 on WDDM)
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                if (can_small_copy() && h_bzs_meta.dev_ptr()) {
                    small_copy_h2d_async(
                        w.stream,
                        kernels::SmallCopyOp{d_bzs_meta, h_bzs_meta.dev_ptr(),
                                             static_cast<uint32_t>(sizeof(kernels::BatchZeroSyncMeta))},
                        {}, {}, {}, 1);
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        d_bzs_meta, meta, sizeof(kernels::BatchZeroSyncMeta),
                        cudaMemcpyHostToDevice, w.stream));
                }

                auto run_zs_body = [&]() {
                    kernels::k_unpack_batch_zs_meta<<<1, 32, 0, w.stream>>>(
                        d_bzs_meta, w.df_anchor, w.df_sample_state,
                        w.d_df_batch_slots, w.d_df_batch_kv_len,
                        w.d_df_row_slots, w.d_df_row_pos,
                        w.d_slot_ids, w.d_slot_pos,
                        w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len,
                        d_spec_params);
                    draft_propose_batched_body_gpu(w, B_df, M, zs_offer_k, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
                    if (zs_use_adapt) {
                        kernels::k_batch_zs_knapsack_scatter<<<1, 32, 0, w.stream>>>(
                            d_bzs_meta, w.df_ids, zs_any_stoch ? w.df_cand_q : nullptr, w.df_cand_scores,
                            w.d_tok_ids, w.d_slot_ids, w.d_slot_pos,
                            w.d_group_slots, w.d_group_pos0, w.d_group_row0, w.d_group_len,
                            d_spec_params, d_bzs_out);
                    } else {
                        kernels::k_scatter_df_to_batch_verify<<<1, 32, 0, w.stream>>>(
                            d_bzs_meta, w.df_ids, w.d_tok_ids, d_spec_params);
                    }
                    kernels::launch_gather_embed_f32(
                        d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                        zs_vr, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
                    forward_paged_body(zs_vr, w.d_slot_ids, w.d_slot_pos, zs_lm, /*capture_taps=*/true,
                                       /*is_batched_decode=*/true, /*n_attn_groups=*/zs_n_groups_exec,
                                       /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                                       /*prefer_allrows_attn=*/zs_use_allrows, /*use_solo_argmax=*/false,
                                       /*max_attn_group_len=*/zs_grp_sz);
                    if (zs_all_greedy) {
                        kernels::k_pack_batch_zs_out<<<1, 32, 0, w.stream>>>(
                            d_bzs_meta, w.d_batch_argmax, nullptr, d_spec_params,
                            w.df_ids, d_bzs_out, /*compute_greedy_accept=*/true, nullptr);
                    } else {
                        if (zs_precomp_top64) {
                            kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(zs_vr), 256, 0, w.stream>>>(
                                w.topk_part, d_spec_params, w.argmax_ids, d_spec_accept,
                                cfg.vocab_size, 0u, zs_uni_topk, /*splits=*/1,
                                zs_cands, zs_candq, d_bzs_step_idx, zs_candsc, zs_cal_out);
                        } else {
                            constexpr int kSplits = 8;
                            kernels::k_top64_s1<<<dim3(kSplits, static_cast<unsigned>(zs_vr)), 256, 0, w.stream>>>(
                                w.logits, w.topk_part, cfg.vocab_size, zs_uni_topk, kSplits,
                                cfg.logit_scale, cfg.logit_softcap);
                            kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(zs_vr), 256, 0, w.stream>>>(
                                w.topk_part, d_spec_params, w.argmax_ids, d_spec_accept,
                                cfg.vocab_size, 0u, zs_uni_topk, kSplits,
                                zs_cands, zs_candq, d_bzs_step_idx, zs_candsc, zs_cal_out);
                        }
                        kernels::k_pack_batch_zs_out<<<1, 32, 0, w.stream>>>(
                            d_bzs_meta, w.argmax_ids, d_spec_accept, d_spec_params,
                            w.df_ids, d_bzs_out, /*compute_greedy_accept=*/false, zs_cal_out);
                    }
                };

                // Look up or allocate a keyed BatchZsGraphEntry (prevents any key collision across B/M/k/vr/mode).
                BatchZsGraphEntry* entry = nullptr;
                for (int i = 0; i < kBatchZsGraphCap; ++i) {
                    auto& e = graph_batch_full_zs[i];
                    if (e.state != 0 &&
                        e.B_df == B_df && e.offer_k == zs_offer_k && e.M == M &&
                        e.verify_rows == zs_vr &&
                        e.n_groups_exec == zs_n_groups_exec && e.max_group_len == zs_grp_sz &&
                        e.uni_topk == zs_uni_topk && e.use_allrows == zs_use_allrows &&
                        e.all_greedy == zs_all_greedy && e.any_stoch == zs_any_stoch &&
                        e.precomputed_top64 == zs_precomp_top64 &&
                        e.use_adapt == zs_use_adapt && e.use_cal == zs_use_cal) {
                        entry = &e;
                        break;
                    }
                }
                if (!entry) {
                    for (int i = 0; i < kBatchZsGraphCap; ++i) {
                        if (graph_batch_full_zs[i].state == 0) {
                            entry = &graph_batch_full_zs[i];
                            break;
                        }
                    }
                    if (!entry) {
                        // Evict least-recently-used entry if all 16 shapes are populated.
                        int victim = 0;
                        for (int i = 1; i < kBatchZsGraphCap; ++i) {
                            if (graph_batch_full_zs[i].last_used < graph_batch_full_zs[victim].last_used) {
                                victim = i;
                            }
                        }
                        if (graph_batch_full_zs[victim].exec) {
                            cudaGraphExecDestroy(graph_batch_full_zs[victim].exec);
                        }
                        graph_batch_full_zs[victim] = BatchZsGraphEntry{};
                        entry = &graph_batch_full_zs[victim];
                    }
                    entry->B_df = B_df;
                    entry->offer_k = zs_offer_k;
                    entry->M = M;
                    entry->verify_rows = zs_vr;
                    entry->n_groups_exec = zs_n_groups_exec;
                    entry->max_group_len = zs_grp_sz;
                    entry->uni_topk = zs_uni_topk;
                    entry->use_allrows = zs_use_allrows;
                    entry->all_greedy = zs_all_greedy;
                    entry->any_stoch = zs_any_stoch;
                    entry->precomputed_top64 = zs_precomp_top64;
                    entry->use_adapt = zs_use_adapt;
                    entry->use_cal = zs_use_cal;
                }
                entry->last_used = ++batch_zs_graph_use_seq;
                if (!run_or_capture_graph(0, w.stream, entry->exec, entry->state, run_zs_body, nullptr, /*warmup_first=*/true)) {
                    run_zs_body();
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;

                // 1 D2H copy (~1.5 KiB) + 1 single wait (fused k_small_copy_4 + MappedWait on WDDM) for the ENTIRE step!
                if (can_small_copy() && h_bzs_out.dev_ptr()) {
                    small_copy_sync(
                        w.stream,
                        kernels::SmallCopyOp{h_bzs_out.dev_ptr(), d_bzs_out,
                                             static_cast<uint32_t>(sizeof(kernels::BatchZeroSyncOut))},
                        {}, {}, {}, 1);
                } else {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_bzs_out.get(), d_bzs_out, sizeof(kernels::BatchZeroSyncOut),
                        cudaMemcpyDeviceToHost, w.stream));
                    wait_stream_fast(w.stream);
                }

                const auto* out = h_bzs_out.get();
                for (int b = 0; b < B_df; ++b) {
                    auto& pl = run_plans[static_cast<size_t>(b)];
                    if (zs_use_adapt) {
                        const int max_v_b = pl.V;
                        pl.V = std::clamp(out->slot_v[b], 1, max_v_b);
                        pl.row0 = std::clamp(out->slot_row0[b], 0, zs_vr - pl.V);
                    }
                    const int df_base = b * (zs_offer_k + 1);
                    pl.toks.resize(static_cast<size_t>(pl.V));
                    for (int v = 0; v < pl.V; ++v) {
                        pl.toks[static_cast<size_t>(v)] = out->df_ids[df_base + v];
                    }
                }
                std::memcpy(h_batch_tokens.get(), out->tokens, static_cast<size_t>(cur_r) * sizeof(int32_t));
                std::memcpy(h_spec_accept.get(), out->accept, static_cast<size_t>(cur_r) * sizeof(int32_t));
                if (zs_use_cal) {
                    batch_cal_ready = true;
                    batch_cal_ptr = out->cal_acc;
                }
                used_dflash = true;
                batch_df_stochastic = zs_any_stoch;
                T_exec = zs_vr;
                t1 = t0;
                t2 = prof ? now_sec() : 0.0;
                zs_executed = true;
            }
        }

        if (!zs_executed) {
        if (!all_strong_suffix && !df_slots.empty()) {
            const int B_df = static_cast<int>(df_slots.size());
            const int propose_k = (df_adapt && B_df >= 2)
                                      ? std::min({std::max(offer_k, df_adapt_k), 32 / B_df, model.df_cfg.block_size - 1})
                                      : offer_k;
            std::vector<int32_t> df_out;
            std::vector<float> df_conf;
            std::vector<float> inv_temps;
            if (df_adapt && B_df >= 2) {
                inv_temps.reserve(static_cast<size_t>(B_df));
                for (int s : df_slots) {
                    const float t = batch_slots_state[static_cast<size_t>(s)].opts.temperature;
                    inv_temps.push_back((t > 0.0f) ? (1.0f / std::max(1e-5f, t)) : 1.0f);
                }
            }
            if (draft_propose_batched(df_slots, df_pos_vec, df_anchors, propose_k, df_out,
                                      (df_adapt && B_df >= 2) ? &df_conf : nullptr,
                                      (df_adapt && B_df >= 2) ? &inv_temps : nullptr,
                                      &batch_df_stochastic)) {
                used_dflash = true;
                if (df_adapt && B_df >= 2 && static_cast<int>(df_conf.size()) == B_df * propose_k) {
                    // Optimal greedy knapsack allocation of (max_t - fixed_rows) verification slots across active DFlash slots!
                    int used_rows = 0;
                    std::vector<int> df_plan_idx;
                    df_plan_idx.reserve(static_cast<size_t>(B_df));
                    for (int pi = 0; pi < static_cast<int>(plans.size()); ++pi) {
                        const auto& pl = plans[static_cast<size_t>(pi)];
                        if (!pl.from_suffix && pl.cap_v >= 2 && pl.df_ready) {
                            df_plan_idx.push_back(pi);
                            used_rows += 1;  // anchor row
                        } else {
                            used_rows += pl.V;
                        }
                    }
                    std::vector<std::vector<float>> cum_p(static_cast<size_t>(B_df), std::vector<float>(static_cast<size_t>(propose_k), 0.0f));
                    for (int b = 0; b < B_df; ++b) {
                        float acc_p = 1.0f;
                        for (int d = 0; d < propose_k; ++d) {
                            acc_p *= df_conf[static_cast<size_t>(b * propose_k + d)];
                            cum_p[static_cast<size_t>(b)][static_cast<size_t>(d)] = acc_p;
                        }
                    }
                    std::vector<int> assigned(static_cast<size_t>(B_df), 0);
                    int budget = std::max(0, max_t - used_rows);
                    while (budget > 0) {
                        int best_b = -1;
                        int best_d = 99;
                        float best_p = -1.0f;
                        for (int b = 0; b < B_df; ++b) {
                            const auto& pl = plans[static_cast<size_t>(df_plan_idx[static_cast<size_t>(b)])];
                            const int cur = assigned[static_cast<size_t>(b)];
                            const int rem_cap = std::min({propose_k, pl.rem_cap_v - 1, model.df_cfg.block_size - 1});
                            if (cur < rem_cap) {
                                const float p = cum_p[static_cast<size_t>(b)][static_cast<size_t>(cur)];
                                if (df_min_p > 0.0f && p <= df_min_p) continue;
                                // Strict lexicographic (P desc, d asc, b asc) ensures 0-KLD unbiasedness even on h==1.0 ties!
                                const bool better = (best_b < 0) || (p > best_p) ||
                                                    (p == best_p && (cur < best_d || (cur == best_d && b < best_b)));
                                if (better) {
                                    best_p = p;
                                    best_d = cur;
                                    best_b = b;
                                }
                            }
                        }
                        if (best_b < 0) break;
                        assigned[static_cast<size_t>(best_b)] += 1;
                        --budget;
                    }
                    for (int b = 0; b < B_df; ++b) {
                        auto& pl = plans[static_cast<size_t>(df_plan_idx[static_cast<size_t>(b)])];
                        const int base = b * (propose_k + 1);
                        const int nd = assigned[static_cast<size_t>(b)];
                        pl.toks.resize(1);
                        for (int d = 0; d < nd; ++d) {
                            pl.toks.push_back(df_out[static_cast<size_t>(base + 1 + d)]);
                        }
                        pl.V = 1 + nd;
                        pl.df_cand_base = batch_df_stochastic ? (b * propose_k) : -1;
                    }
                } else {
                    int df_i = 0;
                    for (auto& pl : plans) {
                        if (!pl.from_suffix && pl.cap_v >= 2 && pl.df_ready) {
                            const int base = df_i * (propose_k + 1);
                            const int nd = std::min(propose_k, pl.cap_v - 1);
                            pl.toks.resize(1);
                            for (int d = 0; d < nd; ++d) {
                                pl.toks.push_back(df_out[static_cast<size_t>(base + 1 + d)]);
                            }
                            pl.V = 1 + nd;
                            pl.df_cand_base = batch_df_stochastic ? (df_i * propose_k) : -1;
                            ++df_i;
                        }
                    }
                }
            }
        }
        t1 = prof ? now_sec() : 0.0;

        // Stage target verify rows + grouped WMMA attention metadata.
        auto& w = ws[0];
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();

        bool all_greedy_no_pen = true;
        int T_tot = 0;
        int n_groups = 0;

        int max_pl_v_d = 0;
        for (const auto& pl : plans) max_pl_v_d = std::max(max_pl_v_d, pl.V);
        const bool use_w16_d = attn_split_w16 && w.has_wmma && paged_wmma_split_mode >= 2 &&
                               plans.size() <= 2 && max_pl_v_d >= 5 && max_pl_v_d <= 16;
        const int grp_sz_d = use_w16_d ? 16 : 4;

        for (auto& pl : plans) {
            auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            std::string perr;
            if (!prepare_slot_pages(pl.slot, st.pos, pl.V, perr)) {
                if (pl.V > 1) {
                    pl.V = 1;
                    pl.toks.resize(1);
                    pl.tentative_cursor = -1;
                }
                if (!prepare_slot_pages(pl.slot, st.pos, 1, perr)) {
                    BatchSlotStep step;
                    step.slot = pl.slot;
                    step.token_id = cfg.eos_id;
                    step.finished = true;
                    step.finish_reason = "length";
                    step.generated = st.generated;
                    step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                    out_steps.push_back(std::move(step));
                    batch_cancel_impl(pl.slot);
                    continue;
                }
            }
            pl.row0 = T_tot;
            for (int v = 0; v < pl.V; ++v) {
                const int r = T_tot + v;
                h_slot_ids.get()[r] = pl.slot;
                h_slot_pos.get()[r] = st.pos + v;
                if (gpu_emb) {
                    h_tok_ids.get()[r] = pl.toks[static_cast<size_t>(v)];
                } else {
                    model.dequant_embeddings_to_f32(&pl.toks[static_cast<size_t>(v)], 1,
                                                    h_emb.get() + static_cast<size_t>(r) * static_cast<size_t>(H));
                }
            }
            for (int v0 = 0; v0 < pl.V; v0 += grp_sz_d) {
                const int glen = std::min(grp_sz_d, pl.V - v0);
                h_group_slots.get()[n_groups] = pl.slot;
                h_group_pos0.get()[n_groups]  = st.pos + v0;
                h_group_row0.get()[n_groups]  = T_tot + v0;
                h_group_len.get()[n_groups]   = glen;
                ++n_groups;
            }
            T_tot += pl.V;
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
            run_plans.push_back(std::move(pl));
        }
        if (run_plans.empty()) return !out_steps.empty();

        const bool use_graph16 = (T_tot <= 16 && n_groups <= 12 && !prof_ops_active);
        T_exec = use_graph16 ? 16 : T_tot;
        const int ng_bucket_d = use_w16_d
                                    ? ((n_groups <= 1) ? 3 : 4)
                                    : ((n_groups <= 4) ? 0 : (n_groups <= 8) ? 1 : 2);
        const int n_groups_exec = use_graph16
                                      ? (use_w16_d ? ((n_groups <= 1) ? 1 : 2) : ((ng_bucket_d + 1) * 4))
                                      : n_groups;
        for (int r = T_tot; r < T_exec; ++r) {
            h_slot_ids.get()[r] = -1;
            h_slot_pos.get()[r] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[r] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(r) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        for (int r = T_tot; r < T_exec && n_groups < n_groups_exec; r += grp_sz_d) {
            const int glen = std::min(grp_sz_d, T_exec - r);
            h_group_slots.get()[n_groups] = -1;
            h_group_pos0.get()[n_groups]  = -1;
            h_group_row0.get()[n_groups]  = r;
            h_group_len.get()[n_groups]   = glen;
            ++n_groups;
        }
        while (n_groups < n_groups_exec) {
            h_group_slots.get()[n_groups] = -1;
            h_group_pos0.get()[n_groups]  = -1;
            h_group_row0.get()[n_groups]  = 0;
            h_group_len.get()[n_groups]   = 0;
            ++n_groups;
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (can_small_copy() && h_slot_ids.dev_ptr() && h_slot_pos.dev_ptr() &&
            h_group_slots.dev_ptr() && h_group_pos0.dev_ptr() &&
            h_group_row0.dev_ptr() && h_group_len.dev_ptr() &&
            (!gpu_emb || h_tok_ids.dev_ptr())) {
            const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_exec) * sizeof(int32_t));
            const uint32_t gb = static_cast<uint32_t>(static_cast<size_t>(n_groups_exec) * sizeof(int32_t));
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_slot_ids, h_slot_ids.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_slot_pos, h_slot_pos.dev_ptr(), tb},
                kernels::SmallCopyOp{w.d_group_slots, h_group_slots.dev_ptr(), gb},
                kernels::SmallCopyOp{w.d_group_pos0, h_group_pos0.dev_ptr(), gb},
                4);
            small_copy_h2d_async(
                w.stream,
                kernels::SmallCopyOp{w.d_group_row0, h_group_row0.dev_ptr(), gb},
                kernels::SmallCopyOp{w.d_group_len, h_group_len.dev_ptr(), gb},
                gpu_emb ? kernels::SmallCopyOp{w.d_tok_ids, h_tok_ids.dev_ptr(), tb} : kernels::SmallCopyOp{},
                {}, gpu_emb ? 3 : 2);
            if (gpu_emb) {
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, h_emb.get(), static_cast<size_t>(T_exec) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_slots, h_group_slots.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_pos0, h_group_pos0.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_row0, h_group_row0.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_group_len, h_group_len.get(), static_cast<size_t>(n_groups_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            if (gpu_emb) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(T_exec) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    w.res, h_emb.get(), static_cast<size_t>(T_exec) * static_cast<size_t>(H) * sizeof(float),
                    cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        }

        std::vector<int> run_slots_df;
        run_slots_df.reserve(run_plans.size());
        for (const auto& pl : run_plans) run_slots_df.push_back(pl.slot);
        const bool use_allrows = should_use_allrows_attn(run_slots_df);
        const int gslot = ng_bucket_d * 4 + (use_allrows ? 3 : 2);

        bool can_unscaled_d = !all_greedy_no_pen && verify_split_top64 && ws[model.num_gpus - 1].topk_part != nullptr &&
                              T_tot <= kMaxSoloVerify;
        int pre_uni_topk_d = -1;
        for (const auto& pl : run_plans) {
            if (!can_unscaled_d) break;
            const auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            if (st.opts.penalties_active()) { can_unscaled_d = false; break; }
            if (st.opts.temperature > 0.0f) {
                if (st.opts.top_k <= 0 || st.opts.top_k > 64 || st.opts.top_k >= cfg.vocab_size) { can_unscaled_d = false; break; }
                if (pre_uni_topk_d < 0) pre_uni_topk_d = st.opts.top_k;
                else if (pre_uni_topk_d != st.opts.top_k) { can_unscaled_d = false; break; }
            }
        }
        if (pre_uni_topk_d <= 0) can_unscaled_d = false;

        // Capture hidden-state taps inside the target verify pass so DFlash-2 stays 100% synced!
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax
                                               : (can_unscaled_d ? LogitMode::AllRawUnscaled : LogitMode::AllRaw);
        auto run_body = [&]() {
            if (gpu_emb) {
                kernels::launch_gather_embed_f32(
                    d_emb_table, model.tok_embd.qtype, w.d_tok_ids, w.res,
                    T_exec, H, cfg.vocab_size, w.stream, /*rms_norm=*/true, cfg.rms_eps);
            }
            forward_paged_body(T_exec, w.d_slot_ids, w.d_slot_pos, lm, /*capture_taps=*/true,
                               /*is_batched_decode=*/true, /*n_attn_groups=*/n_groups_exec,
                               /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                               /*prefer_allrows_attn=*/use_allrows, /*use_solo_argmax=*/false,
                               /*max_attn_group_len=*/grp_sz_d);
        };
        if (use_graph16) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_spec_greedy[gslot]
                                                        : (can_unscaled_d ? graph_batch_spec_raw_unsc[gslot] : graph_batch_spec_raw[gslot]);
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_spec_greedy_state[gslot]
                                                 : (can_unscaled_d ? graph_batch_spec_raw_unsc_state[gslot] : graph_batch_spec_raw_state[gslot]);
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/true)) {
                run_body();
            }
        } else {
            run_body();
        }

        // Verify all T_tot rows with zero logit D2H!
        if (all_greedy_no_pen) {
            if (can_small_copy() && h_batch_tokens.dev_ptr()) {
                small_copy_sync(
                    w.stream,
                    kernels::SmallCopyOp{h_batch_tokens.dev_ptr(), w.d_batch_argmax,
                                         static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(int32_t))},
                    {}, {}, {}, 1);
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), w.d_batch_argmax,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, w.stream));
                wait_stream_fast(w.stream);
            }
            for (const auto& pl : run_plans) {
                for (int v = 0; v < pl.V; ++v) {
                    const int r = pl.row0 + v;
                    h_spec_accept.get()[r] = (v < pl.V - 1 &&
                                              h_batch_tokens.get()[r] == pl.toks[static_cast<size_t>(v + 1)])
                                                 ? 1 : 0;
                }
            }
        } else {
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            for (const auto& pl : run_plans) {
                auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(pl.row0, pl.V, st.pen_hist, pl.toks.data(), st.opts);
                }
                for (int v = 0; v < pl.V; ++v) {
                    auto& p = h_spec_params.get()[pl.row0 + v];
                    p.inv_temp = (st.opts.temperature > 0.0f)
                                     ? (1.0f / std::max(1e-5f, st.opts.temperature))
                                     : 0.0f;
                    p.top_p = st.opts.top_p;
                    p.min_p = st.opts.min_p;
                    p.top_k = st.opts.top_k;
                    p.draft_tok = (v < pl.V - 1) ? pl.toks[static_cast<size_t>(v + 1)] : -1;
                    p.seed = (st.opts.temperature > 0.0f) ? st.rng() : 0ULL;
                    p.cand_row = (v < pl.V - 1 && pl.df_cand_base >= 0 && st.opts.temperature > 0.0f)
                                     ? (pl.df_cand_base + v)
                                     : -1;
                }
            }
            if (can_small_copy() && h_spec_params.dev_ptr()) {
                small_copy_h2d_async(
                    tw.stream,
                    kernels::SmallCopyOp{d_spec_params, h_spec_params.dev_ptr(),
                                         static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(kernels::BatchSpecVerifyParam))},
                    {}, {}, {}, 1);
            } else {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    d_spec_params, h_spec_params.get(),
                    static_cast<size_t>(T_tot) * sizeof(kernels::BatchSpecVerifyParam),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            const kernels::DraftCand* b_cands = batch_df_stochastic ? tw.df_cands : nullptr;
            const float* b_candq = batch_df_stochastic ? tw.df_cand_q : nullptr;
            int uni_topk = -1;
            bool can_split_d = verify_split_top64 && tw.topk_part != nullptr && T_tot <= kMaxSoloVerify;
            for (int r = 0; r < T_tot && can_split_d; ++r) {
                const auto& pr = h_spec_params.get()[r];
                if (pr.inv_temp > 0.0f) {
                    if (pr.top_k <= 0 || pr.top_k > 64 || pr.top_k >= cfg.vocab_size) { can_split_d = false; break; }
                    if (uni_topk < 0) uni_topk = pr.top_k;
                    else if (uni_topk != pr.top_k) { can_split_d = false; break; }
                }
            }
            if (can_split_d && uni_topk > 0) {
                const bool want_bcal = dflash_online_cal && batch_df_stochastic &&
                                       tw.df_cand_scores != nullptr && tw.d_cal_acc != nullptr &&
                                       h_cal_acc.get() != nullptr && T_tot <= kMaxSoloVerify;
                const float* b_candsc = want_bcal ? tw.df_cand_scores : nullptr;
                float* b_cal_out = want_bcal ? tw.d_cal_acc : nullptr;
                const bool precomputed_top64_d = can_unscaled_d && can_use_fused_lm_top64(tw, T_exec);
                if (precomputed_top64_d) {
                    kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                        tw.topk_part, d_spec_params, tw.argmax_ids, d_spec_accept,
                        cfg.vocab_size, ++gpu_sample_step, uni_topk, /*splits=*/1, b_cands, b_candq,
                        nullptr, b_candsc, b_cal_out);
                } else {
                    constexpr int kSplits = 8;
                    const float l_scale = can_unscaled_d ? cfg.logit_scale : 1.0f;
                    const float l_cap   = can_unscaled_d ? cfg.logit_softcap : 0.0f;
                    kernels::k_top64_s1<<<dim3(kSplits, static_cast<unsigned>(T_tot)), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, cfg.vocab_size, uni_topk, kSplits, l_scale, l_cap);
                    kernels::k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                        tw.topk_part, d_spec_params, tw.argmax_ids, d_spec_accept,
                        cfg.vocab_size, ++gpu_sample_step, uni_topk, kSplits, b_cands, b_candq,
                        nullptr, b_candsc, b_cal_out);
                }
                if (want_bcal) {
                    batch_cal_ready = true;
                    batch_cal_ptr = h_cal_acc.get();
                }
            } else {
                if (can_unscaled_d) {
                    const int total = T_tot * cfg.vocab_size;
                    kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, tw.stream>>>(
                        tw.logits, total, cfg.logit_scale, cfg.logit_softcap);
                }
                kernels::k_verify_batch_spec_gpu<<<static_cast<unsigned>(T_tot), 256, 0, tw.stream>>>(
                    tw.logits, d_spec_params, tw.argmax_ids, d_spec_accept,
                    cfg.vocab_size, ++gpu_sample_step, b_cands, b_candq);
            }
            if (can_small_copy() && h_batch_tokens.dev_ptr() && h_spec_accept.dev_ptr() &&
                (!batch_cal_ready || h_cal_acc.dev_ptr())) {
                const uint32_t tb = static_cast<uint32_t>(static_cast<size_t>(T_tot) * sizeof(int32_t));
                const uint32_t cb = batch_cal_ready
                    ? static_cast<uint32_t>(static_cast<size_t>(T_tot) * kernels::kOnlineCalN * sizeof(float))
                    : 0u;
                small_copy_sync(
                    tw.stream,
                    kernels::SmallCopyOp{h_batch_tokens.dev_ptr(), tw.argmax_ids, tb},
                    kernels::SmallCopyOp{h_spec_accept.dev_ptr(), d_spec_accept, tb},
                    batch_cal_ready ? kernels::SmallCopyOp{h_cal_acc.dev_ptr(), tw.d_cal_acc, cb} : kernels::SmallCopyOp{},
                    {}, batch_cal_ready ? 3 : 2);
            } else {
                if (batch_cal_ready) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        h_cal_acc.get(), tw.d_cal_acc,
                        static_cast<size_t>(T_tot) * kernels::kOnlineCalN * sizeof(float),
                        cudaMemcpyDeviceToHost, tw.stream));
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), tw.argmax_ids,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_spec_accept.get(), d_spec_accept,
                    static_cast<size_t>(T_tot) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
                wait_stream_fast(tw.stream);
            }
        }
        t2 = prof ? now_sec() : 0.0;
        } // end if (!zs_executed)

        // Collect committed tap rows across active slots and ingest them into each slot's DFlash-2 KV ring!
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);
        ++batch_spec_rounds;
        if (used_dflash) ++batch_spec_dflash_rounds;
        else ++batch_spec_suffix_rounds;

        int32_t tap_src[64], tap_slots[64], tap_pos[64];
        int tap_count = 0;

        std::vector<int32_t> slot_emitted;
        slot_emitted.reserve(32);
        for (const auto& pl : run_plans) {
            auto& st = batch_slots_state[static_cast<size_t>(pl.slot)];
            int accepted = 0;
            while (accepted < pl.V - 1 && h_spec_accept.get()[pl.row0 + accepted] != 0) {
                ++accepted;
            }
            if (used_dflash && batch_cal_ready && batch_cal_ptr != nullptr &&
                pl.df_cand_base >= 0 && st.opts.temperature > 0.0f) {
                // Strictly causal: observe ONLY pre-rejection rows [0 .. min(accepted, pl.V-2)] AFTER round finishes!
                st.online_cal.observe_rows(
                    batch_cal_ptr + static_cast<size_t>(pl.row0) * kernels::kOnlineCalN,
                    std::min(accepted + 1, pl.V - 1));
            }
            const int commit_n = accepted + 1;
            const int old_pos = st.pos;
            const int64_t evicted = static_cast<int64_t>(old_pos + pl.V) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;

            batch_spec_offered += static_cast<uint64_t>(pl.V - 1);
            batch_spec_accepted += static_cast<uint64_t>(accepted);

            slot_emitted.clear();
            bool finished_slot = false;
            int emitted_n = 0;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t tok = (i < accepted)
                                        ? pl.toks[static_cast<size_t>(i + 1)]
                                        : h_batch_tokens.get()[pl.row0 + accepted];
                st.pos += 1;
                st.generated += 1;
                st.last_token = tok;
                st.all_tokens.push_back(tok);
                slot_emitted.push_back(tok);
                ++emitted_n;
                if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

                const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
                const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

                BatchSlotStep step;
                step.slot = pl.slot;
                step.token_id = tok;
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                if (hit_eos || hit_len) {
                    step.finished = true;
                    step.finish_reason = hit_eos ? "stop" : "length";
                    publish_and_retain_slot(pl.slot, /*sync_if_dropped=*/false);
                    finished_slot = true;
                }
                out_steps.push_back(std::move(step));
                if (finished_slot) break;
            }
            batch_spec_emitted += static_cast<uint64_t>(emitted_n);
            if ((!finished_slot || st.retained) && st.df_ready) {
                for (int i = 0; i < emitted_n && tap_count < 64; ++i) {
                    tap_src[tap_count] = pl.row0 + i;
                    tap_slots[tap_count] = pl.slot;
                    tap_pos[tap_count] = st.df_pos + i;
                    ++tap_count;
                }
                st.df_pos += emitted_n;
                if (draft_kv_ring_cap > 0) {
                    const int64_t ev_df = static_cast<int64_t>(st.df_pos) - draft_kv_ring_cap;
                    if (ev_df > st.df_oldest) st.df_oldest = ev_df;
                }
            }
            if (!finished_slot && use_suffix && st.suffix_ready && !slot_emitted.empty()) {
                const int next_cur = (pl.from_suffix && accepted >= 1 && pl.tentative_cursor >= 0)
                                         ? (pl.tentative_cursor + static_cast<int>(slot_emitted.size()))
                                         : -1;
                st.suffix.commit(static_cast<int>(slot_emitted.size()), slot_emitted.data(), next_cur);
            }
        }

        if (tap_count > 0) {
            ingest_draft_taps_batched(T_exec, tap_src, tap_slots, tap_pos, tap_count);
            if (prof) {
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[model.draft_device].stream));
            }
        }
        if (prof) {
            const double t3 = now_sec();
            batch_prof_draft_s += (t1 - t0);
            batch_prof_target_s += (t2 - t1);
            batch_prof_taps_s += (t3 - t2);
        }
        return true;
    }


    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = 0.0;
        out_decode_s = 0.0;
        out_agg_tok_s = 0.0;
        out_p95_step_ms = 0.0;

        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        // Clear any leftover active slots.
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }

        out_generations.resize(static_cast<size_t>(C));
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer] run_batch_benchmark admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_times_ms;
        step_times_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const uint64_t spec_rounds0 = batch_spec_rounds;
        const uint64_t spec_emitted0 = batch_spec_emitted;
        const uint64_t spec_off0 = batch_spec_offered;
        const uint64_t spec_acc0 = batch_spec_accepted;
        const uint64_t spec_df0 = batch_spec_dflash_rounds;
        const uint64_t spec_sf0 = batch_spec_suffix_rounds;
        const double prof_d0 = batch_prof_draft_s;
        const double prof_t0 = batch_prof_target_s;
        const double prof_p0 = batch_prof_taps_s;
        const double t_dec0 = now_sec();
        if (prof_ops && model.num_gpus == 1) {
            for (auto& s : op_stats) s = {};
            for (auto& s : qtype_stats) s = {};
            prof_op_t_filter = (prof_op_t_override != 0) ? prof_op_t_override : -1;
            prof_ops_active = true;
        }
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            const double ts1 = now_sec();
            step_times_ms.push_back((ts1 - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        const bool did_batch_prof_ops = prof_ops_active;
        prof_ops_active = false;
        out_decode_s = now_sec() - t_dec0;
        if (did_batch_prof_ops && !step_times_ms.empty()) {
            const double r = static_cast<double>(step_times_ms.size());
            static const char* kCatNames[12] = {
                "qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head",
                "misc", "df_body", "df_lm", "df_sel", "pf_deq", "pf_gemm"};
            double sum_ms = 0.0;
            std::fprintf(stderr, "[PROF_OPS_BATCH] C=%d steps=%.0f T_filter=%d\n", C, r, prof_op_t_filter);
            for (int i = 0; i < 12; ++i) {
                const auto& s = op_stats[i];
                if (s.calls == 0) continue;
                const double ms_r = s.ms / r;
                const double gb_r = s.bytes / (r * 1e9);
                const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
                if (i < 10) sum_ms += ms_r;
                std::fprintf(stderr, "[PROF_OPS_BATCH]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                             kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
            }
            std::fprintf(stderr, "[PROF_OPS_BATCH]   total_accounted=%.3f ms/r\n", sum_ms);
            for (int qt = 0; qt < 64; ++qt) {
                const auto& s = qtype_stats[qt];
                if (s.calls == 0) continue;
                const double ms_r = s.ms / r;
                const double gb_r = s.bytes / (r * 1e9);
                const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
                std::fprintf(stderr, "[PROF_OPS_BATCH]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                             qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
            }
        }
        const uint64_t d_spec_r = batch_spec_rounds - spec_rounds0;
        if (d_spec_r > 0) {
            const uint64_t d_em = batch_spec_emitted - spec_emitted0;
            const uint64_t d_off = batch_spec_offered - spec_off0;
            const uint64_t d_acc = batch_spec_accepted - spec_acc0;
            const uint64_t d_df = batch_spec_dflash_rounds - spec_df0;
            const uint64_t d_sf = batch_spec_suffix_rounds - spec_sf0;
            std::fprintf(stderr,
                         "[glimmer] batch_spec: rounds=%llu(df=%llu,suf=%llu) offered=%llu accepted=%llu (%.1f%%, %.2f tok/slot/spec_round)\n",
                         static_cast<unsigned long long>(d_spec_r),
                         static_cast<unsigned long long>(d_df),
                         static_cast<unsigned long long>(d_sf),
                         static_cast<unsigned long long>(d_off),
                         static_cast<unsigned long long>(d_acc),
                         d_off > 0 ? (100.0 * static_cast<double>(d_acc) / static_cast<double>(d_off)) : 0.0,
                         (C > 0 && d_spec_r > 0) ? (static_cast<double>(d_em) / (static_cast<double>(C) * static_cast<double>(d_spec_r))) : 0.0);
            if (prof_rounds) {
                std::fprintf(stderr,
                             "[glimmer] batch_spec_profile: avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                             1000.0 * (batch_prof_draft_s - prof_d0) / static_cast<double>(d_spec_r),
                             1000.0 * (batch_prof_target_s - prof_t0) / static_cast<double>(d_spec_r),
                             1000.0 * (batch_prof_taps_s - prof_p0) / static_cast<double>(d_spec_r));
            }
        }
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0)
                            ? (static_cast<double>(decode_toks) / out_decode_s)
                            : 0.0;
        if (!step_times_ms.empty()) {
            std::sort(step_times_ms.begin(), step_times_ms.end());
            const size_t idx = std::min(step_times_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_times_ms.size()))) - 1);
            out_p95_step_ms = step_times_ms[idx];
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }

};

// ============================================================================
// Public GlimmerEngine API Definitions
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
}

int GlimmerEngine::match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                       const std::function<int(int)>& clamp_fn) const {
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted && reuse_prefix, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && reuse_prefix && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->can_restore_swa_checkpoint(raw)) {
            matched = raw;
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    return matched;
}

int GlimmerEngine::prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                         const std::function<int(int)>& clamp_fn) {
    if (!reuse_prefix) return 0;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
            matched = raw;
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[0] < need_pages) return 0;
    }
    return matched;
}

bool GlimmerEngine::prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                                  std::vector<uint16_t>* out_bf16, std::string& err,
                                  const std::function<bool()>& should_cancel) {
    out_hash = 0;
    out_tokens = 0;
    if (out_bf16) out_bf16->clear();
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::vector<uint8_t> file_bytes;
    if (!read_file_bytes(image_path, file_bytes, err)) return false;
    const uint64_t raw_hash = hash_image_bytes(file_bytes.data(), file_bytes.size());
    const uint64_t cfg_hash = mix_vision_config_hash(
        raw_hash, impl_->vision->image_size(), impl_->vision->patch_size(),
        impl_->vision->merge_size(), impl_->vision->proj_dim());
    const int dim = impl_->vision->proj_dim();
    const int dh0 = impl_->image_cache.disk_hits;
    if (const auto* hit = impl_->image_cache.get(raw_hash)) {
        if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
            hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
            const bool from_disk = (impl_->image_cache.disk_hits > dh0);
            std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                         from_disk ? "disk" : "ram",
                         static_cast<unsigned long long>(raw_hash), hit->tokens);
            out_hash = cfg_hash;
            out_tokens = hit->tokens;
            if (out_bf16) *out_bf16 = hit->bf16;
            return true;
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_bytes(file_bytes.data(), file_bytes.size(), res, err, should_cancel)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (res.n_tokens <= 0 || res.emb.size() != static_cast<size_t>(res.n_tokens) * static_cast<size_t>(res.proj_dim)) {
        err = "vision encoder produced empty embeddings";
        return false;
    }
    std::vector<uint16_t> bf16 = pack_f32_to_bf16_rne(res.emb);
    impl_->image_cache.put(raw_hash, bf16, res.n_tokens, true);
    out_hash = cfg_hash;
    out_tokens = res.n_tokens;
    if (out_bf16) *out_bf16 = std::move(bf16);
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (const char* ce = validate_explicit_continuation(
            pos0, pos0, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    uint64_t hash = 0;
    std::vector<uint16_t> bf16;
    if (!prepare_image(image_path, hash, out_tokens, &bf16, err, should_cancel)) return false;
    std::vector<float> emb = unpack_bf16_to_f32(bf16);
    ingest_embeddings(emb.data(), out_tokens, pos0, on_chunk);
    return true;
}

bool GlimmerEngine::inspect_image_for_cache(const std::string& image_path, uint64_t& out_hash,
                                            int& out_tokens, std::string& err) const {
    out_hash = 0;
    out_tokens = 0;
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    if (!nc_file_hash(image_path, out_hash)) {
        err = "failed to read image: " + image_path;
        return false;
    }
    auto it = impl_->image_cache.map.find(out_hash);
    if (it != impl_->image_cache.map.end() && it->second.tokens > 0) {
        out_tokens = it->second.tokens;
        return true;
    }
    return impl_->vision->predict_image_tokens(image_path, out_tokens, err);
}

int32_t GlimmerEngine::image_token_cache_id(uint64_t hash, int token_idx) const {
    return static_cast<int32_t>(nc_image_id(hash, token_idx, impl_->model.cfg.vocab_size));
}

int GlimmerEngine::prepare_multimodal_prefix(const std::vector<int32_t>& cache_ids,
                                             int max_tokens_hint, bool reuse_prefix,
                                             bool& out_use_dflash) {
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo multimodal prefix reuse while batch slots are active");
    }
    out_use_dflash = impl_->model.df_cfg.enabled;
    const int n_total = static_cast<int>(cache_ids.size());
    int reused = 0;
    if (reuse_prefix && n_total >= 2) {
        if (impl_->paged_batch_active) {
            reused = impl_->solo_paged_reuse_prefix(cache_ids, out_use_dflash);
        } else if (!impl_->kv_corrupted && !impl_->cached_prompt.empty()) {
            const int lim = std::min(n_total - 1, static_cast<int>(impl_->cached_prompt.size()));
            while (reused < lim &&
                   impl_->cached_prompt[static_cast<size_t>(reused)] == cache_ids[static_cast<size_t>(reused)]) {
                ++reused;
            }
            if (reused > 0 && impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0) {
                const int64_t earliest_target = std::max<int64_t>(
                    0, static_cast<int64_t>(reused) + 1 - impl_->target_sw_win);
                if (earliest_target < impl_->target_swa_oldest) reused = 0;
            }
            if (reused > 0 && out_use_dflash) {
                const int64_t earliest_df = (impl_->draft_sw_win > 0)
                    ? std::max<int64_t>(0, static_cast<int64_t>(n_total) + impl_->model.df_cfg.block_size - impl_->draft_sw_win)
                    : 0;
                const int64_t df_floor = std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
                if (earliest_df < df_floor) {
                    if (reused >= 2048) {
                        out_use_dflash = false;
                    } else {
                        reused = 0;
                    }
                }
            }
        }
    }

    impl_->cached_prompt.clear();
    if (reused == 0) {
        if (impl_->paged_batch_active) {
            impl_->release_solo_paged_slot0();
        }
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
        impl_->kv_corrupted = false;
    } else {
        impl_->kv_valid_end = reused;
        impl_->kv_corrupted = false;
        std::fprintf(stderr, "[glimmer] multimodal prefix reuse: reused=%d/%d tokens (%.1f%%, dflash=%d)\n",
                     reused, n_total, 100.0 * static_cast<double>(reused) / static_cast<double>(n_total),
                     out_use_dflash ? 1 : 0);
    }
    const int need_toks = n_total + std::max(0, max_tokens_hint) +
                          (out_use_dflash ? impl_->model.df_cfg.block_size : 0);
    impl_->ensure_kv_mapped(need_toks);
    return reused;
}

void GlimmerEngine::prefill_tokens_mm(const int32_t* token_ids, int T, int pos0,
                                      int total_prompt_tokens, bool use_dflash,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens_mm pos0 must be >= 0");
    if (pos0 > 0) {
        if (impl_->kv_corrupted) {
            throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
        }
        if (pos0 > impl_->kv_valid_end) {
            throw std::runtime_error("prefill_tokens_mm pos0 gap exceeds initialized KV extent");
        }
        if (impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0 &&
            std::max<int64_t>(0, static_cast<int64_t>(pos0) + 1 - impl_->target_sw_win) < impl_->target_swa_oldest) {
            throw std::runtime_error("prefill_tokens_mm pos0 needs SWA keys older than the live ring");
        }
    }
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("prefill_tokens_mm exceeds max_context");
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens_mm while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const bool df_on = use_dflash && impl_->model.df_cfg.enabled;
    const int df_span = std::max(impl_->draft_sw_win, impl_->draft_kv_ring_cap);
    const int tap_start_pos = (df_on && df_span > 0 && total_prompt_tokens > df_span)
                                  ? (total_prompt_tokens - df_span)
                                  : 0;
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; ) {
        const int step = Impl::wddm_safe_prefill_step(chunk_cap, pos0 + off);
        const int chunk = std::min(step, T - off);
        const bool need_taps = df_on && (pos0 + off + chunk > tap_start_pos);
        if (df_on && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos0 + off + chunk));
        }
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, need_taps);
        if (need_taps) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        off += chunk;
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off, T)) {
                impl_->kv_valid_end = pos0 + off;
                inv_guard.disarm();
                return;
            }
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off, T)) {
                impl_->kv_valid_end = pos0 + off;
                inv_guard.disarm();
                return;
            }
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

bool GlimmerEngine::encode_and_ingest_image_slice(const std::string& image_path, int pos0, int skip_tokens,
                                                  int& out_total_tokens, std::string& err,
                                                  const std::function<bool(int done, int total)>& on_chunk,
                                                  const std::function<bool()>& should_cancel,
                                                  int total_prompt_tokens, bool use_dflash) {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    if (skip_tokens < 0) {
        err = "skip_tokens must be >= 0";
        return false;
    }
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }

    auto ingest_slice = [&](const float* emb_all, int total_toks) -> bool {
        if (skip_tokens > total_toks) {
            err = "image slice skip_tokens exceeds encoded token count";
            return false;
        }
        out_total_tokens = total_toks;
        const int rem = total_toks - skip_tokens;
        if (rem <= 0) return true;
        const size_t dim = static_cast<size_t>(impl_->model.cfg.n_embd);
        const float* emb_f32 = emb_all + static_cast<size_t>(skip_tokens) * dim;

        if (pos0 < 0) throw std::invalid_argument("encode_and_ingest_image_slice pos0 must be >= 0");
        if (pos0 > 0) {
            if (impl_->kv_corrupted) {
                throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
            }
            if (pos0 > impl_->kv_valid_end) {
                throw std::runtime_error("encode_and_ingest_image_slice pos0 gap exceeds initialized KV extent");
            }
            if (impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0 &&
                std::max<int64_t>(0, static_cast<int64_t>(pos0) + 1 - impl_->target_sw_win) < impl_->target_swa_oldest) {
                throw std::runtime_error("encode_and_ingest_image_slice pos0 needs SWA keys older than the live ring");
            }
        }
        if (pos0 + rem > impl_->max_ctx) {
            throw std::runtime_error("encode_and_ingest_image_slice exceeds max_context");
        }
        if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
            throw std::runtime_error("Cannot run solo image ingest while batch slots are active");
        }
        Impl::CacheInvalidateGuard inv_guard(impl_.get());
        impl_->cached_prompt.clear();
        if (pos0 == 0) {
            impl_->release_solo_paged_slot0();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
            impl_->kv_valid_end = 0;
        }
        impl_->ensure_kv_mapped(pos0 + rem);
        const bool df_on = use_dflash && impl_->model.df_cfg.enabled;
        const int df_span = std::max(impl_->draft_sw_win, impl_->draft_kv_ring_cap);
        const int tap_start_pos = (df_on && df_span > 0 && total_prompt_tokens > df_span)
                                      ? (total_prompt_tokens - df_span)
                                      : 0;
        const int chunk_cap = impl_->solo_prefill_chunk_cap();
        for (int off = 0; off < rem; ) {
            const int step = Impl::wddm_safe_prefill_step(chunk_cap, pos0 + off);
            const int chunk = std::min(step, rem - off);
            const bool need_taps = df_on && (pos0 + off + chunk > tap_start_pos);
            if (df_on && !need_taps) {
                impl_->draft_kv_valid_from = std::max(
                    impl_->draft_kv_valid_from, static_cast<int64_t>(pos0 + off + chunk));
            }
            impl_->forward_target_embeddings(
                emb_f32 + static_cast<size_t>(off) * dim,
                chunk, pos0 + off, LogitMode::None, need_taps);
            if (need_taps) {
                impl_->ingest_draft_taps(chunk, pos0 + off);
            }
            off += chunk;
#ifdef _WIN32
            {
                const int td = impl_->model.num_gpus - 1;
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                if (need_taps && impl_->model.draft_device != td) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
                }
                if (on_chunk && !on_chunk(off, rem)) {
                    impl_->kv_valid_end = pos0 + off;
                    inv_guard.disarm();
                    return true;
                }
            }
#else
            if (on_chunk) {
                const int td = impl_->model.num_gpus - 1;
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                if (need_taps && impl_->model.draft_device != td) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
                }
                if (!on_chunk(off, rem)) {
                    impl_->kv_valid_end = pos0 + off;
                    inv_guard.disarm();
                    return true;
                }
            }
#endif
        }
        if (pos0 == 0) impl_->kv_corrupted = false;
        impl_->kv_valid_end = pos0 + rem;
        inv_guard.disarm();
        return true;
    };

    uint64_t hash = 0;
    const bool have_hash = nc_file_hash(image_path, hash);
    const int dim = impl_->vision->proj_dim();
    if (have_hash) {
        const int dh0 = impl_->image_cache.disk_hits;
        if (const auto* hit = impl_->image_cache.get(hash)) {
            if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
                hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
                std::vector<float> emb(hit->bf16.size());
                for (size_t i = 0; i < hit->bf16.size(); ++i) {
                    const uint32_t bits = static_cast<uint32_t>(hit->bf16[i]) << 16;
                    std::memcpy(&emb[i], &bits, sizeof(float));
                }
                const bool from_disk = (impl_->image_cache.disk_hits > dh0);
                std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                             from_disk ? "disk" : "ram",
                             static_cast<unsigned long long>(hash), hit->tokens);
                return ingest_slice(emb.data(), hit->tokens);
            }
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_file(image_path, res, err, should_cancel)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (have_hash && res.n_tokens > 0 && !res.emb.empty()) {
        std::vector<uint16_t> bf16(res.emb.size());
        for (size_t i = 0; i < res.emb.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &res.emb[i], sizeof(float));
            bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        impl_->image_cache.put(hash, bf16, res.n_tokens, true);
    }
    return ingest_slice(res.emb.data(), res.n_tokens);
}

void GlimmerEngine::preserve_multimodal_partial(const std::vector<int32_t>& cache_ids, int valid_pos) {
    const int keep = std::min(valid_pos, static_cast<int>(cache_ids.size()));
    if (keep < 64) {
        impl_->invalidate_cache();
        return;
    }
    if (impl_->paged_batch_active) {
        std::vector<int32_t> partial(cache_ids.begin(), cache_ids.begin() + keep);
        impl_->retain_solo_paged_slot0(partial, {}, keep, /*use_dflash=*/false);
        if (impl_->radix_reuse_enabled && keep >= 256) {
            impl_->snapshot_slot_tail_to_host(0);
        }
        impl_->kv_corrupted = false;
    } else {
        impl_->cached_prompt.assign(cache_ids.begin(), cache_ids.begin() + keep);
        impl_->kv_valid_end = keep;
        impl_->kv_corrupted = false;
    }
}

std::vector<int32_t> GlimmerEngine::generate_multimodal(
    const std::vector<int32_t>& tail_prompt_ids,
    const std::vector<int32_t>& full_cache_ids,
    int pos0, int reused_tokens, bool use_dflash,
    int max_tokens, const SampleOptions& opts,
    RunStats& stats,
    const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    struct MmCtxGuard {
        Impl* impl = nullptr;
        ~MmCtxGuard() {
            if (impl) impl->mm_gen_ctx = Impl::MultimodalGenContext{};
        }
    } guard{impl_.get()};
    impl_->mm_gen_ctx.full_cache_ids = &full_cache_ids;
    impl_->mm_gen_ctx.pre_reused_tokens = reused_tokens;
    impl_->mm_gen_ctx.allow_dflash = use_dflash;
    return this->generate(tail_prompt_ids, max_tokens, opts, /*reuse_prefix=*/false, stats,
                          on_delta, pos0, on_prefill, penalty_prompt_override);
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; ) {
        const int step = Impl::wddm_safe_prefill_step(chunk_cap, pos0 + off);
        const int chunk = std::min(step, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        off += chunk;
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (impl_->model.df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; ) {
        const int step = Impl::wddm_safe_prefill_step(chunk_cap, pos0 + off);
        const int chunk = std::min(step, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        off += chunk;
#ifdef _WIN32
        {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_chunk && !on_chunk(off, T)) return;
        }
#else
        if (on_chunk) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off, T)) return;
        }
#endif
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

// ---- Golden-36 Exact Teacher-Forcing Evaluator ----

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->model.num_gpus - 1;
    auto& tw = impl_->ws[td];

    // Min-heap comparator: worst candidate (smaller logit, or equal logit & larger id) at top.
    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(), tw.logits,
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    // Position 0: prefill prompt_ids, compute raw softcapped logits on the final prompt token (row L-1).
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; ) {
        const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
        const int chunk = std::min(step, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
        off += chunk;
#ifdef _WIN32
        if (!is_last) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
        }
#endif
    }
    record_pos(0);

    // Positions 1..tf_count-1: teacher-forced 1-token decode steps with cont_ids[0..tf_count-2].
    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }

    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

bool GlimmerEngine::eval_teacher_forced_ext(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k, EvalMode mode,
    const std::vector<int32_t>* companion_prompt_ids,
    const std::string& full_logits_f32_path,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    if (mode == EvalMode::Verify16 && impl_->max_logit_rows < 16) {
        std::fprintf(stderr, "[glimmer][eval_ext] Verify16 mode requires max_logit_rows (%d) >= 16\n",
                     impl_->max_logit_rows);
        return false;
    }
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    if (mode == EvalMode::Prefill && (tf_count > impl_->max_logit_rows || tf_count > chunk_cap)) {
        std::fprintf(stderr, "[glimmer][eval_ext] Prefill mode requires tf_count (%d) <= min(max_logit_rows=%d, chunk_cap=%d)\n",
                     tf_count, impl_->max_logit_rows, chunk_cap);
        return false;
    }
    if (mode == EvalMode::Batch4 && (!impl_->paged_batch_active || impl_->parallel_slots < 4)) {
        std::fprintf(stderr, "[glimmer][eval_ext] Batch4 mode requires --parallel >= 4\n");
        return false;
    }
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }
    if (mode == EvalMode::Batch4 && companion_prompt_ids != nullptr && !companion_prompt_ids->empty()) {
        if (static_cast<int>(companion_prompt_ids->size()) + tf_count > impl_->max_ctx) return false;
        for (int32_t id : *companion_prompt_ids) {
            if (id < 0 || id >= vocab) return false;
        }
    }

    std::ofstream f32_out;
    if (!full_logits_f32_path.empty()) {
        f32_out.open(full_logits_f32_path, std::ios::binary | std::ios::trunc);
        if (!f32_out) {
            std::fprintf(stderr, "[glimmer][eval_ext] cannot open %s for full FP32 logit dump\n",
                         full_logits_f32_path.c_str());
            return false;
        }
        const int32_t hdr[2] = {static_cast<int32_t>(tf_count), static_cast<int32_t>(vocab)};
        f32_out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    if (impl_->paged_batch_active) {
        for (int s = 0; s < impl_->parallel_slots; ++s) {
            impl_->drop_slot_completely(s, /*sync_release=*/true);
        }
    } else {
        impl_->release_solo_paged_slot0();
    }
    struct EvalExtCleanup {
        Impl* imp;
        ~EvalExtCleanup() {
            imp->logit_tail_n = 1;
            if (imp->paged_batch_active) {
                for (int s = 0; s < imp->parallel_slots; ++s) {
                    imp->drop_slot_completely(s, /*sync_release=*/true);
                }
            } else {
                imp->release_solo_paged_slot0();
            }
            imp->invalidate_cache();
        }
    } eval_cleanup{impl_.get()};
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->model.num_gpus - 1;
    auto& tw = impl_->ws[td];

    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_row = [&](int p_idx, int logit_row) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(),
            tw.logits + static_cast<size_t>(logit_row) * static_cast<size_t>(vocab),
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        if (f32_out.is_open()) {
            f32_out.write(reinterpret_cast<const char*>(lg),
                          static_cast<std::streamsize>(static_cast<size_t>(vocab) * sizeof(float)));
        }

        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    if (mode == EvalMode::Decode1) {
        for (int off = 0; off < n_prompt; ) {
            const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
            const int chunk = std::min(step, n_prompt - off);
            const bool is_last = (off + chunk == n_prompt);
            impl_->forward_target(prompt_ids.data() + off, chunk, off,
                                  is_last ? LogitMode::LastRaw : LogitMode::None, false);
            off += chunk;
#ifdef _WIN32
            if (!is_last) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
            }
#endif
        }
        record_row(0, 0);
        int pos = n_prompt;
        for (int p = 1; p < tf_count; ++p) {
            const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
            impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
            ++pos;
            record_row(p, 0);
        }
    } else if (mode == EvalMode::Verify16) {
        if (n_prompt > 1) {
            const int pre_n = n_prompt - 1;
            for (int off = 0; off < pre_n; ) {
                const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
                const int chunk = std::min(step, pre_n - off);
                impl_->forward_target(prompt_ids.data() + off, chunk, off, LogitMode::None, false);
                off += chunk;
#ifdef _WIN32
                if (off < pre_n) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
                }
#endif
            }
        }
        std::vector<int32_t> seq;
        seq.reserve(static_cast<size_t>(tf_count));
        seq.push_back(prompt_ids.back());
        for (int p = 0; p < tf_count - 1; ++p) seq.push_back(cont_ids[static_cast<size_t>(p)]);
        for (int off = 0; off < tf_count; off += 16) {
            const int W = std::min(16, tf_count - off);
            impl_->forward_target(seq.data() + off, W, n_prompt - 1 + off, LogitMode::AllRaw, false);
            for (int r = 0; r < W; ++r) {
                record_row(off + r, r);
            }
        }
    } else if (mode == EvalMode::Prefill) {
        std::vector<int32_t> full_seq;
        full_seq.reserve(static_cast<size_t>(n_prompt + tf_count - 1));
        full_seq.insert(full_seq.end(), prompt_ids.begin(), prompt_ids.end());
        for (int p = 0; p < tf_count - 1; ++p) full_seq.push_back(cont_ids[static_cast<size_t>(p)]);
        const int L = static_cast<int>(full_seq.size());
        const int tail_cap = std::max(tf_count, Impl::wddm_safe_prefill_step(chunk_cap, L));
        const int tail_start = std::max(0, L - tail_cap);
        for (int off = 0; off < tail_start; ) {
            const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
            const int chunk = std::min(step, tail_start - off);
            impl_->forward_target(full_seq.data() + off, chunk, off, LogitMode::None, false);
            off += chunk;
#ifdef _WIN32
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
#endif
        }
        const int last_chunk = L - tail_start;
        impl_->logit_tail_n = tf_count;
        impl_->forward_target(full_seq.data() + tail_start, last_chunk, tail_start, LogitMode::TailNRaw, false);
        for (int r = 0; r < tf_count; ++r) {
            record_row(r, r);
        }
    } else if (mode == EvalMode::Batch4) {
        auto& w = impl_->ws[0];
        const int H = cfg.n_embd;
        std::string perr;
        // Prefill slot 0 with prompt_ids (LastRaw -> record position 0).
        for (int off = 0; off < n_prompt; ) {
            const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
            const int chunk = std::min(step, n_prompt - off);
            const bool is_last = (off + chunk == n_prompt);
            if (!impl_->forward_paged_tokens_slot(0, prompt_ids.data() + off, chunk, off,
                                                  is_last ? LogitMode::LastRaw : LogitMode::None, false, perr)) {
                std::fprintf(stderr, "[glimmer][eval_ext] Batch4 slot0 prefill failed: %s\n", perr.c_str());
                return false;
            }
            off += chunk;
#ifdef _WIN32
            if (!is_last) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            }
#endif
        }
        record_row(0, 0);
        int slot_pos[4] = {n_prompt, 0, 0, 0};
        // Prefill companion slots 1..3 with distinct prompts so B=4 paged decode exercises real multi-slot attention!
        std::vector<int32_t> comp_base;
        if (companion_prompt_ids != nullptr && !companion_prompt_ids->empty()) {
            comp_base = *companion_prompt_ids;
        } else {
            comp_base.assign(prompt_ids.begin(), prompt_ids.begin() + std::min<int>(n_prompt, 128));
        }
        for (int s = 1; s < 4; ++s) {
            std::vector<int32_t> cp = comp_base;
            // Mutate tail token per slot so slots 1..3 have distinct sequences / lengths.
            const int trim = std::min<int>(static_cast<int>(cp.size()) - 1, s * 7);
            if (trim > 0) cp.resize(cp.size() - static_cast<size_t>(trim));
            cp.back() = (cp.back() + s * 13) % vocab;
            const int cn = static_cast<int>(cp.size());
            for (int off = 0; off < cn; ) {
                const int step = Impl::wddm_safe_prefill_step(chunk_cap, off);
                const int chunk = std::min(step, cn - off);
                if (!impl_->forward_paged_tokens_slot(s, cp.data() + off, chunk, off, LogitMode::None, false, perr)) {
                    std::fprintf(stderr, "[glimmer][eval_ext] Batch4 slot%d prefill failed: %s\n", s, perr.c_str());
                    return false;
                }
                off += chunk;
#ifdef _WIN32
                if (off < cn) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                }
#endif
            }
            slot_pos[s] = cn;
        }
        // Step positions 1..tf_count-1 in B=4 paged decode!
        for (int p = 1; p < tf_count; ++p) {
            int32_t step_toks[4] = {
                cont_ids[static_cast<size_t>(p - 1)],
                (cont_ids[static_cast<size_t>(p - 1)] + 17) % vocab,
                (cont_ids[static_cast<size_t>(p - 1)] + 31) % vocab,
                (cont_ids[static_cast<size_t>(p - 1)] + 53) % vocab
            };
            for (int s = 0; s < 4; ++s) {
                if (!impl_->prepare_slot_pages(s, slot_pos[s], 1, perr)) {
                    std::fprintf(stderr, "[glimmer][eval_ext] Batch4 prepare_slot_pages failed: %s\n", perr.c_str());
                    return false;
                }
                impl_->h_slot_ids.get()[s] = s;
                impl_->h_slot_pos.get()[s] = slot_pos[s];
                impl_->h_group_slots.get()[s] = s;
                impl_->h_group_pos0.get()[s] = slot_pos[s];
                impl_->h_group_row0.get()[s] = s;
                impl_->h_group_len.get()[s] = 1;
            }
            impl_->wait_h_emb();
            impl_->model.dequant_embeddings_to_f32(step_toks, 4, impl_->h_emb.get());
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_slot_ids, impl_->h_slot_ids.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_slot_pos, impl_->h_slot_pos.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_group_slots, impl_->h_group_slots.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_group_pos0, impl_->h_group_pos0.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_group_row0, impl_->h_group_row0.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_group_len, impl_->h_group_len.get(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.res, impl_->h_emb.get(), 4u * static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            impl_->h_emb_busy = true;
            impl_->h_emb_busy_dev = 0;
            impl_->forward_paged_body(4, w.d_slot_ids, w.d_slot_pos, LogitMode::AllRaw, false,
                                      /*is_batched_decode=*/true, /*n_attn_groups=*/4,
                                      /*prefill_slot=*/-1, /*prefill_pos0=*/-1,
                                      /*prefer_allrows_attn=*/false, /*use_solo_argmax=*/false);
            record_row(p, 0);
            for (int s = 0; s < 4; ++s) ++slot_pos[s];
        }
    }

    if (f32_out.is_open()) {
        f32_out.flush();
        if (!f32_out.good()) return false;
    }
    return true;
}

// ---- Solo Generation (DFlash-2 + Decoupled Standalone Adaptive Suffix Lookahead + Hybrid CPU/GPU FFN) ----

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    return generate_with_prefix_cache(
        prompt_ids, max_tokens, opts, reuse_prefix, stats, on_delta,
        pos0_override, on_prefill, penalty_prompt_override, nullptr);
}

std::vector<int32_t> GlimmerEngine::generate_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override,
    const std::vector<int32_t>* cache_prefix_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 ||
        static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_prompt) + static_cast<int64_t>(max_tokens) > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (pos0_override > 0) {
        if (const char* ce = validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
            throw std::runtime_error(ce);
        }
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }
    impl_->solo_online_cal.reset(impl_->dflash_temp_scale);

    const auto mm_ctx = impl_->mm_gen_ctx;
    const std::vector<int32_t>& cache_prompt_ref =
        (mm_ctx.full_cache_ids != nullptr)
            ? *mm_ctx.full_cache_ids
            : ((cache_prefix_override != nullptr) ? *cache_prefix_override : prompt_ids);
    const int cache_prompt_len = static_cast<int>(cache_prompt_ref.size());
    const bool retain_this = (pos0_override < 0) || (mm_ctx.full_cache_ids != nullptr) || (cache_prefix_override != nullptr);

    bool use_dflash = impl_->model.df_cfg.enabled && mm_ctx.allow_dflash;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    // Reserve the prompt and the first decode block; later rounds map their own span (#11629).
    impl_->ensure_kv_mapped(std::min(impl_->max_ctx, start_pos + n_prompt + (use_dflash ? impl_->model.df_cfg.block_size : 1) + 64));

    int cached = 0;
    if (impl_->paged_batch_active && pos0_override < 0 && reuse_prefix) {
        cached = impl_->solo_paged_reuse_prefix(prompt_ids, use_dflash);
    } else if (pos0_override < 0 && reuse_prefix) {
        cached = match_target_prefix_ids(
            impl_->cached_prompt, prompt_ids, !impl_->kv_corrupted, nullptr,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
        if (cached == 0 && !impl_->kv_corrupted) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            if (raw > 0 && impl_->restore_swa_checkpoint_for(raw)) {
                cached = raw;
            }
        }
    }
    if (cached == 0 && start_pos == 0) {
        if (impl_->paged_batch_active) {
            impl_->batch_slots_state[0].ephemeral = impl_->batch_slots_state[0].next_ephemeral;
            impl_->drop_slot_completely(0, /*sync_release=*/true);
        } else {
            impl_->release_solo_paged_slot0();
        }
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        const int resume_pos = (pos0_override >= 0) ? pos0_override : cached;
        if (impl_->paged_batch_active && resume_pos > 0) {
            const int64_t keep_pages = (static_cast<int64_t>(resume_pos) + 63) / 64;
            if (impl_->kv_pool.active_pages[0] > keep_pages) {
                impl_->kv_pool.release_from(0, keep_pages, impl_->batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[0].stream));
                impl_->kv_pool.complete_release(impl_->batch_fence);
            }
        }
        if (use_dflash && resume_pos > 0) {
            const int64_t df_resume = compute_draft_resume_floor(
                resume_pos, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }

    stats = RunStats{};
    stats.prompt_tokens = (mm_ctx.full_cache_ids != nullptr) ? cache_prompt_len : n_prompt;
    stats.cached_tokens = (mm_ctx.full_cache_ids != nullptr) ? mm_ctx.pre_reused_tokens : cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    // Prefill remaining prompt tokens in chunks of kMaxChunk (always computing logits only on final token!).
    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int df_span = std::max(impl_->draft_sw_win, impl_->draft_kv_ring_cap);
    const int tap_start_pos = (use_dflash && df_span > 0)
        ? std::max(0, start_pos + n_prompt - df_span)
        : 0;

    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    int prof_pp_chunks = 0;
    if (impl_->prof_prefill && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = (impl_->prof_op_t_override != 0) ? impl_->prof_op_t_override : -1;
        impl_->prof_ops_active = true;
    }
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; ) {
        ++prof_pp_chunks;
        const int step = Impl::wddm_safe_prefill_step(chunk_cap, pos);
        const int chunk = std::min(step, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) {
            // Drop only the prefix outside the draft window. The target
            // keeps all its KV entries and still verifies every proposal.
            const int skip = impl_->fast_draft_taps ? std::max(0, tap_start_pos - pos) : 0;
            if (skip > 0) impl_->draft_kv_valid_from = std::max<int64_t>(impl_->draft_kv_valid_from, pos + skip);
            impl_->ingest_draft_taps(chunk - skip, pos + skip, skip);
        }
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        off += chunk;
#ifdef _WIN32
        if (!is_last || on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (on_prefill) {
                const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                if (!on_prefill(off, n_prompt, elapsed_ms)) {
                    if (read_hook.park_slot >= 0 && pos0_override < 0 && off < n_prompt &&
                        impl_->park_solo(read_hook.park_slot, prompt_ids, off)) {
                        read_hook.ended = 'y';
                        read_hook.read = off;
                        inv_guard.disarm();
                    } else if (impl_->paged_batch_active) {
                        if (retain_this && pos > 0) {
                            const int keep_n = std::min(pos, cache_prompt_len);
                            if (keep_n == cache_prompt_len) {
                                impl_->retain_solo_paged_slot0(cache_prompt_ref, {}, pos, /*use_dflash=*/false);
                            } else {
                                std::vector<int32_t> partial(cache_prompt_ref.begin(), cache_prompt_ref.begin() + keep_n);
                                impl_->retain_solo_paged_slot0(partial, {}, keep_n, /*use_dflash=*/false);
                            }
                        } else {
                            impl_->release_solo_paged_slot0();
                        }
                        inv_guard.disarm();
                    }
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
        }
#else
        if (on_prefill) {
            const int td = impl_->model.num_gpus - 1;
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            if (need_taps && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
            if (!on_prefill(off, n_prompt, elapsed_ms)) {
                if (read_hook.park_slot >= 0 && pos0_override < 0 && off < n_prompt &&
                    impl_->park_solo(read_hook.park_slot, prompt_ids, off)) {
                    read_hook.ended = 'y';
                    read_hook.read = off;
                    inv_guard.disarm();
                } else if (impl_->paged_batch_active) {
                    if (retain_this && pos > 0) {
                        const int keep_n = std::min(pos, cache_prompt_len);
                        if (keep_n == cache_prompt_len) {
                            impl_->retain_solo_paged_slot0(cache_prompt_ref, {}, pos, /*use_dflash=*/false);
                        } else {
                            std::vector<int32_t> partial(cache_prompt_ref.begin(), cache_prompt_ref.begin() + keep_n);
                            impl_->retain_solo_paged_slot0(partial, {}, keep_n, /*use_dflash=*/false);
                        }
                    } else {
                        impl_->release_solo_paged_slot0();
                    }
                    inv_guard.disarm();
                }
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {};
            }
        }
#endif
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
    // #11615: Capture host-RAM SWA tail checkpoints at prompt end (before generation can overwrite the SWA ring).
    // #11615/#12314: Capture & roll host-RAM SWA tail checkpoints at prompt end.
    if (impl_->swa_ckpt_allowed && !impl_->paged_batch_active && pos >= impl_->target_sw_win && impl_->target_sw_win > 0) {
        if ((cached == 0 && start_pos == 0) || !impl_->swa_ckpt[0].range.valid()) {
            impl_->save_swa_checkpoint(0, pos);
            impl_->swa_ckpt[1].clear();
        } else {
            if (impl_->swa_ckpt[1].range.valid() &&
                pos - impl_->swa_ckpt[0].range.anchor_pos >= impl_->target_sw_win) {
                impl_->swa_ckpt[0] = std::move(impl_->swa_ckpt[1]);
                impl_->swa_ckpt[1].clear();
            }
            if (!impl_->swa_ckpt[0].covers(pos, impl_->target_sw_win) || pos != impl_->swa_ckpt[0].range.anchor_pos) {
                impl_->save_swa_checkpoint(1, pos);
            }
        }
    }
    if (use_dflash) {
        const int dd = impl_->model.draft_device;
        const int df_min = static_cast<int>(std::max<int64_t>(
            0, std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from)));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
        kernels::k_set_int<<<1, 1, 0, impl_->ws[dd].stream>>>(impl_->ws[dd].df_d_min_pos, df_min);
    }

    // On a paged server, publish prompt pages and snapshot slot 0's prompt-end SWA+DFlash tail
    // BEFORE decode starts advancing pos and overwriting slot 0's SWA ring!
    if (impl_->paged_batch_active && retain_this && !impl_->batch_slots_state[0].ephemeral &&
        cache_prompt_len >= 64 && pos == cache_prompt_len) {
        impl_->kv_pool.publish_radix_prefix(0, cache_prompt_ref.data(), cache_prompt_len);
        if (impl_->radix_reuse_enabled && cache_prompt_len >= 512 &&
            (cache_prompt_len / 64) > (stats.cached_tokens / 64)) {
            auto& st0 = impl_->batch_slots_state[0];
            st0.all_tokens = cache_prompt_ref;
            st0.pos = cache_prompt_len;
            st0.df_pos = cache_prompt_len;
            st0.df_oldest = use_dflash
                ? std::max<int64_t>(impl_->draft_kv_oldest,
                                    std::max<int64_t>(0, static_cast<int64_t>(cache_prompt_len) - impl_->draft_kv_ring_cap))
                : 0;
            st0.df_ready = use_dflash;
            st0.swa_oldest = std::max<int64_t>(
                impl_->target_swa_oldest,
                std::max<int64_t>(0, static_cast<int64_t>(cache_prompt_len) - impl_->batch_swa_cap));
            impl_->snapshot_slot_tail_to_host(0);
        }
    }

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
            pen_hist = *penalty_prompt_override;
        } else if (!prompt_ids.empty()) {
            pen_hist.push_back(prompt_ids.back());
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    int32_t tok = 0;
    if (greedy_fast) {
        tok = impl_->read_argmax_one();
    } else {
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        if (impl_->use_ze_spec && opts.temperature > 0.0f) {
            const int td = impl_->model.num_gpus - 1;
            auto& w = impl_->ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                w.logits, nullptr, w.argmax_ids, nullptr,
                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                ze_seed, static_cast<uint64_t>(pos - 1));
            tok = impl_->read_argmax_one();
        } else {
            tok = impl_->next_token(0, opts, rng);
        }
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (impl_->prof_prefill && impl_->prof_ops_active && prof_pp_chunks > 0) {
        impl_->prof_ops_active = false;
        static const char* kCatNames[12] = {
            "qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head",
            "misc", "df_body", "df_lm", "df_sel", "pf_deq", "pf_gemm"};
        std::fprintf(stderr, "[PROF_OPS_PREFILL] prompt=%d chunks=%d pp_s=%.4f pp_tok_s=%.1f\n",
                     n_prompt - cached, prof_pp_chunks, stats.pp_s,
                     stats.pp_s > 0.0 ? static_cast<double>(n_prompt - cached) / stats.pp_s : 0.0);
        double sum_ms = 0.0;
        for (int i = 0; i < 12; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            if (i < 7) sum_ms += s.ms;
            const double gbps = (s.ms > 0.0) ? ((s.bytes * 1e-9) / (s.ms * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS_PREFILL]   cat=%-8s calls=%llu total_ms=%.3f ms/chunk=%.3f GB/s=%.1f\n",
                         kCatNames[i], static_cast<unsigned long long>(s.calls), s.ms,
                         s.ms / static_cast<double>(prof_pp_chunks), gbps);
        }
        std::fprintf(stderr, "[PROF_OPS_PREFILL]   total_accounted=%.3f ms (wall=%.3f ms)\n",
                     sum_ms, stats.pp_s * 1000.0);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            std::fprintf(stderr, "[PROF_OPS_PREFILL]   qt=%-2d calls=%llu total_ms=%.3f ms/chunk=%.3f\n",
                         qt, static_cast<unsigned long long>(s.calls), s.ms,
                         s.ms / static_cast<double>(prof_pp_chunks));
        }
    }
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (retain_this && !impl_->paged_batch_active) {
            impl_->cached_prompt = cache_prompt_ref;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else if (retain_this && impl_->paged_batch_active) {
            impl_->retain_solo_paged_slot0(cache_prompt_ref, generated, pos, use_dflash);
            impl_->cached_prompt.clear();
            impl_->kv_valid_end = 0;
        } else {
            impl_->release_solo_paged_slot0();
            impl_->cached_prompt.clear();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
            impl_->kv_valid_end = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (!impl_->spec_trace_path.empty()) {
        std::ofstream trunc_tr(impl_->spec_trace_path, std::ios::trunc);
    }
    int prof_matched_rounds = 0;
    if (impl_->prof_ops && !impl_->prof_prefill && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = (impl_->prof_op_t_override != 0)
                                      ? impl_->prof_op_t_override
                                      : (use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1);
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    // Decoupled Suffix Lookahead: runs cleanly at BOTH greedy AND T>0 (exact one-hot Leviathan OR ZE)!
    const bool suffix_active = impl_->use_suffix;
    if (suffix_active) {
        const auto& suf_seed = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                                   ? *penalty_prompt_override
                                   : prompt_ids;
        impl_->suffix.reset(suf_seed, tok);
    }

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos,
                              greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                              capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = impl_->read_argmax_one();
        } else {
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            if (impl_->use_ze_spec && opts.temperature > 0.0f) {
                const int td = impl_->model.num_gpus - 1;
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos));
                next_tok = impl_->read_argmax_one();
            } else {
                next_tok = impl_->next_token(0, opts, rng);
            }
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        if (impl_->prof_ops_active && impl_->prof_t_matches(1)) ++prof_matched_rounds;
        return true;
    }
;

    int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);
    // #11007: a card with no WMMA (RDNA2) runs a solo pass wider than 16 tokens on the tiled FP16 prefill path in project_inner(), which
    // unpacks the weights again for that pass (RX 6800, 30B IQ3_XXS: 3.55 s at 17 tokens, 0.17 s at 16).  Keep suffix rounds at 16 there.
    for (int d = 0; d < impl_->model.num_gpus; ++d)
        if (!impl_->ws[d].has_wmma) max_wide_w = std::min(max_wide_w, Impl::kMaxDraft);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        const bool can_cond_loop = false; (void)can_cond_loop;

        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            // Clean width-1 tail when fewer than df_verify_w slots remain before max_ctx (or 1 token left).
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(/*capture_taps=*/true)) break;
                continue;
            }

            /* CUDA-13 CondLoop disabled on HIP; uses standard HIP Graph DFlash-2 loop. */
            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            if (suffix_active && max_allowed_width >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            // #11758: Short 4-token context hits on novel code waste wide verify passes vs DFlash-2's 15-token neural drafts.
            const bool suf_df_wide64 =
                sp.can_wide64() && (sp.from_cursor || sp.matched_ctx_len >= std::max(10, impl_->suffix_min_dflash));
            const bool suf_df_wide32 =
                sp.can_wide32() && (sp.from_cursor || sp.matched_ctx_len >= std::max(8, impl_->suffix_min_dflash));
            if (suf_df_wide64 && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int copy_n = std::min(63, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if ((suf_df_wide32 || sp.can_wide32()) && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                // Wide-32 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int copy_n = std::min(31, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                // E9: Wide-24 lossless suffix verify burst alongside DFlash-2.
                draft_ids.resize(24u);
                draft_ids[0] = tok;
                const int copy_n = std::min(23, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 23; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft() && sp.from_cursor) {
                // Keep locked-cursor tails when verify width fits DFlash-2's block; leave short non-cursor hits to DFlash-2.
                const int w_suf = SuffixDrafter::adaptive_width(
                    1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                if (w_suf >= impl_->suffix_min_dflash) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) {
                        draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    }
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }
            const bool dumping_trace = !impl_->spec_trace_path.empty() && !greedy_fast &&
                                       opts.temperature > 0.0f && !impl_->use_ze_spec &&
                                       impl_->model.num_gpus == 1;
            const bool can_zero_sync = !from_suffix && !pen_on && !prof && !dumping_trace &&
                                       impl_->solo_zero_sync &&
                                       df_verify_w == Impl::kMaxDraft &&
                                       impl_->model.num_gpus == 1 &&
                                       !impl_->model.selector_on_host &&
                                       impl_->can_gpu_embed() &&
                                       !(opts.temperature > 0.0f && impl_->use_ze_spec);
            const bool use_unscaled_solo = !greedy_fast && !pen_on && !dumping_trace && !impl_->use_ze_spec &&
                                           opts.temperature > 0.0f && impl_->verify_split_top64 &&
                                           opts.top_k > 0 && opts.top_k <= 64 && opts.top_k < cfg.vocab_size &&
                                           impl_->ws[impl_->model.num_gpus - 1].topk_part != nullptr;
            const LogitMode solo_lm = greedy_fast ? LogitMode::AllGreedyArgmax
                                                  : (use_unscaled_solo ? LogitMode::AllRawUnscaled : LogitMode::AllRaw);
            const bool can_tree = impl_->use_dflash_tree && can_zero_sync &&
                                  !impl_->ref_f32_mode &&
                                  impl_->use_kv_split && impl_->ws[0].kv_part_o != nullptr &&
                                  impl_->ws[0].has_wmma &&
                                  impl_->ws[0].d_tree_meta != nullptr &&
                                  cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128 &&
                                  (impl_->paged_batch_active || impl_->all_swa_kv_stacked) &&
                                  (greedy_fast || use_unscaled_solo);
            int W = 0;
            const float solo_ts = impl_->dflash_online_cal
                                      ? impl_->solo_online_cal.current_scale(impl_->dflash_temp_scale)
                                      : impl_->dflash_temp_scale;
            if (can_tree) {
                W = Impl::kMaxDraft;
                int32_t graft_buf[4] = {-1, -1, -1, -1};
                int n_graft = 0;
                if (impl_->use_dflash_graft && suffix_active) {
                    n_graft = impl_->suffix.graft_tokens(tok, graft_buf, 4);
                }
                impl_->draft_propose_device_async(
                    tok, pos, &opts, &rng, static_cast<uint32_t>(stats.rounds), solo_ts, /*use_tree=*/true,
                    n_graft > 0 ? graft_buf : nullptr, n_graft);
                impl_->ensure_kv_mapped(pos + W);
                impl_->forward_target_from_df_ids(W, pos, solo_lm, /*capture_taps=*/true, /*use_tree=*/true);
                const kernels::DflashTreeVerifyOut tout =
                    greedy_fast
                        ? impl_->verify_tree_greedy(pos)
                        : impl_->verify_tree_leviathan(pos, opts, rng, static_cast<uint32_t>(stats.rounds),
                                                       use_unscaled_solo, /*slot=*/0,
                                                       impl_->dflash_online_cal ? &impl_->solo_online_cal : nullptr);
                const int accepted_t = std::clamp(tout.accepted, 0, W - 1);
                if (impl_->prof_ops_active && impl_->prof_t_matches(W)) ++prof_matched_rounds;
                const int commit_n = accepted_t + 1;
                impl_->ingest_draft_taps(commit_n, pos);
                pos += commit_n;

                const int prev_gen = static_cast<int>(generated.size());
                const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
                int retained_accepted = 0;
                std::vector<int32_t> step_tokens;
                bool hit_eos = false;
                for (int i = 0; i < commit_n; ++i) {
                    const int32_t t = tout.emit_tokens[i];
                    if (static_cast<int>(generated.size()) < max_tokens) {
                        generated.push_back(t);
                        step_tokens.push_back(t);
                        if (i < accepted_t) ++retained_accepted;
                    }
                    tok = t;
                    if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
                }
                stats.drafts_offered += offer_cap;
                stats.drafts_accepted += retained_accepted;
                if (suffix_active && !step_tokens.empty()) {
                    impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), -1);
                }
                ++stats.rounds;
                if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
                if (hit_eos) break;
                continue;
            }
            if (can_zero_sync) {
                W = Impl::kMaxDraft;
                impl_->draft_propose_device_async(tok, pos, &opts, &rng, static_cast<uint32_t>(stats.rounds), solo_ts);
                impl_->ensure_kv_mapped(pos + W);
                impl_->forward_target_from_df_ids(W, pos, solo_lm, /*capture_taps=*/true);
            } else {
                if (!from_suffix) {
                    draft_ids = impl_->draft_propose(tok, pos, &opts, &rng, static_cast<uint32_t>(stats.rounds), solo_ts);
                    if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                        draft_ids.resize(static_cast<size_t>(df_verify_w));
                    }
                }
                W = static_cast<int>(draft_ids.size());
            }
            const double t1 = prof ? now_sec() : 0.0;

            if (!can_zero_sync) {
                impl_->ensure_kv_mapped(pos + W);
                impl_->forward_target(draft_ids.data(), W, pos, solo_lm, /*capture_taps=*/true);
            }

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                if (can_zero_sync) {
                    draft_ids.assign(impl_->h_df_ids_async.get(), impl_->h_df_ids_async.get() + W);
                }
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    if (can_zero_sync) {
                        draft_ids.assign(impl_->h_df_ids_async.get(), impl_->h_df_ids_async.get() + W);
                    }
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else if (impl_->use_ze_spec) {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                } else {
                    verified = impl_->verify_tokens_leviathan(
                        W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted,
                        /*onehot_from_host=*/from_suffix, from_suffix ? draft_ids.data() : nullptr,
                        /*unscaled_logits=*/use_unscaled_solo);
                    if (can_zero_sync) {
                        draft_ids.assign(impl_->h_df_ids_async.get(), impl_->h_df_ids_async.get() + W);
                    }
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;
            if (impl_->prof_ops_active && impl_->prof_t_matches(W)) ++prof_matched_rounds;

            if (dumping_trace && W <= Impl::kMaxDraft && !verified.empty()) {
                auto& tw = impl_->ws[0];
                const int vocab = cfg.vocab_size;
                const auto& dc = impl_->model.df_cfg;
                const int rank = dc.selector_rank;
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                constexpr int kSplits = 8;
                // Ensure w.topk_part holds exact Top-64 partials for all W rows.
                if (!(impl_->verify_split_top64 && opts.top_k == 64 && opts.top_k < vocab)) {
                    kernels::k_top64_s1<<<dim3(kSplits, static_cast<unsigned>(W)), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, vocab, 64, kSplits);
                }
                const SuffixPeekResult sp_hint = (!from_suffix && suffix_active)
                                                     ? impl_->suffix.peek_hint(tok, 15, 2, 1)
                                                     : sp;
                std::vector<kernels::DraftCand> h_part(static_cast<size_t>(W) * kSplits * 64u);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_part.data(), tw.topk_part,
                                                   h_part.size() * sizeof(kernels::DraftCand),
                                                   cudaMemcpyDeviceToHost, tw.stream));
                std::vector<kernels::DraftCand> h_dfc(15u * 16u);
                std::vector<uint8_t> h_dfcnt(15u, 16u);
                std::vector<float> h_dfq(15u * 16u, 0.0f);
                std::vector<float> h_dfg(15u * static_cast<size_t>(rank), 0.0f);
                if (!from_suffix && !impl_->model.selector_on_host) {
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_dfc.data(), tw.df_cands, h_dfc.size() * sizeof(kernels::DraftCand), cudaMemcpyDeviceToHost, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_dfcnt.data(), tw.df_cand_cnt, h_dfcnt.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_dfq.data(), tw.df_cand_q, h_dfq.size() * sizeof(float), cudaMemcpyDeviceToHost, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_dfg.data(), tw.df_gate, h_dfg.size() * sizeof(float), cudaMemcpyDeviceToHost, tw.stream));
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

                // Compute exact bilinear transition bias [d][prev_j][curr_c] for offline tree re-scoring!
                std::unordered_map<int32_t, std::vector<float>> pred_rows, succ_rows;
                auto fetch_cb_row = [&](const GpuMatrix& cb, std::unordered_map<int32_t, std::vector<float>>& cache, int32_t tid) -> const std::vector<float>& {
                    auto it = cache.find(tid);
                    if (it != cache.end()) return it->second;
                    std::vector<float>& out = cache[tid];
                    out.assign(static_cast<size_t>(rank), 0.0f);
                    if (tid >= 0 && tid < vocab && cb.d_ptr != nullptr) {
                        std::vector<uint16_t> raw(static_cast<size_t>(rank), 0u);
                        GLIMMER_CUDA_CHECK(cudaMemcpy(
                            raw.data(),
                            reinterpret_cast<const uint16_t*>(cb.d_ptr) + static_cast<size_t>(tid) * static_cast<size_t>(rank),
                            static_cast<size_t>(rank) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost));
                        for (int k = 0; k < rank; ++k) {
                            const uint32_t u = static_cast<uint32_t>(raw[static_cast<size_t>(k)]) << 16;
                            float fv = 0.0f;
                            std::memcpy(&fv, &u, sizeof(float));
                            out[static_cast<size_t>(k)] = fv;
                        }
                    }
                    return out;
                };

                std::ostringstream tr;
                tr.precision(6);
                tr << "{\"round\":" << stats.rounds << ",\"pos\":" << pos << ",\"anchor\":" << tok
                   << ",\"accepted\":" << accepted << ",\"verified\":" << verified[static_cast<size_t>(accepted)]
                   << ",\"from_suffix\":" << (from_suffix ? "true" : "false")
                   << ",\"suf_match\":" << sp_hint.matched_ctx_len << ",\"suf_len\":" << sp_hint.draft_len
                   << ",\"suf_toks\":[";
                const int s_lim = std::min(16, sp_hint.draft_len);
                for (int i = 0; i < s_lim; ++i) { if (i) tr << ','; tr << sp_hint.draft_tokens[static_cast<size_t>(i)]; }
                tr << "],\"draft_ids\":[";
                for (int i = 0; i < W; ++i) { if (i) tr << ','; tr << draft_ids[static_cast<size_t>(i)]; }
                tr << "],\"target_top64\":[";
                for (int r = 0; r < W; ++r) {
                    if (r) tr << ',';
                    std::vector<kernels::DraftCand> merged;
                    merged.reserve(kSplits * 64u);
                    for (int sp_i = 0; sp_i < kSplits; ++sp_i) {
                        for (int j = 0; j < 64; ++j) {
                            const auto c = h_part[(static_cast<size_t>(r) * kSplits + static_cast<size_t>(sp_i)) * 64u + static_cast<size_t>(j)];
                            if (c.id >= 0 && c.id < vocab && std::isfinite(c.score)) merged.push_back(c);
                        }
                    }
                    std::sort(merged.begin(), merged.end(), [](const kernels::DraftCand& a, const kernels::DraftCand& b) {
                        return (a.score > b.score) || (a.score == b.score && a.id < b.id);
                    });
                    if (merged.size() > 64u) merged.resize(64u);
                    tr << '[';
                    for (size_t j = 0; j < merged.size(); ++j) {
                        if (j) tr << ',';
                        tr << '[' << merged[j].id << ',' << merged[j].score << ']';
                    }
                    tr << ']';
                }
                tr << "]";
                if (!from_suffix && !impl_->model.selector_on_host) {
                    const int trace_df_k = std::min(15, std::max(0, W - 1));
                    tr << ",\"df_cands\":[";
                    for (int d = 0; d < trace_df_k; ++d) {
                        if (d) tr << ',';
                        const int cnt = std::min<int>(16, h_dfcnt[static_cast<size_t>(d)]);
                        tr << '[';
                        for (int c = 0; c < cnt; ++c) {
                            if (c) tr << ',';
                            const auto& cd = h_dfc[static_cast<size_t>(d) * 16u + static_cast<size_t>(c)];
                            tr << '[' << cd.id << ',' << (std::isfinite(cd.score) ? cd.score : -1e9f) << ','
                               << h_dfq[static_cast<size_t>(d) * 16u + static_cast<size_t>(c)] << ']';
                        }
                        tr << ']';
                    }
                    tr << "],\"sel_bias\":[";
                    for (int d = 0; d < trace_df_k; ++d) {
                        if (d) tr << ',';
                        const int cnt = std::min<int>(16, h_dfcnt[static_cast<size_t>(d)]);
                        const float* g_row = h_dfg.data() + static_cast<size_t>(d) * static_cast<size_t>(rank);
                        if (d == 0) {
                            const auto& pr = fetch_cb_row(impl_->model.df_sel_pred, pred_rows, tok);
                            tr << '[';
                            for (int c = 0; c < cnt; ++c) {
                                if (c) tr << ',';
                                const int32_t sid = h_dfc[static_cast<size_t>(c)].id;
                                const auto& sr = fetch_cb_row(impl_->model.df_sel_succ, succ_rows, sid);
                                float dot = 0.0f;
                                for (int k = 0; k < rank; ++k) dot += pr[static_cast<size_t>(k)] * g_row[k] * sr[static_cast<size_t>(k)];
                                tr << dot;
                            }
                            tr << ']';
                        } else {
                            const int pcnt = std::min<int>(16, h_dfcnt[static_cast<size_t>(d - 1)]);
                            tr << '[';
                            for (int pj = 0; pj < pcnt; ++pj) {
                                if (pj) tr << ',';
                                const int32_t pid = h_dfc[static_cast<size_t>(d - 1) * 16u + static_cast<size_t>(pj)].id;
                                const auto& pr = fetch_cb_row(impl_->model.df_sel_pred, pred_rows, pid);
                                tr << '[';
                                for (int c = 0; c < cnt; ++c) {
                                    if (c) tr << ',';
                                    const int32_t sid = h_dfc[static_cast<size_t>(d) * 16u + static_cast<size_t>(c)].id;
                                    const auto& sr = fetch_cb_row(impl_->model.df_sel_succ, succ_rows, sid);
                                    float dot = 0.0f;
                                    for (int k = 0; k < rank; ++k) dot += pr[static_cast<size_t>(k)] * g_row[k] * sr[static_cast<size_t>(k)];
                                    tr << dot;
                                }
                                tr << ']';
                            }
                            tr << ']';
                        }
                    }
                    tr << "]";
                }
                tr << "}\n";
                std::ofstream tf_out(impl_->spec_trace_path, std::ios::app);
                if (tf_out) tf_out << tr.str();
            }

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (W in {1, 2, 4, 8, 16, 32, 64}, ZERO DFlash-2 required!).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            SuffixPeekResult sp{};
            if (max_allowed_width >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_width));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                W = 64;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                W = 32;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                W = 24;
            } else if (sp.has_draft()) {
                W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_width, 16));
            }
            if (W < 2) {
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int copy_n = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < copy_n; ++i) {
                draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            }
            const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
            for (int i = copy_n; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else if (impl_->use_ze_spec) {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                } else {
                    verified = impl_->verify_tokens_leviathan(
                        W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted,
                        /*onehot_from_host=*/true, draft_ids.data());
                }
            }

            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0)
                                     ? (sp.tentative_cursor + commit_n)
                                     : -1;
            if (!step_tokens.empty()) {
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        // Plain autoregressive T=1 decode (with fused logits epilogue + CUDA Graph).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(/*capture_taps=*/false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(std::max(1, prof_matched_rounds));
        const double r_all = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[12] = {
            "qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head",
            "misc", "df_body", "df_lm", "df_sel", "pf_deq", "pf_gemm"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d matched_rounds=%.0f/%.0f lm_head_qt=%d wall_ms/r=%.3f\n",
                     impl_->prof_op_t_filter, r, r_all, impl_->model.output_weight.qtype,
                     stats.decode_s * 1000.0 / r_all);
        for (int i = 0; i < 12; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            if (i < 10) sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r (unaccounted=%.3f ms/r)\n",
                     sum_ms, (stats.decode_s * 1000.0 / r) - sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    if (retain_this && !impl_->paged_batch_active) {
        impl_->cached_prompt = cache_prompt_ref;
        if (generated.size() > 1) {
            impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        }
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else if (retain_this && impl_->paged_batch_active) {
        impl_->retain_solo_paged_slot0(cache_prompt_ref, generated, pos, use_dflash);
        impl_->cached_prompt.clear();
        impl_->kv_valid_end = 0;
    } else {
        impl_->release_solo_paged_slot0();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    }
    if ((impl_->test_evict_repack_mib > 0 || impl_->test_evict_repack_count > 0) && !impl_->test_evict_repack_done) {
        const size_t req_b = static_cast<size_t>(impl_->test_evict_repack_mib) << 20;
        const size_t freed_b = impl_->evict_repacked_for_vram(
            0, req_b, impl_->test_evict_repack_count > 0 ? impl_->test_evict_repack_count : -1);
        impl_->test_evict_repack_done = true;
        std::fprintf(stderr,
                     "[glimmer] test_evict_repack: requested=%dMiB count=%d freed=%.1fMiB remaining_entries=%zu\n",
                     impl_->test_evict_repack_mib, impl_->test_evict_repack_count,
                     static_cast<double>(freed_b) / (1024.0 * 1024.0),
                     impl_->repacked_entries.size());
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens, out_err,
                                   on_prefill_chunk
                                       ? std::function<bool(int, int, double)>(
                                             [&](int d, int tot, double) { on_prefill_chunk(d, tot); return true; })
                                       : std::function<bool(int, int, double)>(nullptr),
                                   &read_hook);
}

#if defined(STRATA_GLIMMER_HIP)
bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill_slice) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens, out_err, on_prefill_slice, &read_hook);
}

bool GlimmerEngine::batch_prefill_coalesced(int lead_slot, const std::vector<int32_t>& lead_ids,
                                            const std::vector<CoalescePrompt>& followers,
                                            double& out_coalesce_ms, int& out_lead_true_reused,
                                            std::vector<CoalesceResult>& out_follower_results,
                                            std::string& out_err,
                                            const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill_slice) {
    return impl_->batch_prefill_coalesced_impl(lead_slot, lead_ids, followers,
                                               out_coalesce_ms, out_lead_true_reused, out_follower_results,
                                               out_err, on_prefill_slice);
}
#endif

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::set_next_ephemeral(int slot, bool on) {
    if (slot >= 0 && slot < static_cast<int>(impl_->batch_slots_state.size())) {
        impl_->batch_slots_state[static_cast<size_t>(slot)].next_ephemeral = on;
    }
}

void GlimmerEngine::batch_cancel(int slot) {
    impl_->batch_cancel_impl(slot);
}

int GlimmerEngine::batch_active_count() const {
    return impl_->batch_active_count_impl();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

} // namespace strata::glimmer
