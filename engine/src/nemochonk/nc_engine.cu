// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#ifdef _WIN32
#include <malloc.h>
extern "C" __declspec(dllimport) int __stdcall MoveFileExW(const wchar_t* lpExistingFileName,
                                                           const wchar_t* lpNewFileName,
                                                           unsigned long dwFlags);
#else
#include <cstdlib>
#include <unistd.h>
#endif

namespace strata::nemochonk {

static inline void nc_host_relax() noexcept {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline void nc_host_wc_fence() noexcept {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

static inline uint32_t nc_host_ld_acq_u32(const volatile uint32_t* p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    uint32_t v = *p;
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n(const_cast<const uint32_t*>(p), __ATOMIC_ACQUIRE);
#endif
}

static inline void nc_host_st_rel_u32(volatile uint32_t* p, uint32_t v) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    _ReadWriteBarrier();
    *p = v;
#else
    __atomic_store_n(const_cast<uint32_t*>(p), v, __ATOMIC_RELEASE);
#endif
}

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 40 = [q,k,v,ik] + lazy separate iw, 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

// Variable-size page-aligned contiguous host RAM arena (4 KiB aligned so cudaHostRegister/hipHostRegister is always page-aligned).
struct NcAlignedHostDeleter {
    void operator()(uint8_t* p) const noexcept {
        if (!p) return;
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};
using NcAlignedHostBuf = std::unique_ptr<uint8_t[], NcAlignedHostDeleter>;

static NcAlignedHostBuf nc_alloc_page_aligned_host(size_t bytes) {
    if (bytes == 0) return {};
    const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
#if defined(_WIN32)
    void* p = _aligned_malloc(aligned, 4096u);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096u, aligned) != 0) p = nullptr;
#endif
    if (!p) throw std::bad_alloc();
    return NcAlignedHostBuf(static_cast<uint8_t*>(p));
}

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool w2_colmajor = false;     // Phase 13A: Split-64 piece-blocked column-major MXFP4 W2 in Host RAM (CPU zero-skip)
    bool gpu_w2_colmajor = false; // Optional GPU VRAM colmajor W2 (default false = Hybrid Host-ColMajor + GPU-RowMajor!)
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    NcAlignedHostBuf host_arena;
    size_t host_arena_bytes = 0;
    bool host_arena_pinned = false;      // true when registered via cudaHostRegister for zero-copy async DMA
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int32_t* d_expert_to_slot = nullptr; // optional device mirror of expert_to_slot [E] for GPU-side MTP routing
    int vram_slots = 0;
    int moe_idx = -1;                    // logical MoE layer index on GPU (0..M-1) when arena_active
    std::vector<int> arena_gslots;       // active global arena slot indices owned by this layer

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint32_t> prompt_hits;     // per-prefill routing hits for pre-emptive decode warming
    std::vector<uint64_t> profile_hits;
    std::vector<uint64_t> eprof_seed_hits; // read-only .eprof historical counts for hot-victim protection
    uint64_t eprof_max_seed = 0;           // per-layer max(eprof_seed_hits) for normalized 0..32 cold-start prior
    uint64_t lru_clock = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType    kv_type     = NcKvType::BF16;
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16;
    int         max_tokens  = 0;
    int         ring_window = 0; // >0: bounded sliding ring [0..ring_window-1] + 7 spec overflow rows
    void*       k_cache     = nullptr;
    void*       v_cache     = nullptr;
    void*       idx_k_cache = nullptr;
    __half*     idx_k_scale = nullptr;
    NcVmmRange  k_vmm;
    NcVmmRange  v_vmm;
    NcVmmRange  idx_vmm;
    NcVmmRange  idx_sc_vmm;

    // 4K-token paged DSA KV state (Logical VRAM Arena, Sprint 9B.4)
    bool                  paged = false;
    int                   max_pages = 0;
    int                   num_pages = 0;
    size_t                off_v = 0;
    size_t                off_ik = 0;
    size_t                off_isc = 0;
    size_t                page_bytes = 0;
    uint8_t**             d_page_ptrs = nullptr;        // device [max_pages] pointer table
    uint8_t**             h_page_ptrs_pinned = nullptr; // pinned host mirror [max_pages] for async H2D
    std::vector<uint8_t*> h_page_ptrs;                  // device-accessible pointer per page (VRAM or mapped host)
    std::vector<uint8_t*> h_page_host_ptrs;             // non-null host pointer if page is mapped host overflow
    std::vector<int>      page_vram_bundle;             // VRAM bundle index, or -1 if mapped host overflow

    NcDsaPageLayout page_layout() const noexcept {
        if (!paged) return NcDsaPageLayout{};
        return NcDsaPageLayout{d_page_ptrs, off_v, off_ik, off_isc};
    }
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    std::vector<DsaCache> extra_caches;
    std::vector<int> slot_pos;
    int pos = 0;
    int owner_slot = 0;

    bool has_per_slot_cache() const noexcept { return !extra_caches.empty(); }
    DsaCache& cache_of(int s) {
        if (!extra_caches.empty() && s > 0 && (size_t)(s - 1) < extra_caches.size()) {
            return extra_caches[(size_t)(s - 1)];
        }
        return cache;
    }
    const DsaCache& cache_of(int s) const {
        if (!extra_caches.empty() && s > 0 && (size_t)(s - 1) < extra_caches.size()) {
            return extra_caches[(size_t)(s - 1)];
        }
        return cache;
    }
    int pos_of(int s) const noexcept {
        if (!extra_caches.empty()) {
            if (s == 0) return pos;
            if (s > 0 && (size_t)s < slot_pos.size()) return slot_pos[(size_t)s];
            return -1;
        }
        return (s == owner_slot) ? pos : -1;
    }
    void set_pos_of(int s, int p) noexcept {
        if (!extra_caches.empty()) {
            if (s == 0) pos = p;
            if (s >= 0 && (size_t)s < slot_pos.size()) slot_pos[(size_t)s] = p;
        } else if (s == owner_slot) {
            pos = p;
        }
    }
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

// Compact grouped dispatch packet for T=2..6 (MTP verify): eliminates 3x H2D copies + ev_h2d_groups sync per layer!
struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_GROUPS = 96;
    static constexpr int MAX_TASKS  = 96;
    GpuExpertGroup groups[MAX_GROUPS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

// Cached runtime switches (zero per-layer std::getenv CRT locks on Windows)
static bool nc_hip_wmma_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_HIP_WMMA");
        if (!v || !v[0]) return true; // default ON on gfx1100 once verified
        return v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

static int nc_cpu_max_group() {
    static const int v = []() {
        const char* s = std::getenv("STRATA_NC_CPU_MAX_GROUP");
        if (!s || !s[0]) return 0; // 0 = uncapped (1 DDR5 pass per cold expert!)
        int x = std::atoi(s);
        return x > 0 ? x : 0;
    }();
    return v;
}

static bool nc_gdp_wy_enabled() {
    static const bool on = []() {
        const char* s = std::getenv("STRATA_NC_GDP_WY");
#if defined(STRATA_USE_HIP)
        // On gfx1100 HIP, barrier-free Wave32 recurrence (STRATA_NC_GDP_NOBARRIER=1) measured 2.01ms vs 2.32ms WY
        // and +3.5-4.7% faster end-to-end prefill across pp512..8192 while eliminating batched GEMM launch overhead.
        if (!s || !s[0]) return false;
#else
        if (!s || !s[0]) return true; // default ON on CUDA for T >= 32 (exact FP32 WY chunked Householder-3!)
#endif
        return s[0] != '0';
    }();
    return on;
}

static bool nc_gdp_wmma_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = []() {
        const char* s = std::getenv("STRATA_NC_GDP_WMMA");
        if (!s || !s[0]) return true; // Phase 13C: 1.93x unit, -40.5% PP4K GdpConvRec, cos=0.999988 parity
        return s[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

static int nc_idx_tile_override() {
    static const int val = []() {
        const char* s = std::getenv("STRATA_NC_IDX_TILE");
        if (!s || !s[0]) return 0; // 0 = auto dynamic (256 at <=64K, 128 at 128K, 64 at 256K, 32 at 512K)
        const int n = std::atoi(s);
        return (n >= 16 && n <= 256) ? n : 0;
    }();
    return val;
}

static bool nc_gdp_prenorm_enabled() {
    static const bool on = []() {
        const char* s = std::getenv("STRATA_NC_GDP_PRENORM");
#if defined(STRATA_USE_HIP)
        // Phase 10B measured on gfx1100: 3.33x faster unit recurrence (1.87->0.56ms), 2.09x faster
        // full-model GdpConvRec (185->89ms), bit-exact (max_abs=0.000000, identical parity_hash).
        if (!s || !s[0]) return true;
#else
        if (!s || !s[0]) return false; // CUDA uses WY chunked prefill by default
#endif
        return s[0] != '0';
    }();
    return on;
}

static bool nc_zerocopy_t6_enabled() {
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_ZEROCOPY_T6");
        if (!v || !v[0]) return true; // default ON on Windows HIP WDDM (avoids tiny SDMA engine switches)
        return v[0] != '0';
    }();
    return on;
#else
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_ZEROCOPY_T6");
        return v && v[0] == '1';
    }();
    return on;
#endif
}

static bool nc_planar_q8_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_PLANAR_Q8");
        if (!v || !v[0]) return true; // default ON: 16B-aligned planar Q8_0 (0 extra VRAM, bit-exact)
        return v[0] != '0';
    }();
    return on;
}

static bool nc_fuse_wideres_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_FUSE_WIDERES");
        if (!v || !v[0]) return true; // default ON: fuses 72 wide_write -> wide_read_rmsnorm pairs
        return v[0] != '0';
    }();
    return on;
}

static bool nc_wddm_kick_enabled() {
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_WDDM_KICK");
        if (!v || !v[0]) return true; // default ON on Windows HIP: flushes WDDM queue before CPU waits
        return v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

static bool nc_nonuniform_experts_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_NONUNIFORM_EXPERTS");
        if (!v || !v[0]) return true; // default ON when eprof loaded (measured +2.8% B=4, +0.8% B=1 held-out)
        return v[0] != '0';
    }();
    return on;
}

static bool nc_mtp_vram_only_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_MTP_VRAM_ONLY");
        return v && v[0] && v[0] != '0';
    }();
    return on;
}

static int nc_prefill_gpu_cold_min() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_PREFILL_GPU_COLD_MIN");
        if (!v || !v[0]) return 0; // opt-in until measured; >=1 offloads cold experts with >=val tokens via d_fp8_deq staging
        const int n = std::atoi(v);
        return (n > 0) ? n : 0;
    }();
    return val;
}

// Lossless MTP draft-head shortlist (STRATA_NC_DRAFT_VOCAB, default 32768 for V>=65536; 0 = full vocab).
// Tekken v15 orders token IDs as 0..999 special + 1000..1255 bytes + 1256+ by BPE merge rank, and planar Q8_0
// rows are self-contained -> slicing draft_w.N requires 0 extra VRAM & 0 remap while verification keeps full vocab!
// Measured -0.61 to -0.97 ms/step (-8x draft lm_head time) on RX 7900 XTX with 100% lossless full-vocab verify.
static int nc_draft_vocab() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_DRAFT_VOCAB");
        if (!v || !v[0]) return 32768;
        const int n = std::atoi(v);
        return (n >= 1024) ? n : 0;
    }();
    return val;
}

// Optional parallel host->pinned staging copy threads for GPU_COLD_MIN (default 1 = single-threaded, 2..4 opt-in A/B).
static int nc_stage_copy_threads() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_STAGE_COPY_THREADS");
        if (!v || !v[0]) return 1;
        const int n = std::atoi(v);
        return std::clamp(n, 1, 4);
    }();
    return val;
}

// Cost-based MTP depth controller (STRATA_NC_MTP_COST_ADAPTIVE, default ON for --mtp-adaptive 1).
// Tracks conditional per-position acceptance + measured wall-clock ms per depth to maximize E[tok]/ms.
static bool nc_mtp_cost_adaptive_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_MTP_COST_ADAPTIVE");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

// Phase 9B.3 single-launch decode fusions (STRATA_NC_FUSE_DECODE bitmask):
//   0 = off, 1 = GDP fused, 2 = FFN planar W1+ReLU2+Q8, 4 = router+publish fused, 8 = zero-atomicAdd W2, 15 = all.
static int nc_fuse_decode_mask() {
    static const int mask = []() {
        const char* v = std::getenv("STRATA_NC_FUSE_DECODE");
        if (!v || !v[0]) return 0; // opt-in for Sprint 9B.3 isolation A/B before flipping winners ON
        return std::atoi(v);
    }();
    return mask;
}
static bool nc_fuse_gdp_enabled()    { return (nc_fuse_decode_mask() & 1) != 0; }
static bool nc_fuse_ffn_enabled()    { return (nc_fuse_decode_mask() & 2) != 0; }
static bool nc_fuse_router_enabled() { return (nc_fuse_decode_mask() & 4) != 0; }
static bool nc_fuse_w2part_enabled() { return (nc_fuse_decode_mask() & 8) != 0; }

// Cost-aware suffix-lookup gating when MTP is also loaded (STRATA_NC_LOOKUP_COST_GATE, default ON).
static bool nc_lookup_cost_gate_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_LOOKUP_COST_GATE");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

// Bounded sliding/ring MTP KV window (STRATA_NC_MTP_KV_WINDOW, default 4096 reclaims ~336 MiB / +116 experts at 512K; 0 = unbounded).
static int nc_mtp_kv_window() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_MTP_KV_WINDOW");
        if (!v || !v[0]) return 4096;
        const int n = std::atoi(v);
        return (n >= 64) ? n : 0;
    }();
    return val;
}

// Dynamic CPU-vs-PCIe cold-expert prefill finish-time splitter (STRATA_NC_PREFILL_DYNAMIC_SPLIT, default ON unless static GPU_COLD_MIN set or =0).
static bool nc_prefill_dynamic_split_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_PREFILL_DYNAMIC_SPLIT");
        if (v && v[0]) return v[0] != '0';
        const char* s = std::getenv("STRATA_NC_PREFILL_GPU_COLD_MIN");
        if (s && s[0] && std::atoi(s) > 0) return false;
        return true;
    }();
    return on;
}

// Tunable cost-model parameters for dynamic prefill split: STRATA_NC_PREFILL_SPLIT_US="t_pcie,t_cpu_read,t_cpu_tok,min_c[,t_gpu_base[,t_gpu_tok]]"
static NcPrefillSplitParams nc_prefill_split_params() {
    static const NcPrefillSplitParams p = []() {
        NcPrefillSplitParams out{};
        const char* v = std::getenv("STRATA_NC_PREFILL_SPLIT_US");
        if (v && v[0]) {
            double a = out.t_pcie_us, b = out.t_cpu_read_us, c = out.t_cpu_tok_us;
            double e = out.t_gpu_base_per_tok, f = out.t_gpu_tok_us;
            int d = out.min_gpu_toks;
            int got = std::sscanf(v, "%lf,%lf,%lf,%d,%lf,%lf", &a, &b, &c, &d, &e, &f);
            if (got >= 1 && a > 0.0) out.t_pcie_us = a;
            if (got >= 2 && b >= 0.0) out.t_cpu_read_us = b;
            if (got >= 3 && c >= 0.0) out.t_cpu_tok_us = c;
            if (got >= 4 && d >= 1)   out.min_gpu_toks = d;
            if (got >= 5 && e >= 0.0) out.t_gpu_base_per_tok = e;
            if (got >= 6 && f >= 0.0) out.t_gpu_tok_us = f;
        }
        return out;
    }();
    return p;
}

// Waved d_moe_inter cap in tasks for MXFP4 grouped prefill (STRATA_NC_MOE_INTER_CAP, default 4096 = 32 MiB L3-warm; 0 = uncapped).
static int nc_moe_inter_cap() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_MOE_INTER_CAP");
        if (!v || !v[0]) return 4096;
        const int n = std::atoi(v);
        return (n > 0) ? std::max(256, n) : 0;
    }();
    return val;
}

// Single-submission queue-ahead GPU<->CPU decode mailbox (STRATA_NC_DECODE_MAILBOX, default ON; 0 = legacy per-layer sync).
// Measured on RX 7900 XTX + 9900X: B=1 d=0 61.9->84.7 (+37%), d=1 79.3->96.7 (+22%), temp=0.7 60.5->84.4 (+39.5%), B=4 145.9->172.9 (+18.5%).
static bool nc_decode_mailbox_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_DECODE_MAILBOX");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

// Phase 13D: confidence-calibrated early-stop MTP drafting (opt-in until same-day A/B proves faster).
// STRATA_NC_MTP_CONF_STOP (0.0 = off; e.g. 0.45): stop drafting early if draft top-1 prob p_max < thresh.
static float nc_mtp_conf_stop() {
    static const float val = []() {
        const char* v = std::getenv("STRATA_NC_MTP_CONF_STOP");
        if (!v || !v[0]) return 0.0f;
        const float f = std::strtof(v, nullptr);
        return (std::isfinite(f) && f > 0.0f) ? std::min(f, 0.99f) : 0.0f;
    }();
    return val;
}

// STRATA_NC_MTP_CONF_CUM (0.0 = off; e.g. 0.25): stop drafting early if prod_{j<=d} p_max_j < thresh.
static float nc_mtp_conf_cum_stop() {
    static const float val = []() {
        const char* v = std::getenv("STRATA_NC_MTP_CONF_CUM");
        if (!v || !v[0]) return 0.0f;
        const float f = std::strtof(v, nullptr);
        return (std::isfinite(f) && f > 0.0f) ? std::min(f, 0.99f) : 0.0f;
    }();
    return val;
}

// Phase 13D/14: multi-swap async LRU decode promotion cap per step (STRATA_NC_DECODE_PROMO_CAP, 1..28).
// When unset: auto-selects 1 for solo (B=1) to keep host memcpy overhead off short solo steps,
// and 4 for batched (B>=2) where 4x routed lookups warm VRAM Hit% by +7 pts (+19.5% B=4 32K).
static int nc_decode_promo_cap(bool is_batched) {
    static const int override_val = []() {
        const char* v = std::getenv("STRATA_NC_DECODE_PROMO_CAP");
        if (!v || !v[0]) return 0;
        const int n = std::atoi(v);
        return std::clamp(n, 1, 28);
    }();
    return (override_val > 0) ? override_val : (is_batched ? 4 : 1);
}

// Phase 14: zero-copy page-locked host expert DMA (STRATA_NC_PIN_EXPERTS: 0=off [opt-in], 1=auto safe cap).
// STRATA_NC_PIN_EXPERTS_GIB overrides the GiB ceiling (unset=auto: ~62% of total RAM on Windows, ~75% on Linux; <=0/non-finite pins nothing).
static bool nc_pin_experts_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_PIN_EXPERTS");
        return v && v[0] && v[0] != '0';
    }();
    return on;
}

static size_t nc_pin_experts_budget_bytes() {
    const char* v = std::getenv("STRATA_NC_PIN_EXPERTS_GIB");
    if (v && v[0]) {
        const double gib = std::atof(v);
        if (std::isfinite(gib) && gib > 0.0) {
            const double clamped = std::min(gib, 1024.0);
            return static_cast<size_t>(clamped * 1024.0 * 1024.0 * 1024.0);
        }
        return 0u;
    }
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys >= (20ULL << 30)) {
        const size_t pct_cap = static_cast<size_t>((ms.ullTotalPhys * 62ULL) / 100ULL);
        const size_t margin_cap = (ms.ullTotalPhys > (18ULL << 30)) ? static_cast<size_t>(ms.ullTotalPhys - (18ULL << 30)) : 0u;
        return std::min(pct_cap, margin_cap);
    }
    return 0u;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        const size_t tot = static_cast<size_t>(pages) * static_cast<size_t>(psize);
        return (tot * 75ULL) / 100ULL;
    }
    return 0u;
#endif
}

// WDDM kick cadence in mailbox mode (STRATA_NC_MB_KICK: 0=none until end, 1=kick once after MoE layer 0, N>1=every N MoE layers).
static int nc_decode_mailbox_kick() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_MB_KICK");
        if (!v || !v[0]) return 1;
        const int n = std::atoi(v);
        return (n >= 0) ? n : 0;
    }();
    return val;
}

// Cap MTP MoE layer's Logical VRAM Arena slot share (STRATA_NC_MTP_ARENA_MAX: default 64, 0=uncapped;
// reclaims ~160 VRAM slots from MTP back to the 28 trunk MoE layers while keeping GPU-only MTP acceptance identical).
static int nc_mtp_arena_max_slots() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_MTP_ARENA_MAX");
        if (!v || !v[0]) return 64;
        const int n = std::atoi(v);
        return (n > 0) ? n : 0;
    }();
    return val;
}

// Paced batched decode LRU promotion (STRATA_NC_BATCH_PROMOTE: default 1 = promote_thresh*B, 0=off, 2=promote_thresh).
static int nc_batch_promote_mode() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_BATCH_PROMOTE");
        if (!v || !v[0]) return 1;
        const int n = std::atoi(v);
        return (n > 0) ? n : 0;
    }();
    return val;
}

// Phase 12C: Batched B=2..4 speculative decoding (STRATA_NC_BATCH_SPEC: 0=off [opt-in until measured],
// 1=adaptive MTP+Lookup, 2=depth-1 MTP+Lookup, 3=Lookup-only, 4=always-on MTP+Lookup).
static int nc_batch_spec_mode() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_BATCH_SPEC");
        if (!v || !v[0]) return 0;
        const int n = std::atoi(v);
        return (n > 0) ? n : 0;
    }();
    return val;
}

// Phase 13A: Hybrid Split-64 column-major MXFP4 W2 in Host RAM (exact ReLU^2 zero-skipping on CPU)
// paired with Row-Major W2 in GPU VRAM (uint4 + v_dot2_f32_bf16 + WMMA + 3.5us GPU repack on copy_stream).
// STRATA_NC_W2_COLMAJOR: default ON (measured +15% B=4 decode & +11-22% solo MTP); 0=row-major baseline.
// STRATA_NC_W2_COLMAJOR_GPU=1 forces GPU colmajor too (opt-in).
static bool nc_w2_colmajor_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_W2_COLMAJOR");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

static bool nc_w2_colmajor_gpu_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_W2_COLMAJOR_GPU");
        if (!v || !v[0]) return false;
        return v[0] != '0';
    }();
    return on;
}

static uint64_t nc_decode_mailbox_timeout_ns() {
    static const uint64_t val = []() {
        const char* v = std::getenv("STRATA_NC_MB_TIMEOUT_MS");
        if (v && v[0]) {
            const long long ms = std::atoll(v);
            if (ms > 0) return static_cast<uint64_t>(ms) * 1000000ULL;
        }
#ifdef _WIN32
        return 1500000000ULL; // 1.5s safely below Windows WDDM 2s TDR
#else
        return 5000000000ULL;
#endif
    }();
    return val;
}

// Phase 9B.4 Unified Logical VRAM Arena (STRATA_NC_VRAM_ARENA, default ON; set =0 for legacy contiguous KV/scratch).
// Unifies bottom-up globally .eprof-sorted MoE experts, top-down 4K-paged DSA KV bundles (zero-frag compacted),
// and dynamic T-sized transient prefill scratch inside ONE contiguous device allocation.
// Measured on RX 7900 XTX 24GB (512K ctx, q8_0/q8_0, held-out corpus): +1,341 experts (+40% B=1, 12.3x B=4 4x512K),
// pp +39% (profiled) / up to 3,008 tok/s, tg +28-58% (d=0 83.7-88.0, d=1 95.3, temp=0.7 95.5, B=4 163.9-169.2 tok/s).
static bool nc_vram_arena_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_VRAM_ARENA");
        if (!v || !v[0]) return true;
        return v[0] != '0';
    }();
    return on;
}

// Max async expert slots refilled per decode step on g.copy_stream (STRATA_NC_ARENA_REFILL_STEP, default 16)
static int nc_arena_refill_step() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_ARENA_REFILL_STEP");
        if (!v || !v[0]) return 16;
        const int n = std::atoi(v);
        return std::clamp(n, 0, 64);
    }();
    return val;
}

// Blocking refill burst immediately after prefill releases scratch or KV slots free
// (STRATA_NC_ARENA_REFILL_BURST, default -1 = refill all freed slots; 0 = async step-by-step only, >0 = N slots).
// Measured +4.2% decode step rate (95.3 tok/s) with 0.0% prefill penalty when paired with dynamic T-sized borrow.
static int nc_arena_refill_burst() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_ARENA_REFILL_BURST");
        if (!v || !v[0]) return -1;
        return std::atoi(v);
    }();
    return val;
}

// Optional cap on VRAM KV bundles before spilling to mapped host overflow (for stress testing; <0 = auto)
static int nc_arena_max_vram_bundles_override() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_ARENA_MAX_VRAM_BUNDLES");
        if (!v || !v[0]) return -1;
        return std::atoi(v);
    }();
    return val;
}

// Phase 10A pre-emptive prefill-to-decode working-set warming (STRATA_NC_PREFILL_WARM: 0=off, >0=max experts swapped at prefill end)
static int nc_prefill_warm_max() {
    static const int val = []() {
        const char* v = std::getenv("STRATA_NC_PREFILL_WARM");
        if (!v || !v[0]) return 0; // opt-in until A/B proven faster
        const int n = std::atoi(v);
        return std::clamp(n, 0, 256);
    }();
    return val;
}

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int TASK_PKT_RING = 64;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int idx_tile = IDX_TILE;
    static constexpr int ZC_MAX_T      = 6;
    static constexpr size_t ROUTER_IDS_OFF = 0;
    static constexpr size_t ROUTER_WTS_OFF = 512;
    static constexpr size_t ROUTER_LAT_OFF = 1024;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=8 DP4A)
    uint8_t*       d_act_q8_out = nullptr;   // secondary decode Q8_1 scratch for alias-free fused W1+ReLU2->Q8_1
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;
    size_t max_f32_io = 0;
    size_t max_f16_io = 0;
    int    moe_inter_cap = 0;
    size_t tracked_alloc_bytes = 0;
    size_t init_free_vram = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;
    uint8_t*    d_w2_repack_tmp = nullptr; // 1.67 MiB scratch for 3.5us GPU colmajor->rowmajor repack on copy_stream
    size_t      w2_repack_tmp_bytes = 0;

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    size_t         idx_topk_scratch_stride = 0;
    int            idx_topk_scratch_slots = 0;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + zero-copy coherent host packets for T<=6!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    uint8_t*        d_router_d2h_mapped = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    GpuTaskPacket*  d_task_pkt_mapped = nullptr;
    GpuGroupPacket* d_grp_pkt = nullptr;
    GpuGroupPacket* h_grp_pkt = nullptr;
    GpuGroupPacket* d_grp_pkt_mapped = nullptr;
    int             task_pkt_cur = 0;
    int             grp_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;
    cudaEvent_t     ev_h2d_groups = nullptr;
    cudaEvent_t     ev_emb_h2d = nullptr;
    bool            h2d_groups_pending = false;
    std::vector<GdpRollbackEntry*> d_gdp_rb_entries_slot;
    int                            n_gdp_rb_entries = 0;
    float*          h_latent_cpu_ring[CPU_OUT_RING] = {};
    float*          d_latent_cpu_mapped[CPU_OUT_RING] = {};
    cudaEvent_t     cpu_ring_ev[CPU_OUT_RING] = {};
    bool            cpu_ring_busy[CPU_OUT_RING] = {};
    int             cpu_ring_cur = 0;

    // Single-submission queue-ahead GPU<->CPU decode mailbox (Sprint 9B.2 / 9B.3)
    GpuExpertGroup*  d_mb_hot_groups = nullptr;
    int32_t*         d_mb_hot_toks = nullptr;
    float*           d_mb_hot_wts = nullptr;
    int32_t*         d_mb_hot_ngrp = nullptr;
    int32_t*         d_mb_n_cold = nullptr;
    float*           d_mb_w2_part = nullptr; // [MAX_PAIRS, L] zero-atomicAdd deterministic W2 partials (L2-resident)
    NcMailTokHot*    d_mb_tok_hot = nullptr; // per-token canonical hot task map for deterministic W2 reduction
    int              mb_n_layers = 0;
    NcMailLayerReq*  h_mb_req = nullptr;
    NcMailLayerReq*  d_mb_req = nullptr;
    NcMailLayerResp* h_mb_resp = nullptr;
    NcMailLayerResp* d_mb_resp = nullptr;
    NcMailControl*   h_mb_ctrl = nullptr;
    NcMailControl*   d_mb_ctrl = nullptr;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    static constexpr int CAND_MAX        = 1024;
    static constexpr int CAND_ID_STRIDE  = 1088; // 1024 candidates + 64 argmax scratch
    static constexpr int MAX_BATCH_SLOTS = 6;
    static constexpr int CAND_BATCH_CAP  = 8;    // supports both B<=6 batching & VT<=8 speculative verify sampling
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;
    int32_t*       h_argmax_id = nullptr;
    float*         h_argmax_val = nullptr;
    int32_t*       h_cand_cnt = nullptr;
    float*         h_cand_val = nullptr;
    int32_t*       h_cand_id = nullptr;

    // Phase 13B: 4-deep async PCIe staging ring for heavy prefill cold experts.
    // When Logical VRAM Arena is active, d_cold_stage is a dedicated transient slice inside prefill scratch
    // (separate from d_fp8_deq!), letting copy_stream overlap H2D with ALL mixer + shared FFN + resident MoE!
    static constexpr int COLD_STAGE_RING = 4;
    int             cold_stage_cap = 0;
    size_t          cold_stage_eb_bytes = 0;
    size_t          cold_stage_max_tasks = 0;
    size_t          cold_stage_max_groups = 0;
    uint8_t*        d_cold_stage = nullptr;
    uint8_t*        h_cold_stage[COLD_STAGE_RING] = {};
    GpuExpertGroup* d_staged_groups[COLD_STAGE_RING] = {};
    GpuExpertGroup* h_staged_groups[COLD_STAGE_RING] = {};
    int32_t*        d_staged_tok[COLD_STAGE_RING] = {};
    int32_t*        h_staged_tok[COLD_STAGE_RING] = {};
    float*          d_staged_wt[COLD_STAGE_RING] = {};
    float*          h_staged_wt[COLD_STAGE_RING] = {};
    cudaEvent_t     ev_deq_free = nullptr;
    cudaEvent_t     ev_cold_h2d[COLD_STAGE_RING] = {};
    cudaEvent_t     ev_cold_gpu_done[COLD_STAGE_RING] = {};
    bool            cold_h2d_pending[COLD_STAGE_RING] = {};
    bool            cold_gpu_pending[COLD_STAGE_RING] = {};

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    // Unified Logical VRAM Arena (Sprint 9B.4): single contiguous VRAM allocation shared by
    // bottom-up experts, transient prefill scratch, and top-down 4K 8-layer DSA KV bundles.
    static constexpr int ARENA_REFILL_RING = 16;
    struct ScratchPtrSet {
        float*          d_streams       = nullptr;
        __nv_bfloat16*  d_emb_in        = nullptr;
        __nv_bfloat16*  d_normed        = nullptr;
        __nv_bfloat16*  d_shortcut      = nullptr;
        __nv_bfloat16*  d_mixer_out     = nullptr;
        __nv_bfloat16*  d_ffn_in        = nullptr;
        __nv_bfloat16*  d_ffn_out       = nullptr;
        __nv_bfloat16*  d_shared_out    = nullptr;
        __nv_bfloat16*  d_routed_out    = nullptr;
        __nv_bfloat16*  d_final_h       = nullptr;
        __nv_bfloat16*  d_mtp_concat    = nullptr;
        __nv_bfloat16*  d_mtp_x         = nullptr;
        __nv_bfloat16*  d_mtp_res       = nullptr;
        __nv_bfloat16*  d_gdp_fused     = nullptr;
        __nv_bfloat16*  d_dsa_fused     = nullptr;
        __nv_bfloat16*  d_gdp_q         = nullptr;
        __nv_bfloat16*  d_gdp_k         = nullptr;
        __nv_bfloat16*  d_gdp_v         = nullptr;
        __nv_bfloat16*  d_gdp_q_c       = nullptr;
        __nv_bfloat16*  d_gdp_k_c       = nullptr;
        __nv_bfloat16*  d_gdp_v_c       = nullptr;
        __nv_bfloat16*  d_gdp_gate      = nullptr;
        __nv_bfloat16*  d_gdp_decay     = nullptr;
        __nv_bfloat16*  d_gdp_beta      = nullptr;
        __nv_bfloat16*  d_gdp_o         = nullptr;
        __nv_bfloat16*  d_gdp_onorm     = nullptr;
        __nv_bfloat16*  d_dsa_q         = nullptr;
        __nv_bfloat16*  d_dsa_k         = nullptr;
        __nv_bfloat16*  d_dsa_v         = nullptr;
        __nv_bfloat16*  d_dsa_o         = nullptr;
        __nv_bfloat16*  d_idx_qin       = nullptr;
        __nv_bfloat16*  d_idx_q         = nullptr;
        __nv_bfloat16*  d_idx_k         = nullptr;
        __nv_bfloat16*  d_idx_kn        = nullptr;
        __nv_bfloat16*  d_idx_w         = nullptr;
        float*          d_idx_scores    = nullptr;
        int             idx_tile        = IDX_TILE;
        int32_t*        d_idx_topk      = nullptr;
        float*          d_attn_split_o  = nullptr;
        float*          d_attn_split_ml = nullptr;
        __nv_bfloat16*  d_dense_inter   = nullptr;
        __nv_bfloat16*  d_shared_inter  = nullptr;
        float*          d_router_logits = nullptr;
        int32_t*        d_topk_ids      = nullptr;
        float*          d_topk_wts      = nullptr;
        __nv_bfloat16*  d_latent_in     = nullptr;
        float*          d_latent_in_f32 = nullptr;
        float*          d_latent_accum  = nullptr;
        float*          d_latent_cpu_in = nullptr;
        __nv_bfloat16*  d_latent_normed = nullptr;
        __nv_bfloat16*  d_moe_inter     = nullptr;
        int             moe_inter_cap   = 0;
        const uint8_t** d_w1_ptrs       = nullptr;
        const uint8_t** d_s1_ptrs       = nullptr;
        const uint8_t** d_w2_ptrs       = nullptr;
        const uint8_t** d_s2_ptrs       = nullptr;
        int32_t*        d_task_tok      = nullptr;
        float*          d_task_wt       = nullptr;
        GpuExpertGroup* d_groups        = nullptr;
        uint8_t*        d_moe_lat_q8    = nullptr;
        uint8_t*        d_moe_glat_q8   = nullptr;
        uint8_t*        d_moe_inter_q8  = nullptr;
        __nv_bfloat16*  d_fp8_deq       = nullptr;
        size_t          fp8_deq_elems   = 0;
        uint8_t*        d_cold_stage    = nullptr;
        GpuExpertGroup* d_staged_groups[COLD_STAGE_RING] = {};
        int32_t*        d_staged_tok[COLD_STAGE_RING]    = {};
        float*          d_staged_wt[COLD_STAGE_RING]     = {};
    };

    void capture_scratch(ScratchPtrSet& dst) const noexcept {
        dst.d_streams = d_streams; dst.d_emb_in = d_emb_in; dst.d_normed = d_normed;
        dst.d_shortcut = d_shortcut; dst.d_mixer_out = d_mixer_out;
        dst.d_ffn_in = d_ffn_in; dst.d_ffn_out = d_ffn_out;
        dst.d_shared_out = d_shared_out; dst.d_routed_out = d_routed_out;
        dst.d_final_h = d_final_h; dst.d_mtp_concat = d_mtp_concat;
        dst.d_mtp_x = d_mtp_x; dst.d_mtp_res = d_mtp_res;
        dst.d_gdp_fused = d_gdp_fused; dst.d_dsa_fused = d_dsa_fused;
        dst.d_gdp_q = d_gdp_q; dst.d_gdp_k = d_gdp_k; dst.d_gdp_v = d_gdp_v;
        dst.d_gdp_q_c = d_gdp_q_c; dst.d_gdp_k_c = d_gdp_k_c; dst.d_gdp_v_c = d_gdp_v_c;
        dst.d_gdp_gate = d_gdp_gate; dst.d_gdp_decay = d_gdp_decay; dst.d_gdp_beta = d_gdp_beta;
        dst.d_gdp_o = d_gdp_o; dst.d_gdp_onorm = d_gdp_onorm;
        dst.d_dsa_q = d_dsa_q; dst.d_dsa_k = d_dsa_k; dst.d_dsa_v = d_dsa_v; dst.d_dsa_o = d_dsa_o;
        dst.d_idx_qin = d_idx_qin; dst.d_idx_q = d_idx_q; dst.d_idx_k = d_idx_k;
        dst.d_idx_kn = d_idx_kn; dst.d_idx_w = d_idx_w;
        dst.d_idx_scores = d_idx_scores; dst.idx_tile = idx_tile; dst.d_idx_topk = d_idx_topk;
        dst.d_attn_split_o = d_attn_split_o; dst.d_attn_split_ml = d_attn_split_ml;
        dst.d_dense_inter = d_dense_inter; dst.d_shared_inter = d_shared_inter;
        dst.d_router_logits = d_router_logits; dst.d_topk_ids = d_topk_ids; dst.d_topk_wts = d_topk_wts;
        dst.d_latent_in = d_latent_in; dst.d_latent_in_f32 = d_latent_in_f32;
        dst.d_latent_accum = d_latent_accum; dst.d_latent_cpu_in = d_latent_cpu_in;
        dst.d_latent_normed = d_latent_normed; dst.d_moe_inter = d_moe_inter;
        dst.moe_inter_cap = moe_inter_cap;
        dst.d_w1_ptrs = d_w1_ptrs; dst.d_s1_ptrs = d_s1_ptrs; dst.d_w2_ptrs = d_w2_ptrs; dst.d_s2_ptrs = d_s2_ptrs;
        dst.d_task_tok = d_task_tok; dst.d_task_wt = d_task_wt; dst.d_groups = d_groups;
        dst.d_moe_lat_q8 = d_moe_lat_q8; dst.d_moe_glat_q8 = d_moe_glat_q8; dst.d_moe_inter_q8 = d_moe_inter_q8;
        dst.d_fp8_deq = d_fp8_deq; dst.fp8_deq_elems = fp8_deq_elems;
        dst.d_cold_stage = d_cold_stage;
        for (int i = 0; i < COLD_STAGE_RING; ++i) {
            dst.d_staged_groups[i] = d_staged_groups[i];
            dst.d_staged_tok[i]    = d_staged_tok[i];
            dst.d_staged_wt[i]     = d_staged_wt[i];
        }
    }

    void apply_scratch(const ScratchPtrSet& src) noexcept {
        d_streams = src.d_streams; d_emb_in = src.d_emb_in; d_normed = src.d_normed;
        d_shortcut = src.d_shortcut; d_mixer_out = src.d_mixer_out;
        d_ffn_in = src.d_ffn_in; d_ffn_out = src.d_ffn_out;
        d_shared_out = src.d_shared_out; d_routed_out = src.d_routed_out;
        d_final_h = src.d_final_h; d_mtp_concat = src.d_mtp_concat;
        d_mtp_x = src.d_mtp_x; d_mtp_res = src.d_mtp_res;
        d_gdp_fused = src.d_gdp_fused; d_dsa_fused = src.d_dsa_fused;
        d_gdp_q = src.d_gdp_q; d_gdp_k = src.d_gdp_k; d_gdp_v = src.d_gdp_v;
        d_gdp_q_c = src.d_gdp_q_c; d_gdp_k_c = src.d_gdp_k_c; d_gdp_v_c = src.d_gdp_v_c;
        d_gdp_gate = src.d_gdp_gate; d_gdp_decay = src.d_gdp_decay; d_gdp_beta = src.d_gdp_beta;
        d_gdp_o = src.d_gdp_o; d_gdp_onorm = src.d_gdp_onorm;
        d_dsa_q = src.d_dsa_q; d_dsa_k = src.d_dsa_k; d_dsa_v = src.d_dsa_v; d_dsa_o = src.d_dsa_o;
        d_idx_qin = src.d_idx_qin; d_idx_q = src.d_idx_q; d_idx_k = src.d_idx_k;
        d_idx_kn = src.d_idx_kn; d_idx_w = src.d_idx_w;
        d_idx_scores = src.d_idx_scores; idx_tile = src.idx_tile; d_idx_topk = src.d_idx_topk;
        d_attn_split_o = src.d_attn_split_o; d_attn_split_ml = src.d_attn_split_ml;
        d_dense_inter = src.d_dense_inter; d_shared_inter = src.d_shared_inter;
        d_router_logits = src.d_router_logits; d_topk_ids = src.d_topk_ids; d_topk_wts = src.d_topk_wts;
        d_latent_in = src.d_latent_in; d_latent_in_f32 = src.d_latent_in_f32;
        d_latent_accum = src.d_latent_accum; d_latent_cpu_in = src.d_latent_cpu_in;
        d_latent_normed = src.d_latent_normed; d_moe_inter = src.d_moe_inter;
        moe_inter_cap = src.moe_inter_cap;
        d_w1_ptrs = src.d_w1_ptrs; d_s1_ptrs = src.d_s1_ptrs; d_w2_ptrs = src.d_w2_ptrs; d_s2_ptrs = src.d_s2_ptrs;
        d_task_tok = src.d_task_tok; d_task_wt = src.d_task_wt; d_groups = src.d_groups;
        d_moe_lat_q8 = src.d_moe_lat_q8; d_moe_glat_q8 = src.d_moe_glat_q8; d_moe_inter_q8 = src.d_moe_inter_q8;
        d_fp8_deq = src.d_fp8_deq; fp8_deq_elems = src.fp8_deq_elems;
        d_cold_stage = src.d_cold_stage;
        for (int i = 0; i < COLD_STAGE_RING; ++i) {
            d_staged_groups[i] = src.d_staged_groups[i];
            d_staged_tok[i]    = src.d_staged_tok[i];
            d_staged_wt[i]     = src.d_staged_wt[i];
        }
    }

    struct ArenaBundleOwner {
        int slot = -1;
        int page = -1;
    };
    struct ArenaEvictedExp {
        int moe_idx = -1;
        int expert  = -1;
    };
    struct ArenaRefillOp {
        uint8_t*    h_buf     = nullptr;
        cudaEvent_t ev        = nullptr;
        bool        in_flight = false;
        int         moe_idx   = -1;
        int         expert    = -1;
        int         gslot     = -1;
    };

    bool          arena_active = false;
    uint8_t*      d_arena = nullptr;
    size_t        arena_bytes = 0;
    size_t        arena_slot_stride = 0;
    int           arena_total_slots = 0;
    int           arena_min_exp_slots = 0;
    int           arena_exp_limit = 0;          // active global slots are [0 .. arena_exp_limit - 1]
    size_t        arena_page_bytes = 0;
    size_t        arena_bundle_bytes = 0;
    int           arena_kv_bundles_hwm = 0;
    int           arena_host_overflow_bundles = 0;
    bool          arena_prefill_borrowed = false;
    size_t        arena_prefill_base = 0;
    int           arena_prefill_T_last = 0;
    size_t        prefill_scratch_bytes = 0;
    int           prefill_Tmax = 0;
    int           prefill_Tmix = 0;
    int           prefill_Temb = 0;
    int           prefill_inter_tasks = 0;
    int           prefill_moe_inter_cap = 0;
    bool          prefill_has_kq_moe = false;
    bool          prefill_has_mtp = false;
    size_t        prefill_fp8_deq_elems = 0;
    ScratchPtrSet dec_scratch;
    cudaEvent_t   ev_arena_prefill_done = nullptr;

    std::vector<MoeLayerWeights*> arena_moes;
    std::vector<int16_t>          arena_slot_layer;
    std::vector<int16_t>          arena_slot_exp;
    std::vector<uint64_t>         arena_slot_lru;
    std::vector<int>              arena_free_slots;
    std::vector<ArenaEvictedExp>  arena_evicted_stack;
    std::vector<ArenaBundleOwner> arena_bundle_owner;
    ArenaRefillOp                 arena_refill[ARENA_REFILL_RING];

    uint8_t* arena_bundle_ptr(int b) const noexcept {
        return d_arena + arena_bytes - (size_t)(b + 1) * arena_bundle_bytes;
    }
    size_t arena_kv_base_off() const noexcept {
        return arena_bytes - (size_t)arena_kv_bundles_hwm * arena_bundle_bytes;
    }
    int arena_max_exp_slots_now() const noexcept {
        if (!arena_active || arena_slot_stride == 0) return 0;
        const size_t limit_b = arena_prefill_borrowed ? arena_prefill_base : arena_kv_base_off();
        return (int)(limit_b / arena_slot_stride);
    }
    int arena_max_vram_bundles() const noexcept {
        if (!arena_active || arena_bundle_bytes == 0) return 0;
        const size_t keep_b = (size_t)arena_min_exp_slots * arena_slot_stride + prefill_scratch_bytes + 512u;
        int cap = (arena_bytes > keep_b) ? (int)((arena_bytes - keep_b) / arena_bundle_bytes) : 0;
        const int ov = nc_arena_max_vram_bundles_override();
        if (ov >= 0 && ov < cap) cap = ov;
        return cap;
    }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(bytes / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        tracked_alloc_bytes += bytes;
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < ARENA_REFILL_RING; ++i) {
            if (arena_refill[i].ev)    { cudaEventDestroy(arena_refill[i].ev); arena_refill[i].ev = nullptr; }
            if (arena_refill[i].h_buf) { cudaFreeHost(arena_refill[i].h_buf); arena_refill[i].h_buf = nullptr; }
            arena_refill[i].in_flight = false;
            arena_refill[i].moe_idx = arena_refill[i].expert = arena_refill[i].gslot = -1;
        }
        if (ev_arena_prefill_done) { cudaEventDestroy(ev_arena_prefill_done); ev_arena_prefill_done = nullptr; }
        arena_active = false;
        d_arena = nullptr;
        arena_bytes = arena_slot_stride = arena_page_bytes = arena_bundle_bytes = 0;
        arena_total_slots = arena_min_exp_slots = arena_exp_limit = 0;
        arena_kv_bundles_hwm = arena_host_overflow_bundles = 0;
        arena_prefill_borrowed = false;
        arena_prefill_base = prefill_scratch_bytes = 0;
        arena_moes.clear();
        arena_slot_layer.clear();
        arena_slot_exp.clear();
        arena_slot_lru.clear();
        arena_free_slots.clear();
        arena_evicted_stack.clear();
        arena_bundle_owner.clear();
        for (int i = 0; i < COLD_STAGE_RING; ++i) {
            if (ev_cold_h2d[i])      { cudaEventDestroy(ev_cold_h2d[i]); ev_cold_h2d[i] = nullptr; }
            if (ev_cold_gpu_done[i]) { cudaEventDestroy(ev_cold_gpu_done[i]); ev_cold_gpu_done[i] = nullptr; }
            if (h_cold_stage[i])     { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_staged_groups[i])  { cudaFreeHost(h_staged_groups[i]); h_staged_groups[i] = nullptr; }
            if (h_staged_tok[i])     { cudaFreeHost(h_staged_tok[i]); h_staged_tok[i] = nullptr; }
            if (h_staged_wt[i])      { cudaFreeHost(h_staged_wt[i]); h_staged_wt[i] = nullptr; }
            d_staged_groups[i] = nullptr; d_staged_tok[i] = nullptr; d_staged_wt[i] = nullptr;
            cold_h2d_pending[i] = false;
            cold_gpu_pending[i] = false;
        }
        d_cold_stage = nullptr;
        if (ev_deq_free) { cudaEventDestroy(ev_deq_free); ev_deq_free = nullptr; }
        cold_stage_cap = 0;
        cold_stage_eb_bytes = 0;
        cold_stage_max_tasks = 0;
        cold_stage_max_groups = 0;
        d_w2_repack_tmp = nullptr;
        w2_repack_tmp_bytes = 0;
        tracked_alloc_bytes = 0;
        init_free_vram = 0;
        moe_inter_cap = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_grp_pkt);
        free_host(h_router_d2h);
        free_host(h_argmax_id);
        free_host(h_argmax_val);
        free_host(h_cand_cnt);
        free_host(h_cand_val);
        free_host(h_cand_id);
        free_host(h_mb_req);
        free_host(h_mb_resp);
        free_host(h_mb_ctrl);
        d_mb_req = nullptr;
        d_mb_resp = nullptr;
        d_mb_ctrl = nullptr;
        d_mb_hot_groups = nullptr;
        d_mb_hot_toks = nullptr;
        d_mb_hot_wts = nullptr;
        d_mb_hot_ngrp = nullptr;
        d_mb_n_cold = nullptr;
        d_mb_w2_part = nullptr;
        d_mb_tok_hot = nullptr;
        d_act_q8 = nullptr;
        d_act_q8_out = nullptr;
        mb_n_layers = 0;
        d_router_d2h_mapped = nullptr;
        d_task_pkt_mapped = nullptr;
        d_grp_pkt_mapped = nullptr;
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            d_latent_cpu_mapped[i] = nullptr;
            cpu_ring_busy[i] = false;
        }
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        if (ev_emb_h2d) { cudaEventDestroy(ev_emb_h2d); ev_emb_h2d = nullptr; }
        h2d_groups_pending = false;
        d_gdp_rb_entries_slot.clear();
        n_gdp_rb_entries = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    int max_ctx = 0;
    uint64_t model_fingerprint = 0;
    int decode_promos_this_step = 0;
    int step_promo_cap = 1;
    int promo_layer_cursor = 0;
    int promo_layer_seen = 0;
    bool in_spec_step = false;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    int arena_repack_L = 0;
    int arena_repack_I = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    std::vector<std::vector<GdpState>> extra_gdp_states; // slots 1..parallel_slots-1
    std::vector<std::vector<DsaCache>> extra_dsa_caches; // slots 1..parallel_slots-1
    MtpWeights mtp;

    GdpState& gdp_state_of(int slot, int gdp_idx) {
        return (slot <= 0) ? gdp_states[(size_t)gdp_idx]
                           : extra_gdp_states[(size_t)(slot - 1)][(size_t)gdp_idx];
    }
    DsaCache& dsa_cache_of(int slot, int dsa_idx) {
        return (slot <= 0) ? dsa_caches[(size_t)dsa_idx]
                           : extra_dsa_caches[(size_t)(slot - 1)][(size_t)dsa_idx];
    }

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    int       emb_stage_owner_gpu = -1;
    float*    h_streams_bridge = nullptr;  // pinned

    void sync_emb_stage() {
        if (emb_stage_owner_gpu >= 0 && emb_stage_owner_gpu < (int)gpus.size()) {
            auto& go = gpus[(size_t)emb_stage_owner_gpu];
            if (go.ev_emb_h2d) {
                cudaSetDevice(go.dev_id);
                cudaEventSynchronize(go.ev_emb_h2d);
            }
            emb_stage_owner_gpu = -1;
        }
    }
    void record_emb_stage(int gpu_slot) {
        if (gpu_slot >= 0 && gpu_slot < (int)gpus.size() && gpus[(size_t)gpu_slot].ev_emb_h2d) {
            cudaEventRecord(gpus[(size_t)gpu_slot].ev_emb_h2d, gpus[(size_t)gpu_slot].stream);
            emb_stage_owner_gpu = gpu_slot;
        }
    }
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool defer_prefill_release = false;
    int  suffix_owner_slot = 0;
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling

    __nv_bfloat16* saved_last_h_of(GpuCtx& gl, int slot, int H) const noexcept {
        const int s = (slot >= 0) ? slot : 0;
        return gl.d_saved_last_h + (size_t)s * (size_t)H;
    }
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    int mix_chunk = 0; // STRATA_NC_MIX_CHUNK: prefill sub-chunk for mixer / dense FFN / shared expert (0 = whole chunk)
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    // ---- Low-perturbation GPU+CPU stage profiler (--profile-stages, zero overhead when off) ----
    enum class ProfStage : int {
        WideRes = 0,
        GdpLinear,
        GdpConvRec,
        DsaLinear,
        DsaIdxAttn,
        DenseFfn,
        MoeRouter,
        MoeShared,
        MoeGpuExp,
        MoeLatentOut,
        LmHead,
        MtpDraft,
        MtpCatchup,
        MtpRollback,
        COUNT
    };
    struct StageProfiler {
        static constexpr int MAX_SPANS = 4096;
        bool enabled = false;
        bool in_mtp = false;
        int  dev_id = -1;
        cudaEvent_t ev_a[MAX_SPANS] = {};
        cudaEvent_t ev_b[MAX_SPANS] = {};
        int         ev_stage[MAX_SPANS] = {};
        int         n_spans = 0;

        double gpu_ms[(int)ProfStage::COUNT] = {};
        uint64_t gpu_calls[(int)ProfStage::COUNT] = {};

        double cpu_ev_router_wait_ms = 0.0;
        double cpu_plan_ms = 0.0;
        double cpu_worker_compute_ms = 0.0;
        double cpu_worker_merge_ms = 0.0;
        double cpu_exposed_wait_ms = 0.0;
        double cpu_final_sync_ms = 0.0;
        double total_wall_ms = 0.0;
        uint64_t n_calls = 0;
        uint64_t n_tokens = 0;

        // Hit-rate breakdown: 0=prefill(T>6), 1=decode(T==1), 2=verify(2<=T<=6), 3=mtp
        uint64_t hits[4] = {};
        uint64_t lookups[4] = {};
        // GPU grouped MoE group-size histogram: [1-7], [8-16], [17-32], [33-64], [>64]
        uint64_t gpu_grp_hist[5] = {};
        uint64_t cpu_groups = 0;
        uint64_t cpu_distinct_exps = 0;
        uint64_t cpu_tasks = 0;
        uint64_t cpu_distinct_bytes = 0;
        uint64_t cpu_capped_bytes = 0;
        uint64_t staged_exps = 0;
        uint64_t staged_tasks = 0;

        void init(int device_id, bool on) {
            destroy();
            enabled = on;
            dev_id = device_id;
            if (!enabled || dev_id < 0) return;
            cudaSetDevice(dev_id);
            for (int i = 0; i < MAX_SPANS; ++i) {
                cudaEventCreate(&ev_a[i]);
                cudaEventCreate(&ev_b[i]);
            }
            reset();
        }
        void destroy() {
            if (dev_id >= 0 && ev_a[0] != nullptr) {
                cudaSetDevice(dev_id);
                for (int i = 0; i < MAX_SPANS; ++i) {
                    if (ev_a[i]) { cudaEventDestroy(ev_a[i]); ev_a[i] = nullptr; }
                    if (ev_b[i]) { cudaEventDestroy(ev_b[i]); ev_b[i] = nullptr; }
                }
            }
            n_spans = 0;
            enabled = false;
            dev_id = -1;
        }
        void reset() {
            n_spans = 0;
            in_mtp = false;
            for (int i = 0; i < (int)ProfStage::COUNT; ++i) { gpu_ms[i] = 0.0; gpu_calls[i] = 0; }
            cpu_ev_router_wait_ms = cpu_plan_ms = cpu_worker_compute_ms = cpu_worker_merge_ms = 0.0;
            cpu_exposed_wait_ms = cpu_final_sync_ms = total_wall_ms = 0.0;
            n_calls = n_tokens = 0;
            for (int i = 0; i < 4; ++i) { hits[i] = lookups[i] = 0; }
            for (int i = 0; i < 5; ++i) gpu_grp_hist[i] = 0;
            cpu_groups = cpu_distinct_exps = cpu_tasks = cpu_distinct_bytes = cpu_capped_bytes = 0;
            staged_exps = staged_tasks = 0;
        }
        int begin_gpu(ProfStage st, int g_dev_id, cudaStream_t stream, bool allow_in_mtp = false) {
            if (!enabled || (in_mtp && !allow_in_mtp) || g_dev_id != dev_id || n_spans >= MAX_SPANS) return -1;
            int idx = n_spans++;
            ev_stage[idx] = (int)st;
            cudaEventRecord(ev_a[idx], stream);
            return idx;
        }
        void end_gpu(int idx, cudaStream_t stream) {
            if (idx >= 0) cudaEventRecord(ev_b[idx], stream);
        }
        void drain_gpu() {
            if (!enabled || n_spans == 0) return;
            for (int i = 0; i < n_spans; ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev_a[i], ev_b[i]) == cudaSuccess) {
                    gpu_ms[ev_stage[i]] += (double)ms;
                    gpu_calls[ev_stage[i]] += 1;
                }
            }
            n_spans = 0;
        }
        void print(const char* label) const {
            if (!enabled) return;
            static const char* kNames[(int)ProfStage::COUNT] = {
                "WideRes", "GdpLinear", "GdpConvRec", "DsaLinear", "DsaIdxAttn",
                "DenseFfn", "MoeRouter", "MoeShared", "MoeGpuExp", "MoeLatentOut",
                "LmHead", "MtpDraft", "MtpCatchup", "MtpRollback"
            };
            double gpu_sum = 0.0;
            for (int i = 0; i < (int)ProfStage::COUNT; ++i) gpu_sum += gpu_ms[i];
            const double denom = (n_calls > 0) ? (double)n_calls : 1.0;
            std::fprintf(stderr, "\n[prof:%s] calls=%llu tokens=%llu wall=%.2f ms (%.3f ms/call) | GPU sum=%.2f ms (%.3f ms/call) | host/WDDM gap=%.2f ms (%.3f ms/call)\n",
                         label ? label : "RUN",
                         (unsigned long long)n_calls, (unsigned long long)n_tokens,
                         total_wall_ms, total_wall_ms / denom,
                         gpu_sum, gpu_sum / denom,
                         total_wall_ms - gpu_sum, (total_wall_ms - gpu_sum) / denom);
            std::fprintf(stderr, "  GPU stage         |  total ms | ms/call |  %%GPU |  calls\n");
            for (int i = 0; i < (int)ProfStage::COUNT; ++i) {
                if (gpu_calls[i] == 0) continue;
                std::fprintf(stderr, "  %-17s | %9.2f | %7.3f | %4.1f%% | %6llu\n",
                             kNames[i], gpu_ms[i], gpu_ms[i] / denom,
                             gpu_sum > 0.0 ? (100.0 * gpu_ms[i] / gpu_sum) : 0.0,
                             (unsigned long long)gpu_calls[i]);
            }
            std::fprintf(stderr, "  CPU timings (ms): ev_router_wait=%.2f (%.3f/call) | plan+h2d=%.2f | pool_compute=%.2f | pool_merge=%.2f | exposed_wait=%.2f | final_sync=%.2f\n",
                         cpu_ev_router_wait_ms, cpu_ev_router_wait_ms / denom,
                         cpu_plan_ms, cpu_worker_compute_ms, cpu_worker_merge_ms,
                         cpu_exposed_wait_ms, cpu_final_sync_ms);
            static const char* kBuckets[4] = {"prefill", "decode", "verify", "mtp"};
            std::fprintf(stderr, "  VRAM hit%%:");
            for (int i = 0; i < 4; ++i) {
                if (lookups[i] > 0) {
                    std::fprintf(stderr, " %s=%.1f%%(%llu/%llu)", kBuckets[i],
                                 100.0 * (double)hits[i] / (double)lookups[i],
                                 (unsigned long long)hits[i], (unsigned long long)lookups[i]);
                }
            }
            std::fprintf(stderr, "\n  GPU group hist: [1-7]=%llu [8-16]=%llu [17-32]=%llu [33-64]=%llu [>64]=%llu\n",
                         (unsigned long long)gpu_grp_hist[0], (unsigned long long)gpu_grp_hist[1],
                         (unsigned long long)gpu_grp_hist[2], (unsigned long long)gpu_grp_hist[3],
                         (unsigned long long)gpu_grp_hist[4]);
            if (cpu_tasks > 0 || staged_exps > 0) {
                std::fprintf(stderr, "  CPU cold MoE: tasks=%llu distinct_exps=%llu groups=%llu | distinct=%.2f GB capped=%.2f GB (%.2fx) | PCIe-staged: exps=%llu tasks=%llu\n",
                             (unsigned long long)cpu_tasks, (unsigned long long)cpu_distinct_exps,
                             (unsigned long long)cpu_groups,
                             (double)cpu_distinct_bytes / 1e9, (double)cpu_capped_bytes / 1e9,
                             cpu_distinct_bytes > 0 ? ((double)cpu_capped_bytes / (double)cpu_distinct_bytes) : 1.0,
                             (unsigned long long)staged_exps, (unsigned long long)staged_tasks);
            }
            std::fflush(stderr);
        }
    } prof;

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_trunk_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || (int)ne != n_exp) return false;
        const bool is_v1 = (std::memcmp(magic, "NCEPROF1", 8) == 0 && (int)nl == n_trunk_layers);
        const bool is_v2 = (std::memcmp(magic, "NCEPROF2", 8) == 0 && (int)nl == n_trunk_layers + 1);
        if (!is_v1 && !is_v2) return false;
        out.assign((size_t)(n_trunk_layers + 1) * (size_t)n_exp, 0);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)((size_t)nl * (size_t)n_exp * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_trunk_layers, int n_exp, const std::vector<uint64_t>& data) {
        const int total_layers = n_trunk_layers + 1;
        if (path.empty() || data.size() != (size_t)total_layers * (size_t)n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '2'};
            uint32_t nl = (uint32_t)total_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        int mtp_ring_rows = 0; // >0 => self-contained snapshot of bounded MTP KV ring [0..mtp_ring_rows)
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
        std::vector<uint8_t> mtp_ring_k;
        std::vector<uint8_t> mtp_ring_v;
        std::vector<uint8_t> mtp_ring_ik;
        std::vector<uint8_t> mtp_ring_isc;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t idx_row_b = (dc.idx_kv_type == NcIdxKvType::Q8_0)
            ? (size_t)cfg.dsa_head_dim
            : ((size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, idx_row_b, gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        if (dc.idx_kv_type == NcIdxKvType::Q8_0) {
            const size_t sc_row_b = (size_t)(cfg.dsa_head_dim / 32) * sizeof(__half);
            const int64_t cs = kv_chunks_for_bytes(tokens, sc_row_b, gran);
            if (!dc.idx_sc_vmm.map_range(0, cs, take_fn)) {
                err = "Elastic KV (idx_scale) out of VRAM on GPU " + std::to_string(g.dev_id) +
                      " at " + std::to_string(tokens) + " tokens";
                return false;
            }
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err,
                         int ring_win = 0, bool paged_arena = false) {
        dc.kv_type     = opts.kv_type;
        dc.idx_kv_type = opts.idx_kv_type;
        const bool use_ring = (ring_win > 0 && ring_win + 7 <= opts.max_ctx);
        const int alloc_toks = use_ring ? (ring_win + 7) : opts.max_ctx;
        dc.max_tokens  = alloc_toks;
        dc.ring_window = use_ring ? ring_win : 0;
        dc.paged       = false;
        if (paged_arena && !use_ring) {
            dc.paged = true;
            dc.max_pages = (opts.max_ctx + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS;
            dc.num_pages = 0;
            nc_dsa_compute_page_layout(cfg.head_dim, cfg.dsa_head_dim, dc.kv_type, dc.idx_kv_type,
                                       dc.off_v, dc.off_ik, dc.off_isc, dc.page_bytes);
            dc.h_page_ptrs.assign((size_t)dc.max_pages, nullptr);
            dc.h_page_host_ptrs.assign((size_t)dc.max_pages, nullptr);
            dc.page_vram_bundle.assign((size_t)dc.max_pages, -1);
            if (!(dc.d_page_ptrs = g.dev_alloc<uint8_t*>((size_t)dc.max_pages, err))) return false;
            NC_CUDA_CHECK(cudaMemset(dc.d_page_ptrs, 0, (size_t)dc.max_pages * sizeof(uint8_t*)));
            NC_CUDA_CHECK(cudaMallocHost(&dc.h_page_ptrs_pinned, (size_t)dc.max_pages * sizeof(uint8_t*)));
            std::memset(dc.h_page_ptrs_pinned, 0, (size_t)dc.max_pages * sizeof(uint8_t*));
            return true;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t idx_row_b = (dc.idx_kv_type == NcIdxKvType::Q8_0)
            ? (size_t)cfg.dsa_head_dim
            : ((size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
        const size_t idx_sc_row_b = (dc.idx_kv_type == NcIdxKvType::Q8_0)
            ? ((size_t)(cfg.dsa_head_dim / 32) * sizeof(__half))
            : 0u;
        if (!opts.elastic || use_ring) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)alloc_toks * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)alloc_toks * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>((size_t)alloc_toks * idx_row_b, err))) return false;
            if (dc.idx_kv_type == NcIdxKvType::Q8_0) {
                if (!(dc.idx_k_scale = g.dev_alloc<__half>((size_t)alloc_toks * (size_t)(cfg.dsa_head_dim / 32), err))) return false;
            } else {
                dc.idx_k_scale = nullptr;
            }
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * idx_row_b) ||
            (dc.idx_kv_type == NcIdxKvType::Q8_0 && !dc.idx_sc_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * idx_sc_row_b))) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<void*>(dc.idx_vmm.base());
        dc.idx_k_scale = (dc.idx_kv_type == NcIdxKvType::Q8_0) ? reinterpret_cast<__half*>(dc.idx_sc_vmm.base()) : nullptr;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, 0, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    // ---- Sprint 9B.4 Unified Logical VRAM Arena Helpers ----
    static size_t arena_layout_prefill_scratch(uint8_t* base, GpuCtx::ScratchPtrSet& out,
                                               const GpuCtx& g, const NcConfig& cfg, int max_ctx_lim,
                                               int T_req = 0, int kv_req = 0) noexcept {
        out = GpuCtx::ScratchPtrSet{};
        size_t off = 0;
        auto bump = [&](size_t bytes) -> uint8_t* {
            off = (off + 255u) & ~size_t(255u);
            uint8_t* p = base ? (base + off) : nullptr;
            off += bytes;
            return p;
        };
        auto alloc_t = [&](auto*& ptr, size_t count) {
            using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            ptr = reinterpret_cast<Elem*>(bump(count * sizeof(Elem)));
        };
        const int Tmax = (T_req > 0) ? std::clamp(T_req, 16, g.prefill_Tmax) : g.prefill_Tmax;
        const int Tmix = std::min(Tmax, g.prefill_Tmix);
        const int Temb = std::min(Tmax, g.prefill_Temb);
        const int kv_lim = (kv_req > 0)
            ? std::clamp(std::max(kv_req, std::min(max_ctx_lim, 4096)), 256, max_ctx_lim)
            : max_ctx_lim;
        const int H = cfg.dim;
        const int R = cfg.num_residuals;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int K = cfg.num_experts_per_tok;

        alloc_t(out.d_streams,    (size_t)Tmax * R * H);
        alloc_t(out.d_emb_in,     (size_t)Temb * H);
        alloc_t(out.d_normed,     (size_t)Tmix * H);
        alloc_t(out.d_shortcut,   (size_t)Tmax * H);
        alloc_t(out.d_mixer_out,  (size_t)Tmix * H);
        alloc_t(out.d_ffn_in,     (size_t)Tmix * H);
        alloc_t(out.d_ffn_out,    (size_t)Tmix * H);
        alloc_t(out.d_shared_out, (size_t)Tmax * H);
        alloc_t(out.d_routed_out, (size_t)Tmax * H);
        alloc_t(out.d_final_h,    (size_t)Tmax * H);
        if (g.prefill_has_mtp) {
            alloc_t(out.d_mtp_concat, (size_t)Tmix * 2 * H);
            alloc_t(out.d_mtp_x,      (size_t)Tmix * H);
            alloc_t(out.d_mtp_res,    (size_t)Tmix * H);
        }

        const int gdp_fused_dim = cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim() + cfg.gdp_o_dim()
                                + cfg.gdp_n_v_heads + cfg.gdp_n_v_heads * cfg.gdp_num_householder;
        const int dsa_fused_dim = cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim
                                + cfg.dsa_head_dim + cfg.dsa_n_heads;
        alloc_t(out.d_gdp_fused, (size_t)Tmix * gdp_fused_dim);
        alloc_t(out.d_dsa_fused, (size_t)Tmix * dsa_fused_dim);
        alloc_t(out.d_gdp_q,     (size_t)Tmix * cfg.gdp_q_dim());
        alloc_t(out.d_gdp_k,     (size_t)Tmix * cfg.gdp_k_dim());
        alloc_t(out.d_gdp_v,     (size_t)Tmix * cfg.gdp_v_dim());
        alloc_t(out.d_gdp_q_c,   (size_t)Tmix * cfg.gdp_q_dim());
        alloc_t(out.d_gdp_k_c,   (size_t)Tmix * cfg.gdp_k_dim());
        alloc_t(out.d_gdp_v_c,   (size_t)Tmix * cfg.gdp_v_dim());
        alloc_t(out.d_gdp_gate,  (size_t)Tmix * cfg.gdp_o_dim());
        alloc_t(out.d_gdp_decay, (size_t)Tmix * cfg.gdp_n_v_heads);
        alloc_t(out.d_gdp_beta,  (size_t)Tmix * cfg.gdp_n_v_heads * cfg.gdp_num_householder);
        alloc_t(out.d_gdp_o,     (size_t)Tmix * cfg.gdp_o_dim());
        alloc_t(out.d_gdp_onorm, (size_t)Tmix * cfg.gdp_o_dim());

        alloc_t(out.d_dsa_q,    (size_t)Tmix * cfg.n_heads * cfg.head_dim);
        alloc_t(out.d_dsa_k,    (size_t)Tmix * cfg.head_dim);
        alloc_t(out.d_dsa_v,    (size_t)Tmix * cfg.head_dim);
        alloc_t(out.d_dsa_o,    (size_t)Tmix * cfg.n_heads * cfg.head_dim);
        alloc_t(out.d_idx_qin,  (size_t)Tmix * H);
        alloc_t(out.d_idx_q,    (size_t)Tmix * cfg.dsa_n_heads * cfg.dsa_head_dim);
        alloc_t(out.d_idx_k,    (size_t)Tmix * cfg.dsa_head_dim);
        alloc_t(out.d_idx_kn,   (size_t)Tmix * cfg.dsa_head_dim);
        alloc_t(out.d_idx_w,    (size_t)Tmix * cfg.dsa_n_heads);
        // Phase 13C: dynamic IDX_TILE capped to <=64 MiB (16M floats): 256 at <=64K (8x fewer launches,
        // 100% CU fill on k_dsa_radix_topk!), 128 at 128K, 64 at 256K, 32 at 512K (0 extra 512K VRAM).
        const int ov_tile = nc_idx_tile_override();
        const int auto_tile = std::max(32, std::min(256, (int)((16777216u / (size_t)kv_lim) & ~size_t(31u))));
        const int want_tile = (ov_tile > 0) ? ov_tile : auto_tile;
        const size_t idx_tile_rows = (size_t)std::max(1, std::min(Tmix, want_tile));
        out.idx_tile = (int)idx_tile_rows;
        alloc_t(out.d_idx_scores,    idx_tile_rows * (size_t)kv_lim);
        alloc_t(out.d_idx_topk,      (size_t)Tmix * cfg.dsa_topk);
        const size_t max_split_slots = std::max<size_t>((size_t)Tmix, 64u);
        alloc_t(out.d_attn_split_o,  max_split_slots * cfg.n_heads * cfg.head_dim);
        alloc_t(out.d_attn_split_ml, max_split_slots * cfg.n_heads * 2);

        alloc_t(out.d_dense_inter,   (size_t)Tmix * cfg.hidden_dim);
        alloc_t(out.d_shared_inter,  (size_t)Tmix * I);
        alloc_t(out.d_router_logits, (size_t)Tmax * cfg.num_experts);
        alloc_t(out.d_topk_ids,      (size_t)Tmax * K);
        alloc_t(out.d_topk_wts,      (size_t)Tmax * K);
        alloc_t(out.d_latent_in,     (size_t)Tmax * L);
        alloc_t(out.d_latent_in_f32, (size_t)Tmax * L);
        alloc_t(out.d_latent_accum,  (size_t)Tmax * L);
        alloc_t(out.d_latent_cpu_in, (size_t)Tmax * L);
        alloc_t(out.d_latent_normed, (size_t)Tmax * L);
        const int inter_tasks = (g.prefill_moe_inter_cap > 0)
            ? std::min(Tmax * K, g.prefill_moe_inter_cap)
            : std::min(Tmax * K, g.prefill_inter_tasks);
        alloc_t(out.d_moe_inter,     (size_t)inter_tasks * I);
        out.moe_inter_cap = (g.prefill_moe_inter_cap > 0) ? inter_tasks : 0;

        alloc_t(out.d_w1_ptrs,  (size_t)Tmax * K);
        alloc_t(out.d_s1_ptrs,  (size_t)Tmax * K);
        alloc_t(out.d_w2_ptrs,  (size_t)Tmax * K);
        alloc_t(out.d_s2_ptrs,  (size_t)Tmax * K);
        alloc_t(out.d_task_tok, (size_t)Tmax * K);
        alloc_t(out.d_task_wt,  (size_t)Tmax * K);
        alloc_t(out.d_groups,   (size_t)Tmax * K);
        if (g.prefill_has_kq_moe) {
            alloc_t(out.d_moe_lat_q8,   (size_t)Tmax * nc_act_img_col_bytes(L));
            alloc_t(out.d_moe_glat_q8,  (size_t)Tmax * K * nc_act_img_col_bytes(L));
            alloc_t(out.d_moe_inter_q8, (size_t)Tmax * K * nc_act_img_col_bytes(I));
        }
        if (g.prefill_fp8_deq_elems > 0) {
            alloc_t(out.d_fp8_deq, g.prefill_fp8_deq_elems);
            out.fp8_deq_elems = g.prefill_fp8_deq_elems;
        }
        if (g.cold_stage_cap > 0 && g.cold_stage_max_tasks > 0) {
            if (Tmax >= 256 && g.cold_stage_eb_bytes > 0) {
                alloc_t(out.d_cold_stage, (size_t)GpuCtx::COLD_STAGE_RING * (size_t)g.cold_stage_cap * g.cold_stage_eb_bytes);
            }
            const size_t stg_tasks = std::min<size_t>((size_t)Tmax * (size_t)K, g.cold_stage_max_tasks);
            for (int ri = 0; ri < GpuCtx::COLD_STAGE_RING; ++ri) {
                alloc_t(out.d_staged_groups[ri], stg_tasks);
                alloc_t(out.d_staged_tok[ri],    stg_tasks);
                alloc_t(out.d_staged_wt[ri],     stg_tasks);
            }
        }
        return (off + 255u) & ~size_t(255u);
    }

    static void touch_slot_lru(GpuCtx& g, MoeLayerWeights& m, int sl) noexcept {
        if (g.arena_active) {
            g.arena_slot_lru[(size_t)sl] = ++m.lru_clock;
        } else {
            m.slot_last_use[(size_t)sl] = ++m.lru_clock;
        }
    }

    static int find_promo_victim_slot(GpuCtx& g, MoeLayerWeights& m, int cand,
                                      uint64_t safe_ts_cap, bool is_prefill,
                                      const int* claimed, int n_claimed) noexcept {
        auto is_claimed = [&](int sl) {
            for (int i = 0; i < n_claimed; ++i) if (claimed[i] == sl) return true;
            return false;
        };
        auto hist_score = [&](int e) -> uint64_t {
            const uint64_t seed = ((size_t)e < m.eprof_seed_hits.size()) ? m.eprof_seed_hits[(size_t)e] : 0u;
            const uint64_t prior = (m.eprof_max_seed > 0u) ? ((seed * 32u) / m.eprof_max_seed) : 0u;
            const uint64_t live = ((size_t)e < m.profile_hits.size()) ? m.profile_hits[(size_t)e] : 0u;
            return prior + live;
        };
        const uint64_t cand_score = hist_score(cand) + (uint64_t)m.expert_hits[(size_t)cand];
        int victim_slot = -1;
        uint64_t best_ts = UINT64_MAX;
        if (!g.arena_active) {
            for (int sl = 0; sl < m.vram_slots; ++sl) {
                if (m.slot_to_expert[(size_t)sl] < 0) {
                    if (!is_claimed(sl)) { victim_slot = sl; break; }
                    continue;
                }
                const int ve = m.slot_to_expert[(size_t)sl];
                if (ve >= 0 && m.slot_last_use[(size_t)sl] <= safe_ts_cap && m.slot_last_use[(size_t)sl] < best_ts) {
                    const uint64_t ve_score = hist_score(ve);
                    const bool protect_hot_victim =
                        (is_prefill && ve_score > cand_score) ||
                        (!is_prefill && m.lru_clock <= m.slot_last_use[(size_t)sl] + 128u && ve_score > cand_score);
                    if (protect_hot_victim) continue;
                    best_ts = m.slot_last_use[(size_t)sl];
                    victim_slot = sl;
                }
            }
            return victim_slot;
        }
        for (int sl : m.arena_gslots) {
            if (sl < 0 || sl >= g.arena_exp_limit || is_claimed(sl)) continue;
            const int ve = (int)g.arena_slot_exp[(size_t)sl];
            if (ve < 0) { victim_slot = sl; break; }
            const uint64_t lru = g.arena_slot_lru[(size_t)sl];
            if (lru <= safe_ts_cap && lru < best_ts) {
                const uint64_t ve_score = hist_score(ve);
                const bool protect_hot_victim =
                    (is_prefill && ve_score > cand_score) ||
                    (!is_prefill && m.lru_clock <= lru + 128u && ve_score > cand_score);
                if (protect_hot_victim) continue;
                best_ts = lru;
                victim_slot = sl;
            }
        }
        return victim_slot;
    }

    static void arena_remove_gslot(MoeLayerWeights& m, int sl) noexcept {
        for (size_t i = m.arena_gslots.size(); i-- > 0; ) {
            if (m.arena_gslots[i] == sl) {
                m.arena_gslots[i] = m.arena_gslots.back();
                m.arena_gslots.pop_back();
                break;
            }
        }
        m.vram_slots = (int)m.arena_gslots.size();
    }

    void arena_commit_refill(GpuCtx& g, int E, bool wait_all = false, int keep_limit = -1) {
        if (!g.arena_active) return;
        const int lim = (keep_limit >= 0) ? std::min(keep_limit, g.arena_exp_limit) : g.arena_exp_limit;
        bool any_in_flight = false;
        for (int ri = 0; ri < GpuCtx::ARENA_REFILL_RING; ++ri) {
            if (g.arena_refill[ri].in_flight) { any_in_flight = true; break; }
        }
        if (!any_in_flight) return;
        cudaSetDevice(g.dev_id);

        std::vector<NcSlotUpdateBatch> batches(g.arena_moes.size(), NcSlotUpdateBatch{});
        auto flush_batch = [&](size_t mi) {
            if (batches[mi].count > 0 && g.arena_moes[mi]->d_expert_to_slot != nullptr) {
                nc_update_slot_table_batch(g.arena_moes[mi]->d_expert_to_slot, E, batches[mi], g.stream);
            }
            batches[mi].count = 0;
        };

        for (int ri = 0; ri < GpuCtx::ARENA_REFILL_RING; ++ri) {
            auto& op = g.arena_refill[ri];
            if (!op.in_flight) continue;
            if (wait_all) {
                cudaEventSynchronize(op.ev);
            } else if (cudaEventQuery(op.ev) != cudaSuccess) {
                continue;
            }
            const int mi = op.moe_idx;
            const int e  = op.expert;
            const int sl = op.gslot;
            op.in_flight = false;
            op.moe_idx = op.expert = op.gslot = -1;
            if (mi < 0 || mi >= (int)g.arena_moes.size() || e < 0 || e >= E) continue;
            MoeLayerWeights* m = g.arena_moes[(size_t)mi];
            if (sl >= 0 && sl < lim && g.arena_slot_exp[(size_t)sl] < 0) {
                if (m->expert_to_slot[(size_t)e] < 0) {
                    m->expert_to_slot[(size_t)e] = sl;
                    g.arena_slot_layer[(size_t)sl] = (int16_t)mi;
                    g.arena_slot_exp[(size_t)sl]   = (int16_t)e;
                    g.arena_slot_lru[(size_t)sl]   = ++m->lru_clock;
                    m->arena_gslots.push_back(sl);
                    m->vram_slots = (int)m->arena_gslots.size();
                    auto& ub = batches[(size_t)mi];
                    ub.expert[ub.count] = e;
                    ub.slot[ub.count]   = sl;
                    ub.count++;
                    if (ub.count == NcSlotUpdateBatch::MAX_UPDATES) flush_batch((size_t)mi);
                } else {
                    g.arena_free_slots.push_back(sl);
                }
            } else if (m->expert_to_slot[(size_t)e] < 0) {
                g.arena_evicted_stack.push_back({mi, e});
            }
        }
        for (size_t mi = 0; mi < batches.size(); ++mi) flush_batch(mi);
    }

    void arena_drain_copy_stream(GpuCtx& g, int E, int keep_limit) {
        if (!g.arena_active) return;
        cudaSetDevice(g.dev_id);
        bool need_sync = false;
        for (int ri = 0; ri < GpuCtx::ARENA_REFILL_RING; ++ri) {
            if (g.arena_refill[ri].in_flight) { need_sync = true; break; }
        }
        if (!need_sync) {
            for (MoeLayerWeights* mp : g.arena_moes) {
                if (mp->promo_in_flight) { need_sync = true; break; }
            }
        }
        if (!need_sync) return;
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        arena_commit_refill(g, E, /*wait_all=*/true, keep_limit);

        for (size_t mi = 0; mi < g.arena_moes.size(); ++mi) {
            MoeLayerWeights* m = g.arena_moes[mi];
            if (!m->promo_in_flight) continue;
            NcSlotUpdateBatch upd{};
            upd.count = 0;
            for (int pi = 0; pi < m->promo_count; ++pi) {
                const int c  = m->promo_cands[pi];
                const int sl = m->promo_slots[pi];
                if (sl >= 0 && sl < keep_limit && c >= 0 && c < E && m->expert_to_slot[(size_t)c] < 0) {
                    m->expert_to_slot[(size_t)c] = sl;
                    g.arena_slot_layer[(size_t)sl] = (int16_t)mi;
                    g.arena_slot_exp[(size_t)sl]   = (int16_t)c;
                    g.arena_slot_lru[(size_t)sl]   = ++m->lru_clock;
                    if (upd.count < NcSlotUpdateBatch::MAX_UPDATES) {
                        upd.expert[upd.count] = c;
                        upd.slot[upd.count]   = sl;
                        upd.count++;
                    }
                } else {
                    if (sl >= 0 && sl < g.arena_total_slots) {
                        arena_remove_gslot(*m, sl);
                        g.arena_slot_layer[(size_t)sl] = -1;
                        g.arena_slot_exp[(size_t)sl]   = -1;
                        g.arena_slot_lru[(size_t)sl]   = 0;
                        if (sl < keep_limit) g.arena_free_slots.push_back(sl);
                    }
                    if (c >= 0 && c < E && m->expert_to_slot[(size_t)c] < 0) {
                        g.arena_evicted_stack.push_back({(int)mi, c});
                    }
                }
            }
            if (m->d_expert_to_slot != nullptr && upd.count > 0) {
                nc_update_slot_table_batch(m->d_expert_to_slot, E, upd, g.stream);
            }
            m->promo_in_flight = false;
            m->promo_count = 0;
        }
    }

    void arena_shrink_experts_to(GpuCtx& g, int new_limit, int E) {
        if (!g.arena_active) return;
        new_limit = std::clamp(new_limit, 0, g.arena_total_slots);
        if (new_limit >= g.arena_exp_limit) return;
        cudaSetDevice(g.dev_id);
        arena_drain_copy_stream(g, E, new_limit);

        std::vector<NcSlotUpdateBatch> batches(g.arena_moes.size(), NcSlotUpdateBatch{});
        auto flush_batch = [&](size_t mi) {
            if (batches[mi].count > 0 && g.arena_moes[mi]->d_expert_to_slot != nullptr) {
                nc_update_slot_table_batch(g.arena_moes[mi]->d_expert_to_slot, E, batches[mi], g.stream);
            }
            batches[mi].count = 0;
        };

        for (int sl = g.arena_exp_limit - 1; sl >= new_limit; --sl) {
            const int mi = (int)g.arena_slot_layer[(size_t)sl];
            const int e  = (int)g.arena_slot_exp[(size_t)sl];
            if (mi >= 0 && mi < (int)g.arena_moes.size()) {
                MoeLayerWeights* m = g.arena_moes[(size_t)mi];
                arena_remove_gslot(*m, sl);
                if (e >= 0 && e < E && m->expert_to_slot[(size_t)e] == sl) {
                    m->expert_to_slot[(size_t)e] = -1;
                    g.arena_evicted_stack.push_back({mi, e});
                    auto& ub = batches[(size_t)mi];
                    ub.expert[ub.count] = e;
                    ub.slot[ub.count]   = -1;
                    ub.count++;
                    if (ub.count == NcSlotUpdateBatch::MAX_UPDATES) flush_batch((size_t)mi);
                }
            }
            g.arena_slot_layer[(size_t)sl] = -1;
            g.arena_slot_exp[(size_t)sl]   = -1;
            g.arena_slot_lru[(size_t)sl]   = 0;
        }
        for (size_t mi = 0; mi < batches.size(); ++mi) flush_batch(mi);

        g.arena_free_slots.erase(
            std::remove_if(g.arena_free_slots.begin(), g.arena_free_slots.end(),
                           [new_limit](int sl) { return sl >= new_limit; }),
            g.arena_free_slots.end());
        g.arena_exp_limit = new_limit;
    }

    void arena_expand_experts_to(GpuCtx& g, int new_limit) {
        if (!g.arena_active) return;
        new_limit = std::clamp(new_limit, 0, g.arena_max_exp_slots_now());
        if (new_limit <= g.arena_exp_limit) return;
        // Push higher indices first so back() pops lowest indices first (keeps hottest experts near bottom!)
        for (int sl = new_limit - 1; sl >= g.arena_exp_limit; --sl) {
            g.arena_slot_layer[(size_t)sl] = -1;
            g.arena_slot_exp[(size_t)sl]   = -1;
            g.arena_slot_lru[(size_t)sl]   = 0;
            g.arena_free_slots.push_back(sl);
        }
        g.arena_exp_limit = new_limit;
    }

    // Phase 13A Hybrid Host-ColMajor + GPU-RowMajor H2D upload helper (always serialized on stream).
    // When host holds Split-64 colmajor W2 and GPU holds Row-Major W2, copies W1+S1 directly to dst_gpu_base,
    // stages W2+S2 through 1.67 MiB d_w2_repack_tmp, and repacks colmajor->rowmajor on GPU in ~3.5 us!
    static void copy_expert_h2d_async(GpuCtx& g, const MoeLayerWeights& m,
                                      uint8_t* dst_gpu_base, const uint8_t* h_src,
                                      int L, int I, cudaStream_t stream) {
        if (m.w2_colmajor && !m.gpu_w2_colmajor && g.d_w2_repack_tmp != nullptr &&
            g.w2_repack_tmp_bytes >= m.eb.w2_packed + m.eb.w2_scale) {
            const size_t w1_tot = m.eb.w1_packed + m.eb.w1_scale;
            const size_t w2_tot = m.eb.w2_packed + m.eb.w2_scale;
            cudaMemcpyAsync(dst_gpu_base, h_src, w1_tot, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(g.d_w2_repack_tmp, h_src + w1_tot, w2_tot, cudaMemcpyHostToDevice, stream);
            nc_mxfp4_w2_colmajor_to_rowmajor(
                g.d_w2_repack_tmp, g.d_w2_repack_tmp + m.eb.w2_packed,
                dst_gpu_base + w1_tot, dst_gpu_base + w1_tot + m.eb.w2_packed,
                L, I, stream);
        } else {
            cudaMemcpyAsync(dst_gpu_base, h_src, m.eb.total(), cudaMemcpyHostToDevice, stream);
        }
    }

    static void repack_expert_w2_gpu_inplace(GpuCtx& g, const MoeLayerWeights& m,
                                             uint8_t* d_slot_base, int L, int I, cudaStream_t stream) {
        if (!(m.w2_colmajor && !m.gpu_w2_colmajor && g.d_w2_repack_tmp != nullptr &&
              g.w2_repack_tmp_bytes >= m.eb.w2_packed + m.eb.w2_scale)) return;
        const size_t w1_tot = m.eb.w1_packed + m.eb.w1_scale;
        const size_t w2_tot = m.eb.w2_packed + m.eb.w2_scale;
        nc_mxfp4_w2_colmajor_to_rowmajor(
            d_slot_base + w1_tot, d_slot_base + w1_tot + m.eb.w2_packed,
            g.d_w2_repack_tmp, g.d_w2_repack_tmp + m.eb.w2_packed,
            L, I, stream);
        cudaMemcpyAsync(d_slot_base + w1_tot, g.d_w2_repack_tmp, w2_tot, cudaMemcpyDeviceToDevice, stream);
    }

    static bool ensure_w2_repack_tmp(GpuCtx& g, size_t need_bytes, std::string& err) {
        if (need_bytes == 0 || g.w2_repack_tmp_bytes >= need_bytes) return true;
        cudaSetDevice(g.dev_id);
        g.d_w2_repack_tmp = g.dev_alloc<uint8_t>(need_bytes, err);
        if (!g.d_w2_repack_tmp) return false;
        g.w2_repack_tmp_bytes = need_bytes;
        return true;
    }

    void arena_step_refill(GpuCtx& g, int E, int max_slots, bool blocking_burst = false) {
        if (!g.arena_active) return;
        arena_commit_refill(g, E, /*wait_all=*/false);
        if (max_slots <= 0 || g.arena_free_slots.empty() || g.arena_evicted_stack.empty()) {
            if (blocking_burst) arena_commit_refill(g, E, /*wait_all=*/true);
            return;
        }
        cudaSetDevice(g.dev_id);
        int launched = 0;
        while (launched < max_slots && !g.arena_free_slots.empty() && !g.arena_evicted_stack.empty()) {
            int ri = -1;
            for (int i = 0; i < GpuCtx::ARENA_REFILL_RING; ++i) {
                if (!g.arena_refill[i].in_flight && g.arena_refill[i].h_buf != nullptr) { ri = i; break; }
            }
            if (ri < 0) {
                if (blocking_burst) {
                    arena_commit_refill(g, E, /*wait_all=*/true);
                    continue;
                }
                break;
            }
            // Pop next valid evicted (moe_idx, expert) not already resident or in-flight
            int mi = -1, e = -1;
            const int mtp_cap = nc_mtp_arena_max_slots();
            const int mtp_mi  = (int)g.arena_moes.size() - 1;
            while (!g.arena_evicted_stack.empty()) {
                auto ev = g.arena_evicted_stack.back();
                g.arena_evicted_stack.pop_back();
                if (ev.moe_idx < 0 || ev.moe_idx >= (int)g.arena_moes.size() || ev.expert < 0 || ev.expert >= E) continue;
                MoeLayerWeights* m = g.arena_moes[(size_t)ev.moe_idx];
                if (m->expert_to_slot[(size_t)ev.expert] >= 0) continue;
                if (mtp_cap > 0 && mtp.loaded && ev.moe_idx == mtp_mi && m == &mtp.moe) {
                    int in_fl_mtp = 0;
                    for (int j = 0; j < GpuCtx::ARENA_REFILL_RING; ++j) {
                        if (g.arena_refill[j].in_flight && g.arena_refill[j].moe_idx == mtp_mi) ++in_fl_mtp;
                    }
                    if ((int)m->arena_gslots.size() + in_fl_mtp >= mtp_cap) continue;
                }
                bool dup = false;
                for (int j = 0; j < GpuCtx::ARENA_REFILL_RING; ++j) {
                    if (g.arena_refill[j].in_flight && g.arena_refill[j].moe_idx == ev.moe_idx && g.arena_refill[j].expert == ev.expert) {
                        dup = true; break;
                    }
                }
                if (!dup && m->promo_in_flight) {
                    for (int pi = 0; pi < m->promo_count; ++pi) {
                        if (m->promo_cands[pi] == ev.expert) { dup = true; break; }
                    }
                }
                if (dup) continue;
                mi = ev.moe_idx; e = ev.expert;
                break;
            }
            if (mi < 0) break;

            int gslot = -1;
            while (!g.arena_free_slots.empty()) {
                const int cand_sl = g.arena_free_slots.back();
                g.arena_free_slots.pop_back();
                if (cand_sl >= 0 && cand_sl < g.arena_exp_limit && g.arena_slot_exp[(size_t)cand_sl] < 0) {
                    gslot = cand_sl;
                    break;
                }
            }
            if (gslot < 0) {
                g.arena_evicted_stack.push_back({mi, e});
                break;
            }

            MoeLayerWeights* m = g.arena_moes[(size_t)mi];
            auto& op = g.arena_refill[ri];
            const uint8_t* h_src = m->host_w1_p(e);
            if (!m->host_arena_pinned) {
                std::memcpy(op.h_buf, h_src, g.arena_slot_stride);
                h_src = op.h_buf;
            }
            copy_expert_h2d_async(g, *m, g.d_arena + (size_t)gslot * g.arena_slot_stride,
                                  h_src, arena_repack_L, arena_repack_I, g.copy_stream);
            cudaEventRecord(op.ev, g.copy_stream);
            op.in_flight = true;
            op.moe_idx   = mi;
            op.expert    = e;
            op.gslot     = gslot;
            launched++;
        }
        if (launched > 0 && nc_wddm_kick_enabled()) {
            (void)cudaStreamQuery(g.copy_stream);
        }
        if (blocking_burst) {
            arena_commit_refill(g, E, /*wait_all=*/true);
        }
    }

    void arena_upload_slot_page_tables(GpuCtx& g, int slot, int num_dsa_layers) {
        for (int di = 0; di < num_dsa_layers; ++di) {
            DsaCache& dc = dsa_cache_of(slot, di);
            if (!dc.paged || dc.d_page_ptrs == nullptr) continue;
            std::memcpy(dc.h_page_ptrs_pinned, dc.h_page_ptrs.data(), (size_t)dc.max_pages * sizeof(uint8_t*));
            cudaMemcpyAsync(dc.d_page_ptrs, dc.h_page_ptrs_pinned,
                            (size_t)dc.max_pages * sizeof(uint8_t*),
                            cudaMemcpyHostToDevice, g.stream);
        }
    }

    bool arena_ensure_kv_pages(int slot, int needed_tokens, const NcConfig& cfg, std::string& err) {
        if (gpus.empty() || !gpus[0].arena_active || cfg.num_dsa_layers <= 0) return true;
        GpuCtx& g = gpus[0];
        if (needed_tokens <= 0) return true;
        const int need_pages = (needed_tokens + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS;
        DsaCache& dc0 = dsa_cache_of(slot, 0);
        if (!dc0.paged || need_pages <= dc0.num_pages) return true;
        if (need_pages > dc0.max_pages) {
            err = "arena_ensure_kv_pages: requested " + std::to_string(need_pages) +
                  " pages exceeds max_pages=" + std::to_string(dc0.max_pages);
            return false;
        }
        // Invariant: callers grow KV pages before borrowing prefill scratch (never move kv_base mid-prefill).
        if (g.arena_prefill_borrowed) {
            err = "arena_ensure_kv_pages: called while prefill scratch is borrowed";
            return false;
        }
        cudaSetDevice(g.dev_id);
        const int max_vram_b = g.arena_max_vram_bundles();
        for (int p = dc0.num_pages; p < need_pages; ++p) {
            if (g.arena_kv_bundles_hwm < max_vram_b) {
                const int b = g.arena_kv_bundles_hwm;
                const size_t new_kv_base = g.arena_bytes - (size_t)(b + 1) * g.arena_bundle_bytes;
                const int new_exp_lim = (int)(new_kv_base / g.arena_slot_stride);
                if (new_exp_lim < g.arena_exp_limit) {
                    arena_shrink_experts_to(g, new_exp_lim, cfg.num_experts);
                }
                g.arena_kv_bundles_hwm = b + 1;
                g.arena_bundle_owner.push_back({slot, p});
                uint8_t* bptr = g.arena_bundle_ptr(b);
                for (int di = 0; di < cfg.num_dsa_layers; ++di) {
                    DsaCache& dc = dsa_cache_of(slot, di);
                    dc.h_page_ptrs[(size_t)p]      = bptr + (size_t)di * g.arena_page_bytes;
                    dc.h_page_host_ptrs[(size_t)p] = nullptr;
                    dc.page_vram_bundle[(size_t)p] = b;
                    dc.num_pages = p + 1;
                }
            } else {
                // Extreme context overflow (e.g. B=4 x 512K on bf16 KV): allocate 1 mapped host bundle!
                uint8_t* h_bundle = nullptr;
                uint8_t* d_bundle = nullptr;
                cudaError_t ce = cudaHostAlloc((void**)&h_bundle, g.arena_bundle_bytes,
                                               cudaHostAllocPortable | cudaHostAllocMapped);
                if (ce != cudaSuccess ||
                    cudaHostGetDevicePointer((void**)&d_bundle, h_bundle, 0) != cudaSuccess) {
                    if (h_bundle) cudaFreeHost(h_bundle);
                    err = "arena_ensure_kv_pages: mapped host overflow allocation failed (" +
                          std::to_string(g.arena_bundle_bytes / (1024 * 1024)) + " MiB)";
                    return false;
                }
                g.arena_host_overflow_bundles++;
                for (int di = 0; di < cfg.num_dsa_layers; ++di) {
                    DsaCache& dc = dsa_cache_of(slot, di);
                    dc.h_page_ptrs[(size_t)p]      = d_bundle + (size_t)di * g.arena_page_bytes;
                    dc.h_page_host_ptrs[(size_t)p] = h_bundle + (size_t)di * g.arena_page_bytes;
                    dc.page_vram_bundle[(size_t)p] = -1;
                    dc.num_pages = p + 1;
                }
            }
        }
        arena_upload_slot_page_tables(g, slot, cfg.num_dsa_layers);
        return true;
    }

    void arena_free_slot_kv(int slot, int keep_pages, const NcConfig& cfg) {
        if (gpus.empty() || !gpus[0].arena_active || cfg.num_dsa_layers <= 0) return;
        GpuCtx& g = gpus[0];
        DsaCache& dc0 = dsa_cache_of(slot, 0);
        if (!dc0.paged || dc0.num_pages <= keep_pages) return;

        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);

        std::vector<int> vram_to_free;
        for (int p = keep_pages; p < dc0.num_pages; ++p) {
            const int vb = dc0.page_vram_bundle[(size_t)p];
            if (vb >= 0) {
                vram_to_free.push_back(vb);
            } else if (dc0.h_page_host_ptrs[(size_t)p] != nullptr) {
                cudaFreeHost(dc0.h_page_host_ptrs[(size_t)p]);
                g.arena_host_overflow_bundles = std::max(0, g.arena_host_overflow_bundles - 1);
            }
            for (int di = 0; di < cfg.num_dsa_layers; ++di) {
                DsaCache& dc = dsa_cache_of(slot, di);
                dc.h_page_ptrs[(size_t)p]      = nullptr;
                dc.h_page_host_ptrs[(size_t)p] = nullptr;
                dc.page_vram_bundle[(size_t)p] = -1;
            }
        }
        for (int di = 0; di < cfg.num_dsa_layers; ++di) {
            dsa_cache_of(slot, di).num_pages = keep_pages;
        }

        std::vector<bool> dirty_slot(std::max<size_t>(1u, extra_dsa_caches.size() + 1u), false);
        dirty_slot[(size_t)slot] = true;

        // Compact non-trailing freed VRAM bundles in descending order so hwm stays 100% unfragmented!
        std::sort(vram_to_free.begin(), vram_to_free.end(), std::greater<int>());
        bool did_compact = false;
        for (int b : vram_to_free) {
            const int last = g.arena_kv_bundles_hwm - 1;
            if (b < 0 || b > last) continue;
            if (b < last) {
                const auto owner = g.arena_bundle_owner[(size_t)last];
                cudaMemcpyAsync(g.arena_bundle_ptr(b), g.arena_bundle_ptr(last),
                                g.arena_bundle_bytes, cudaMemcpyDeviceToDevice, g.stream);
                did_compact = true;
                g.arena_bundle_owner[(size_t)b] = owner;
                uint8_t* dst_bptr = g.arena_bundle_ptr(b);
                for (int di = 0; di < cfg.num_dsa_layers; ++di) {
                    DsaCache& odc = dsa_cache_of(owner.slot, di);
                    odc.h_page_ptrs[(size_t)owner.page]      = dst_bptr + (size_t)di * g.arena_page_bytes;
                    odc.page_vram_bundle[(size_t)owner.page] = b;
                }
                if (owner.slot >= 0 && (size_t)owner.slot < dirty_slot.size()) {
                    dirty_slot[(size_t)owner.slot] = true;
                }
            }
            g.arena_bundle_owner.pop_back();
            g.arena_kv_bundles_hwm--;
        }

        for (size_t s = 0; s < dirty_slot.size(); ++s) {
            if (dirty_slot[s]) arena_upload_slot_page_tables(g, (int)s, cfg.num_dsa_layers);
        }
        if (did_compact && g.ev_arena_prefill_done != nullptr) {
            // Ensure copy_stream expert refills never overwrite a compacted bundle before D2D finishes reading it!
            cudaEventRecord(g.ev_arena_prefill_done, g.stream);
            cudaStreamWaitEvent(g.copy_stream, g.ev_arena_prefill_done, 0);
        }
        if (!g.arena_prefill_borrowed) {
            arena_expand_experts_to(g, g.arena_max_exp_slots_now());
            const int burst = nc_arena_refill_burst();
            if (burst < 0) {
                arena_step_refill(g, cfg.num_experts, (int)g.arena_free_slots.size(), /*blocking_burst=*/true);
            } else if (burst > 0) {
                arena_step_refill(g, cfg.num_experts, burst, /*blocking_burst=*/true);
            } else {
                arena_step_refill(g, cfg.num_experts, nc_arena_refill_step(), /*blocking_burst=*/false);
            }
        }
    }

    void arena_free_host_resources() {
        auto free_dc_vec = [](std::vector<DsaCache>& vec) {
            if (vec.empty()) return;
            DsaCache& dc0 = vec[0];
            if (dc0.paged) {
                for (int p = 0; p < dc0.num_pages; ++p) {
                    if (dc0.page_vram_bundle[(size_t)p] < 0 && dc0.h_page_host_ptrs[(size_t)p] != nullptr) {
                        cudaFreeHost(dc0.h_page_host_ptrs[(size_t)p]);
                        dc0.h_page_host_ptrs[(size_t)p] = nullptr;
                    }
                }
            }
            for (auto& dc : vec) {
                if (dc.h_page_ptrs_pinned) {
                    cudaFreeHost(dc.h_page_ptrs_pinned);
                    dc.h_page_ptrs_pinned = nullptr;
                }
                dc.d_page_ptrs = nullptr;
                dc.h_page_ptrs.clear();
                dc.h_page_host_ptrs.clear();
                dc.page_vram_bundle.clear();
                dc.num_pages = 0;
            }
        };
        free_dc_vec(dsa_caches);
        for (auto& v : extra_dsa_caches) free_dc_vec(v);
    }

    bool arena_borrow_prefill_scratch(const NcConfig& cfg, int T_req, int kv_req, std::string& err) {
        if (gpus.empty() || !gpus[0].arena_active) return true;
        GpuCtx& g = gpus[0];
        if (g.arena_prefill_borrowed) return true;
        GpuCtx::ScratchPtrSet dummy_ps{};
        const size_t need_bytes = arena_layout_prefill_scratch(nullptr, dummy_ps, g, cfg, max_ctx, T_req, kv_req);
        const size_t kv_base = g.arena_kv_base_off();
        if (kv_base < need_bytes + 256u) {
            err = "arena_borrow_prefill_scratch: insufficient arena headroom below KV bundles";
            return false;
        }
        const size_t pbase = (kv_base - need_bytes) & ~size_t(255u);
        const int new_lim = (int)(pbase / g.arena_slot_stride);
        if (new_lim < g.arena_exp_limit) {
            arena_shrink_experts_to(g, new_lim, cfg.num_experts);
        }
        g.arena_prefill_base     = pbase;
        g.arena_prefill_T_last   = T_req;
        g.arena_prefill_borrowed = true;
        if (T_req >= 256 && nc_prefill_warm_max() > 0) {
            for (MoeLayerWeights* mp : g.arena_moes) {
                if (mp->prompt_hits.size() != (size_t)cfg.num_experts) mp->prompt_hits.assign((size_t)cfg.num_experts, 0u);
                else std::fill(mp->prompt_hits.begin(), mp->prompt_hits.end(), 0u);
            }
        }
        GpuCtx::ScratchPtrSet ps{};
        arena_layout_prefill_scratch(g.d_arena + pbase, ps, g, cfg, max_ctx, T_req, kv_req);
        g.apply_scratch(ps);
        return true;
    }

    void arena_warm_from_prompt(GpuCtx& g, int E, int max_swaps) {
        if (!g.arena_active || max_swaps <= 0 || g.arena_exp_limit <= 0) return;
        struct WarmCand { uint32_t hits; int mi; int e; };
        std::vector<WarmCand> cands;
        cands.reserve(256);
        const uint32_t min_hits = (g.arena_prefill_T_last >= 2048) ? 32u : 12u;
        for (size_t mi = 0; mi < g.arena_moes.size(); ++mi) {
            MoeLayerWeights* m = g.arena_moes[mi];
            if (m->prompt_hits.size() != (size_t)E || m->arena_gslots.empty()) continue;
            for (int e = 0; e < E; ++e) {
                if (m->expert_to_slot[(size_t)e] < 0 && m->prompt_hits[(size_t)e] >= min_hits &&
                    m->slices[(size_t)e].fmt == ExpertFmt::MXFP4 && m->host_w1_p(e) != nullptr) {
                    cands.push_back({m->prompt_hits[(size_t)e], (int)mi, e});
                }
            }
        }
        if (cands.empty()) return;
        std::sort(cands.begin(), cands.end(), [](const WarmCand& a, const WarmCand& b) {
            return a.hits > b.hits;
        });

        cudaSetDevice(g.dev_id);
        arena_commit_refill(g, E, /*wait_all=*/true);
        std::vector<NcSlotUpdateBatch> batches(g.arena_moes.size(), NcSlotUpdateBatch{});
        auto flush_batch = [&](size_t mi) {
            if (batches[mi].count > 0 && g.arena_moes[mi]->d_expert_to_slot != nullptr) {
                nc_update_slot_table_batch(g.arena_moes[mi]->d_expert_to_slot, E, batches[mi], g.stream);
            }
            batches[mi].count = 0;
        };

        int swapped = 0;
        const int gslot_floor = g.arena_exp_limit / 2;
        for (const auto& c : cands) {
            if (swapped >= max_swaps) break;
            MoeLayerWeights* m = g.arena_moes[(size_t)c.mi];
            if (m->expert_to_slot[(size_t)c.e] >= 0) continue;
            int best_sl = -1;
            uint32_t best_vh = UINT32_MAX;
            for (int sl : m->arena_gslots) {
                if (sl < gslot_floor || sl >= g.arena_exp_limit) continue;
                const int ve = (int)g.arena_slot_exp[(size_t)sl];
                if (ve < 0 || ve >= E) continue;
                const uint32_t vh = m->prompt_hits[(size_t)ve];
                if (vh * 2u >= c.hits) continue;
                if (vh < best_vh || (vh == best_vh && sl > best_sl)) {
                    best_vh = vh;
                    best_sl = sl;
                }
            }
            if (best_sl < 0) continue;
            int ri = -1;
            for (int i = 0; i < GpuCtx::ARENA_REFILL_RING; ++i) {
                if (!g.arena_refill[i].in_flight && g.arena_refill[i].h_buf != nullptr) { ri = i; break; }
            }
            if (ri < 0) {
                cudaStreamSynchronize(g.copy_stream);
                for (int i = 0; i < GpuCtx::ARENA_REFILL_RING; ++i) g.arena_refill[i].in_flight = false;
                ri = 0;
            }
            const int old_e = (int)g.arena_slot_exp[(size_t)best_sl];
            if (old_e >= 0 && old_e < E && m->expert_to_slot[(size_t)old_e] == best_sl) {
                m->expert_to_slot[(size_t)old_e] = -1;
                auto& ub = batches[(size_t)c.mi];
                ub.expert[ub.count] = old_e; ub.slot[ub.count] = -1; ub.count++;
                if (ub.count == NcSlotUpdateBatch::MAX_UPDATES) flush_batch((size_t)c.mi);
            }
            auto& op = g.arena_refill[ri];
            const uint8_t* h_src = m->host_w1_p(c.e);
            if (!m->host_arena_pinned) {
                std::memcpy(op.h_buf, h_src, g.arena_slot_stride);
                h_src = op.h_buf;
            }
            copy_expert_h2d_async(g, *m, g.d_arena + (size_t)best_sl * g.arena_slot_stride,
                                  h_src, arena_repack_L, arena_repack_I, g.copy_stream);
            cudaEventRecord(op.ev, g.copy_stream);
            op.in_flight = true;
            m->expert_to_slot[(size_t)c.e] = best_sl;
            g.arena_slot_exp[(size_t)best_sl] = (int16_t)c.e;
            g.arena_slot_lru[(size_t)best_sl] = ++m->lru_clock;
            auto& ub = batches[(size_t)c.mi];
            ub.expert[ub.count] = c.e; ub.slot[ub.count] = best_sl; ub.count++;
            if (ub.count == NcSlotUpdateBatch::MAX_UPDATES) flush_batch((size_t)c.mi);
            swapped++;
        }
        if (swapped > 0) {
            cudaStreamSynchronize(g.copy_stream);
            for (int i = 0; i < GpuCtx::ARENA_REFILL_RING; ++i) g.arena_refill[i].in_flight = false;
            for (size_t mi = 0; mi < batches.size(); ++mi) flush_batch(mi);
        }
    }

    void arena_ensure_decode_refilled(const NcConfig& cfg) {
        if (gpus.empty() || !gpus[0].arena_active) return;
        GpuCtx& g = gpus[0];
        if (g.arena_prefill_borrowed) return;
        const int want = g.arena_max_exp_slots_now();
        if (want > g.arena_exp_limit) {
            cudaSetDevice(g.dev_id);
            arena_expand_experts_to(g, want);
            const int burst = nc_arena_refill_burst();
            if (burst < 0) {
                arena_step_refill(g, cfg.num_experts, (int)g.arena_free_slots.size(), /*blocking_burst=*/true);
            } else if (burst > 0) {
                arena_step_refill(g, cfg.num_experts, burst, /*blocking_burst=*/true);
            } else {
                arena_step_refill(g, cfg.num_experts, nc_arena_refill_step(), /*blocking_burst=*/false);
            }
            const int warm_max = nc_prefill_warm_max();
            if (warm_max > 0 && g.arena_prefill_T_last >= 256) {
                arena_warm_from_prompt(g, cfg.num_experts, warm_max);
            }
            g.arena_prefill_T_last = 0;
        } else {
            bool any_in_flight = false;
            for (int i = 0; i < GpuCtx::ARENA_REFILL_RING; ++i) {
                if (g.arena_refill[i].in_flight) { any_in_flight = true; break; }
            }
            if (any_in_flight || !g.arena_free_slots.empty() || !g.arena_evicted_stack.empty()) {
                // Drain any in-flight or remaining async refills on step_mtp_impl & post-KV-growth steps!
                arena_step_refill(g, cfg.num_experts, nc_arena_refill_step(), /*blocking_burst=*/false);
            }
        }
    }

    void arena_release_prefill_scratch(const NcConfig& cfg, bool force_refill = false) {
        if (gpus.empty() || !gpus[0].arena_active) return;
        GpuCtx& g = gpus[0];
        if (!g.arena_prefill_borrowed) {
            if (force_refill) arena_ensure_decode_refilled(cfg);
            return;
        }
        cudaSetDevice(g.dev_id);
        g.apply_scratch(g.dec_scratch);
        g.arena_prefill_borrowed = false;
        g.arena_prefill_base     = 0;
        if (g.ev_arena_prefill_done != nullptr) {
            cudaEventRecord(g.ev_arena_prefill_done, g.stream);
            cudaStreamWaitEvent(g.copy_stream, g.ev_arena_prefill_done, 0);
        }
        for (int ri = 0; ri < GpuCtx::COLD_STAGE_RING; ++ri) {
            g.cold_gpu_pending[ri] = false;
        }
        if (defer_prefill_release && !force_refill) {
            return;
        }
        arena_expand_experts_to(g, g.arena_max_exp_slots_now());
        const int burst = nc_arena_refill_burst();
        if (burst < 0) {
            arena_step_refill(g, cfg.num_experts, (int)g.arena_free_slots.size(), /*blocking_burst=*/true);
        } else if (burst > 0) {
            arena_step_refill(g, cfg.num_experts, burst, /*blocking_burst=*/true);
        } else {
            arena_step_refill(g, cfg.num_experts, nc_arena_refill_step(), /*blocking_burst=*/false);
        }
        const int warm_max = nc_prefill_warm_max();
        if (warm_max > 0 && g.arena_prefill_T_last >= 256) {
            arena_warm_from_prompt(g, cfg.num_experts, warm_max);
        }
        g.arena_prefill_T_last = 0;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                if (dc->idx_kv_type == NcIdxKvType::Q8_0) {
                    shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim);
                    shrink_one(dc->idx_sc_vmm, (size_t)(cfg.dsa_head_dim / 32) * sizeof(__half));
                } else {
                    shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
                }
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            for (size_t s = 0; s < slot_prefix_kv.size(); ++s) {
                if ((int)slot_prefix_kv[s].kv_tokens.size() > init_tok) slot_prefix_kv[s].kv_tokens.resize((size_t)init_tok);
                if ((int)slot_prefix_kv[s].mtp_kv_tokens.size() > init_tok) slot_prefix_kv[s].mtp_kv_tokens.resize((size_t)init_tok);
                if (s < slot_checkpoints.size()) {
                    auto& cps = slot_checkpoints[s];
                    cps.erase(
                        std::remove_if(cps.begin(), cps.end(), [&](const PrefixCheckpoint& c) {
                            return c.pos > init_tok || c.mtp_pos > init_tok;
                        }),
                        cps.end());
                }
            }
        }
    }

    static constexpr size_t kMaxCheckpoints = 12;
    std::vector<std::vector<PrefixCheckpoint>> slot_checkpoints;
    std::vector<NcPrefixKvTracker> slot_prefix_kv;
    std::vector<PrefixCheckpoint>& checkpoints_of(int slot) { return slot_checkpoints[(size_t)slot]; }
    const std::vector<PrefixCheckpoint>& checkpoints_of(int slot) const { return slot_checkpoints[(size_t)slot]; }
    NcPrefixKvTracker& prefix_kv_of(int slot) { return slot_prefix_kv[(size_t)slot]; }
    const NcPrefixKvTracker& prefix_kv_of(int slot) const { return slot_prefix_kv[(size_t)slot]; }
    std::vector<std::unique_ptr<strata::spec::SuffixDrafter>> slot_suffix_drafters;
    std::vector<size_t> slot_suffix_synced_len;
    int gdp_hist_slots = 0;
    double batch_spec_acc_ema[7] = {0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60};
    int    batch_spec_cooldown[7] = {};
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;
    double mtp_pos_acc[7] = {0.72, 0.50, 0.35, 0.25, 0.20, 0.16, 0.12};
    double mtp_step_ms[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    uint64_t mtp_cost_steps = 0;
    double lookup_acc_ema = 0.70;
    int lookup_cooldown = 0;

    strata::spec::SuffixDrafter* suffix_of(int slot) const {
        if (slot < 0 || (size_t)slot >= slot_suffix_drafters.size()) return nullptr;
        return slot_suffix_drafters[(size_t)slot].get();
    }

    void reset_suffix_slot(int slot) {
        if (slot >= 0 && (size_t)slot < slot_suffix_drafters.size()) {
            if (slot_suffix_drafters[(size_t)slot]) slot_suffix_drafters[(size_t)slot]->reset();
            if ((size_t)slot < slot_suffix_synced_len.size()) slot_suffix_synced_len[(size_t)slot] = 0;
        }
    }

    void reset_mtp_controller(int max_depth) {
        mtp_accept_ema = 0.70;
        mtp_eff_depth = max_depth;
        mtp_cooldown = 0;
        mtp_pos_acc[0] = 0.72; mtp_pos_acc[1] = 0.50; mtp_pos_acc[2] = 0.35;
        mtp_pos_acc[3] = 0.25; mtp_pos_acc[4] = 0.20; mtp_pos_acc[5] = 0.16; mtp_pos_acc[6] = 0.12;
        for (double& ms : mtp_step_ms) ms = 0.0;
        mtp_cost_steps = 0;
        lookup_acc_ema = 0.70;
        lookup_cooldown = 0;
        for (int i = 0; i < 7; ++i) {
            batch_spec_acc_ema[i] = 0.60;
            batch_spec_cooldown[i] = 0;
        }
    }

    void sync_suffix_and_append(int slot, const std::vector<int>& committed, int pending_token, int vocab_size) {
        strata::spec::SuffixDrafter* sd = suffix_of(slot);
        if (!sd) return;
        size_t& synced_len = slot_suffix_synced_len[(size_t)slot];
        if (committed.size() < synced_len) {
            sd->reset();
            synced_len = 0;
        }
        const bool initial_sync = (synced_len == 0);
        size_t start_i = synced_len;
        const size_t max_prompt_feed = sd->v3_enabled() ? 65536u : 16384u;
        if (start_i == 0 && committed.size() > max_prompt_feed) {
            start_i = committed.size() - max_prompt_feed;
        }
        for (size_t i = start_i; i < committed.size(); ++i) {
            if (committed[i] >= 0 && committed[i] < vocab_size) sd->append((int32_t)committed[i]);
        }
        if (initial_sync && sd->size() > 0) {
            sd->set_prompt_len(sd->size());
        }
        synced_len = committed.size();
        if (pending_token >= 0 && pending_token < vocab_size) {
            sd->append((int32_t)pending_token);
            synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    void unpin_all_moe_host_arenas() noexcept {
        bool any_pinned = false;
        for (auto& bw : blocks) {
            if (bw.moe.host_arena_pinned) { any_pinned = true; break; }
        }
        if (!any_pinned && mtp.moe.host_arena_pinned) any_pinned = true;
        if (!any_pinned) return;
        for (auto& g : gpus) {
            if (g.copy_stream) {
                (void)cudaSetDevice(g.dev_id);
                (void)cudaStreamSynchronize(g.copy_stream);
            }
        }
        if (!gpus.empty()) {
            (void)cudaSetDevice(gpus[0].dev_id);
        }
        int unpinned = 0, unpin_errs = 0;
        auto unpin_one = [&](MoeLayerWeights& m) {
            if (m.host_arena_pinned && m.host_arena) {
                const cudaError_t rc = cudaHostUnregister(m.host_arena.get());
                if (rc == cudaSuccess) {
                    ++unpinned;
                } else {
                    ++unpin_errs;
                    std::fprintf(stderr, "[nc] WARNING: cudaHostUnregister(%p, %zu B) failed: %s\n",
                                 static_cast<const void*>(m.host_arena.get()), m.host_arena_bytes,
                                 cudaGetErrorString(rc));
                    (void)cudaGetLastError();
                }
                m.host_arena_pinned = false;
            }
        };
        for (auto& bw : blocks) unpin_one(bw.moe);
        unpin_one(mtp.moe);
        if (unpin_errs > 0) {
            std::fprintf(stderr, "[nc] WARNING: Host expert unpin completed with %d errors (%d ok)\n",
                         unpin_errs, unpinned);
        }
    }

    ~Impl() {
        unpin_all_moe_host_arenas();
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            m.eprof_seed_hits.assign(hot_counts, hot_counts + E);
            m.eprof_max_seed = 0;
            for (int e = 0; e < E; ++e) if (hot_counts[e] > m.eprof_max_seed) m.eprof_max_seed = hot_counts[e];
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        } else {
            m.eprof_seed_hits.assign((size_t)E, 0);
            m.eprof_max_seed = 0;
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.w2_colmajor = nc_w2_colmajor_enabled() && ((L & 127) == 0) && ((I & 31) == 0);
        m.gpu_w2_colmajor = m.w2_colmajor && nc_w2_colmajor_gpu_enabled();
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena = nc_alloc_page_aligned_host(cur_off);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                        if (m.w2_colmajor) {
                            std::vector<uint8_t> tmp_p(eb.w2_packed), tmp_s(eb.w2_scale);
                            nc_dq::repack_ocp_mxfp4_w2_row_to_colmajor(
                                m.host_arena.get() + sl.w2_off, m.host_arena.get() + sl.s2_off,
                                tmp_p.data(), tmp_s.data(), L, I);
                            std::memcpy(m.host_arena.get() + sl.w2_off, tmp_p.data(), eb.w2_packed);
                            std::memcpy(m.host_arena.get() + sl.s2_off, tmp_s.data(), eb.w2_scale);
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                if (m.w2_colmajor && !m.gpu_w2_colmajor) {
                    if (!ensure_w2_repack_tmp(g, eb.w2_packed + eb.w2_scale, err)) return false;
                }
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    if (m.w2_colmajor && !m.gpu_w2_colmajor) {
                        copy_expert_h2d_async(g, m, m.gpu_slot_base(s, eb), m.host_w1_p(e), L, I, g.stream);
                    } else {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                    }
                }
                if (m.w2_colmajor && !m.gpu_w2_colmajor) NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            } else if (m.gpu_w2_colmajor) {
                                uint8_t* w2p = dst + eb.w1_packed + eb.w1_scale;
                                uint8_t* w2s = w2p + eb.w2_packed;
                                std::vector<uint8_t> tmp_p(eb.w2_packed), tmp_s(eb.w2_scale);
                                nc_dq::repack_ocp_mxfp4_w2_row_to_colmajor(w2p, w2s, tmp_p.data(), tmp_s.data(), L, I);
                                std::memcpy(w2p, tmp_p.data(), eb.w2_packed);
                                std::memcpy(w2s, tmp_s.data(), eb.w2_scale);
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native Zero-GGML GGUF Loaders (Weights Kept Quantized in VRAM!) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if (qt == NcQuantType::F32) g.max_f32_io = std::max(g.max_f32_io, (size_t)(N + K));
            if (qt == NcQuantType::F16) g.max_f16_io = std::max(g.max_f16_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        if (qt == NcQuantType::Q8_0 && nc_planar_q8_enabled() && (K & 255) == 0) {
            std::vector<uint8_t> pbuf(nb);
            nc_repack_q8_0_to_planar_host(buf.data(), pbuf.data(), N, K);
            NC_CUDA_CHECK(cudaMemcpy(out.raw, pbuf.data(), nb, cudaMemcpyHostToDevice));
            out.planar_q8 = true;
        } else {
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        }
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if (qt == NcQuantType::F32) g.max_f32_io = std::max(g.max_f32_io, (size_t)(total_N + K));
        if (qt == NcQuantType::F16) g.max_f16_io = std::max(g.max_f16_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            if (qt == NcQuantType::Q8_0 && nc_planar_q8_enabled() && (K & 255) == 0) {
                std::vector<uint8_t> pbuf(total_b);
                nc_repack_q8_0_to_planar_host(buf.data(), pbuf.data(), total_N, K);
                NC_CUDA_CHECK(cudaMemcpy(out.raw, pbuf.data(), total_b, cudaMemcpyHostToDevice));
                out.planar_q8 = true;
            } else {
                NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            }
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err, bool allow_q_stack = true) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        if (allow_q_stack) {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".attn_v.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 5;
            } else {
                // On GGUF packs where indexer.proj is F32 while q/k/v/indexer.attn_k share Q8_0 (or K-quant),
                // stack the 4 homogeneous projections into 1 GEMV/GEMM and evaluate indexer.proj lazily!
                std::vector<std::pair<std::string, int>> items4_qkvk = {
                    {bpref + ".attn_q.weight", q_dim},
                    {bpref + ".attn_k.weight", kv_dim},
                    {bpref + ".attn_v.weight", kv_dim},
                    {bpref + ".indexer.attn_k.weight", idx_k_dim},
                };
                if (!gguf_try_upload_linear_stacked(src, g, items4_qkvk, H, d.w_fused_in, stacked, err)) return false;
                if (stacked) {
                    d.fused_in_mode = 40;
                    if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
                } else {
                    std::vector<std::pair<std::string, int>> items4 = {
                        {bpref + ".attn_q.weight", q_dim},
                        {bpref + ".attn_k.weight", kv_dim},
                        {bpref + ".indexer.attn_k.weight", idx_k_dim},
                        {bpref + ".indexer.proj.weight", idx_w_dim},
                    };
                    if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
                    if (stacked) {
                        d.fused_in_mode = 4;
                        if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                    }
                }
            }
        }
        if (!stacked) {
            d.fused_in_mode = 0;
            if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
            if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
            if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err, bool allow_q_stack = true) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err, allow_q_stack);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.w2_colmajor = nc_w2_colmajor_enabled() && ((L & 127) == 0) && ((I & 31) == 0);
        m.gpu_w2_colmajor = m.w2_colmajor && nc_w2_colmajor_gpu_enabled();
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err, int colmajor_override = -1) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            const bool use_cm = (colmajor_override >= 0) ? (colmajor_override != 0) : m.w2_colmajor;
            if (use_cm) {
                nc_dq::convert_mxfp4_blk_to_ocp_colmajor(r2.data(),
                                                         dst + m.eb.w1_packed + m.eb.w1_scale,
                                                         dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                                         cfg.expert_latent_dim, cfg.expert_hidden_dim);
            } else {
                nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                                dst + m.eb.w1_packed + m.eb.w1_scale,
                                                dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                                cfg.expert_latent_dim, cfg.expert_hidden_dim);
            }
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            m.eprof_seed_hits.assign(hot_counts, hot_counts + E);
            m.eprof_max_seed = 0;
            for (int e = 0; e < E; ++e) if (hot_counts[e] > m.eprof_max_seed) m.eprof_max_seed = hot_counts[e];
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        } else {
            m.eprof_seed_hits.assign((size_t)E, 0);
            m.eprof_max_seed = 0;
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena = nc_alloc_page_aligned_host(cur_off);

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                if (m.w2_colmajor && !m.gpu_w2_colmajor) {
                    if (!ensure_w2_repack_tmp(g, m.eb.w2_packed + m.eb.w2_scale, err)) return false;
                }
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    if (m.w2_colmajor && !m.gpu_w2_colmajor) {
                        copy_expert_h2d_async(g, m, m.gpu_slot_base(s, m.eb), m.host_w1_p(e),
                                              cfg.expert_latent_dim, cfg.expert_hidden_dim, g.stream);
                    } else {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                    }
                }
                if (m.w2_colmajor && !m.gpu_w2_colmajor) NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr,
                                                      m.gpu_w2_colmajor ? 1 : 0)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr,
                                                  m.gpu_w2_colmajor ? 1 : 0)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    // Append K/V + normalized indexer-K into linear or bounded ring DsaCache.
    // When c.ring_window > 0 and spec_overflow_slot >= 0 (T==1 speculative draft at pos >= W),
    // writes into dedicated overflow row c.ring_window + spec_overflow_slot so committed ring slots stay untouched!
    void append_dsa_kv(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* p_k, const __nv_bfloat16* p_v, const __nv_bfloat16* p_ik,
                       int pos_start, int T, int spec_overflow_slot = -1) {
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        if (c.ring_window <= 0) {
            const NcDsaPageLayout pl = c.page_layout();
            nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type, pl);
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, c.idx_k_scale, c.idx_kv_type, pl);
            return;
        }
        const int W = c.ring_window;
        if (spec_overflow_slot >= 0 && T == 1) {
            const int dst = W + spec_overflow_slot;
            nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, dst, 1, cfg.head_dim, g.stream, c.kv_type);
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, dst, 1, idx_k_dim, g.stream, c.idx_k_scale, c.idx_kv_type);
            return;
        }
        int skip = (T > W) ? (T - W) : 0;
        const int rem_T = T - skip;
        const int p0 = pos_start + skip;
        const int off = p0 % W;
        const int n1 = std::min(rem_T, W - off);
        const __nv_bfloat16* k1  = p_k + (size_t)skip * kv_dim;
        const __nv_bfloat16* v1  = p_v + (size_t)skip * kv_dim;
        const __nv_bfloat16* ik1 = g.d_idx_kn + (size_t)skip * idx_k_dim;
        nc_kv_cache_append(k1, v1, c.k_cache, c.v_cache, off, n1, cfg.head_dim, g.stream, c.kv_type);
        nc_idx_k_cache_append(ik1, c.idx_k_cache, off, n1, idx_k_dim, g.stream, c.idx_k_scale, c.idx_kv_type);
        if (n1 < rem_T) {
            const int n2 = rem_T - n1;
            nc_kv_cache_append(k1 + (size_t)n1 * kv_dim, v1 + (size_t)n1 * kv_dim,
                               c.k_cache, c.v_cache, 0, n2, cfg.head_dim, g.stream, c.kv_type);
            nc_idx_k_cache_append(ik1 + (size_t)n1 * idx_k_dim, c.idx_k_cache,
                                  0, n2, idx_k_dim, g.stream, c.idx_k_scale, c.idx_kv_type);
        }
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, int spec_overflow_slot = -1) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const int sp_dsa_lin0 = prof.begin_gpu(ProfStage::DsaLinear, g.dev_id, g.stream);
        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 8 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 40) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q + q_dim;
                p_v  = p_k + kv_dim;
                p_ik = p_v + kv_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        prof.end_gpu(sp_dsa_lin0, g.stream);

        const int sp_dsa_attn = prof.begin_gpu(ProfStage::DsaIdxAttn, g.dev_id, g.stream);
        append_dsa_kv(g, d, c, cfg, p_k, p_v, p_ik, pos_start, T, spec_overflow_slot);

        // DSA is 100% NoPE (permutation-invariant over keys): when a bounded MTP ring wraps (pos >= W),
        // physical slots [0..W-1] (plus optional spec overflow slots [W..W+spec_overflow_slot]) hold the
        // exact W most recent committed keys + active speculative drafts.
        const int eff_pos = (c.ring_window > 0 && T == 1 && pos_start >= c.ring_window)
                            ? ((spec_overflow_slot >= 0) ? (c.ring_window + spec_overflow_slot) : (c.ring_window - 1))
                            : pos_start;

        const int32_t* sparse_ptr = nullptr;
        if (eff_pos + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 40) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 8 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);

            // Reuse idle d_fp8_deq during prefill (T > 6) to unlock 32-row batched Top-K with ZERO extra VRAM!
            uint32_t* tk_scratch = g.d_idx_topk_scratch;
            int tk_slots = g.idx_topk_scratch_slots;
            if (T > 6 && g.d_fp8_deq != nullptr && g.idx_topk_scratch_stride > 0) {
                const size_t deq_u32 = (g.fp8_deq_elems * sizeof(__nv_bfloat16)) / sizeof(uint32_t);
                const int deq_slots = (int)std::min<size_t>(32u, deq_u32 / g.idx_topk_scratch_stride);
                if (deq_slots > tk_slots) {
                    tk_scratch = reinterpret_cast<uint32_t*>(g.d_fp8_deq);
                    tk_slots = deq_slots;
                }
            }

            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            const NcDsaPageLayout pl = c.page_layout();
            const int tile_step = std::max(1, g.idx_tile);
            for (int t0 = 0; t0 < T; t0 += tile_step) {
                const int tc = std::min(tile_step, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    eff_pos + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, tk_scratch,
#if !defined(STRATA_USE_HIP)
                                    g.sm_version >= 80,
#else
                                    (nc_hip_has_gfx11_wmma(g.dev_id) && nc_hip_wmma_enabled()),
#endif
                                    g.idx_topk_scratch_stride,
                                    c.idx_k_scale, c.idx_kv_type,
                                    tk_slots, pl);
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (eff_pos + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) ||
                                    (T == 1 && mqa_max_kv >= 512) ||
                                    (T >= 2 && T <= 8 && mqa_max_kv >= 256);
        uint8_t* wo_q8 = (T <= 8 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         eff_pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type, c.page_layout());
        prof.end_gpu(sp_dsa_attn, g.stream);
        const int sp_dsa_wo = prof.begin_gpu(ProfStage::DsaLinear, g.dev_id, g.stream);
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
        prof.end_gpu(sp_dsa_wo, g.stream);
    }

    // Multi-slot batched DSA decode & verify (B*V <= 8 rows across independent slots): shares all Q/K/V/idx/wo projections!
    void run_dsa_mixer_batch(GpuCtx& g, const DsaWeights& d, int dsa_idx, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                             const int* slot_ids, const int* slot_positions, int B,
                             const uint8_t* x_q8_pre = nullptr, int V = 1) {
        const int T_tot     = B * V;
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const int sp_dsa_lin0 = prof.begin_gpu(ProfStage::DsaLinear, g.dev_id, g.stream);
        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_tot <= 8 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_tot, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }
        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_split_5_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                            g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_tot, g.stream);
        } else if (d.fused_in_mode == 40) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_split_4_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                            g.d_idx_k, idx_k_dim, T_tot, g.stream);
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_split_4_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                            g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_tot, g.stream);
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        prof.end_gpu(sp_dsa_lin0, g.stream);

        const int sp_dsa_attn = prof.begin_gpu(ProfStage::DsaIdxAttn, g.dev_id, g.stream);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T_tot, idx_k_dim, cfg.dsa_norm_eps, g.stream);

        bool any_sparse = false;
        for (int b = 0; b < B; ++b) {
            if (slot_positions[b] + V > cfg.dsa_topk) { any_sparse = true; break; }
        }
        if (any_sparse) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 40) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T_tot <= 8 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T_tot, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T_tot, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        NcDsaBatchArgs dargs{};
        const DsaCache& c0 = dsa_cache_of(slot_ids[0], dsa_idx);
        const NcKvType kv_type = c0.kv_type;
        const NcIdxKvType idx_kv_type = c0.idx_kv_type;
        dargs.off_v   = c0.off_v;
        dargs.off_ik  = c0.off_ik;
        dargs.off_isc = c0.off_isc;
        int mqa_max_kv = 0;
        for (int b = 0; b < B; ++b) {
            DsaCache& c = dsa_cache_of(slot_ids[b], dsa_idx);
            for (int v = 0; v < V; ++v) {
                const int r = b * V + v;
                dargs.k_cache[r]     = c.k_cache;
                dargs.v_cache[r]     = c.v_cache;
                dargs.idx_k_cache[r] = c.idx_k_cache;
                dargs.idx_k_scale[r] = c.idx_k_scale;
                dargs.page_ptrs[r]   = c.paged ? c.d_page_ptrs : nullptr;
                dargs.pos[r]         = slot_positions[b] + v;
                const int eff_kv = (dargs.pos[r] + 1 > cfg.dsa_topk) ? cfg.dsa_topk : (dargs.pos[r] + 1);
                if (eff_kv > mqa_max_kv) mqa_max_kv = eff_kv;
            }
        }
        nc_dsa_kv_idx_append_batch(p_k, p_v, g.d_idx_kn, dargs, T_tot, cfg.head_dim, idx_k_dim, g.stream, kv_type, idx_kv_type);

        const int32_t* sparse_ptr = nullptr;
        if (any_sparse) {
            nc_dsa_indexer_topk_batch(g.d_idx_q, p_iw, dargs, T_tot,
                                      g.d_idx_scores, g.d_idx_topk,
                                      cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                      g.stream, g.d_idx_topk_scratch,
                                      (T_tot <= g.idx_topk_scratch_slots) ? g.idx_topk_scratch_stride : 0u,
                                      idx_kv_type);
            sparse_ptr = g.d_idx_topk;
        }
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) ||
                                    (T_tot == 1 && mqa_max_kv >= 512) ||
                                    (T_tot >= 2 && T_tot <= 8 && mqa_max_kv >= 256);
        uint8_t* wo_q8 = (T_tot <= 8 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention_batch(p_q, dargs, T_tot, sparse_ptr, cfg.dsa_topk,
                               g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                               cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv_type);
        prof.end_gpu(sp_dsa_attn, g.stream);

        const int sp_dsa_wo = prof.begin_gpu(ProfStage::DsaLinear, g.dev_id, g.stream);
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T_tot, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
        prof.end_gpu(sp_dsa_wo, g.stream);
    }

    // KV-only DSA cache append for MTP catchup (out_h == nullptr): projects ONLY k, v, idx_k (skips Q, attn, wo!)
    void run_dsa_kv_only(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                         const __nv_bfloat16* x_in, int pos_start, int T,
                         const uint8_t* x_q8_pre = nullptr) {
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (nc_qtype_is_kquant(d.wk.qtype) || nc_qtype_is_kquant(d.w_fused_in.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }
        if (d.fused_in_mode == 0) {
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        } else if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_k  = g.d_dsa_fused + q_dim;
                p_v  = p_k + kv_dim;
                p_ik = p_v + kv_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, cfg.dsa_n_heads, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (d.fused_in_mode == 40) {
                if (T == 1) { p_k = g.d_dsa_fused + q_dim; p_v = p_k + kv_dim; p_ik = p_v + kv_dim; }
                else { nc_split_4_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim, g.d_idx_k, idx_k_dim, T, g.stream); }
            } else {
                nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                if (T == 1) { p_k = g.d_dsa_fused + q_dim; p_ik = p_k + kv_dim; }
                else { nc_split_4_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_idx_k, idx_k_dim, g.d_idx_w, cfg.dsa_n_heads, T, g.stream); }
            }
        }
        append_dsa_kv(g, d, c, cfg, p_k, p_v, p_ik, pos_start, T, -1);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const int sp_gdp_lin0 = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 8 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        prof.end_gpu(sp_gdp_lin0, g.stream);

        const int sp_gdp_rec = prof.begin_gpu(ProfStage::GdpConvRec, g.dev_id, g.stream);
        const bool rec = record_gdp_hist && (T <= gdp_hist_slots) && (st.ssm_hist != nullptr);
        uint8_t* onorm_q8 = (T <= 8 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        const bool use_fused_gdp = nc_fuse_gdp_enabled() && (T <= 8) &&
                                   cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                   cfg.gdp_num_householder == 3;
        if (use_fused_gdp) {
            nc_gdp_decode_fused(p_q, st.q_conv, w.q_conv1d,
                                p_k, st.k_conv, w.k_conv1d,
                                p_v, st.v_conv, w.v_conv1d,
                                p_g, p_d, p_b, w.A_log, w.dt_bias,
                                st.ssm, w.o_norm, g.d_gdp_onorm,
                                T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, cfg.norm_eps,
                                g.stream,
                                rec ? st.q_conv_hist : nullptr,
                                rec ? st.k_conv_hist : nullptr,
                                rec ? st.v_conv_hist : nullptr,
                                rec ? st.ssm_hist : nullptr,
                                cfg.is_gguf, cfg.gdp_hh_outer, onorm_q8);
            prof.end_gpu(sp_gdp_rec, g.stream);

            const int sp_gdp_wo = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
            nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
            prof.end_gpu(sp_gdp_wo, g.stream);
        } else {
            nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                                   p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                                   p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                                   T, g.stream,
                                   rec ? st.q_conv_hist : nullptr,
                                   rec ? st.k_conv_hist : nullptr,
                                   rec ? st.v_conv_hist : nullptr);

            const bool try_wmma_wy = (T >= 64 && !rec && nc_gdp_wmma_enabled() &&
                                      cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                      cfg.gdp_num_householder == 3 && g.d_fp8_deq != nullptr &&
                                      g.fp8_deq_elems * sizeof(__nv_bfloat16) >= nc_gdp_wmma_wy_workspace_bytes(16, cfg.gdp_n_v_heads));
            const bool try_wy = (!try_wmma_wy && T >= 32 && !rec && nc_gdp_wy_enabled() &&
                                 cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                 cfg.gdp_num_householder == 3 && g.d_fp8_deq != nullptr &&
                                 g.fp8_deq_elems * sizeof(__nv_bfloat16) >= nc_gdp_wy_workspace_bytes(32, cfg.gdp_n_v_heads));
            const bool try_prenorm = (!try_wmma_wy && !try_wy && T >= 64 && !rec && nc_gdp_prenorm_enabled() &&
                                      cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                      cfg.gdp_num_householder == 3 && g.d_fp8_deq != nullptr &&
                                      g.fp8_deq_elems * sizeof(__nv_bfloat16) >= nc_gdp_prenorm_workspace_bytes(32, cfg.gdp_n_v_heads));
            const bool ran_fast_gdp =
                (try_wmma_wy && nc_gdp_wmma_wy_prefill(g.d_fp8_deq, g.fp8_deq_elems * sizeof(__nv_bfloat16),
                                                       g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                                       p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                                       T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                                       cfg.is_gguf, cfg.gdp_hh_outer)) ||
                (try_wy && nc_gdp_wy_prefill(g.cublas, g.d_fp8_deq, g.fp8_deq_elems * sizeof(__nv_bfloat16),
                                             g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                             p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                             T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                             cfg.is_gguf, cfg.gdp_hh_outer)) ||
                (try_prenorm && nc_gdp_recurrence_prenorm(g.d_fp8_deq, g.fp8_deq_elems * sizeof(__nv_bfloat16),
                                                          g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                                          p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                                          T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                                          cfg.is_gguf, cfg.gdp_hh_outer));
            if (!ran_fast_gdp) {
                nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                  p_d, p_b,
                                  w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                  T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                  cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                  rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
            }
            prof.end_gpu(sp_gdp_rec, g.stream);

            const int sp_gdp_wo = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
            nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                                T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

            nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
            prof.end_gpu(sp_gdp_wo, g.stream);
        }
    }

    // Multi-slot batched GDP decode & verify (B*V <= 8 rows): shares fused_in + o_norm + wo across all B*V tokens!
    void run_gdp_mixer_batch(GpuCtx& g, const GdpWeights& w, int gdp_idx, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                             const int* slot_ids, int B,
                             const uint8_t* x_q8_pre = nullptr,
                             int V = 1, bool record_hist = false) {
        const int T_tot = B * V;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const int sp_gdp_lin0 = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_tot <= 8 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_tot, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }
        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_split_6_bf16(g.d_gdp_fused, g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                            g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_tot, g.stream);
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_split_5_bf16(g.d_gdp_fused, g.d_gdp_q, dq, g.d_gdp_k, dk,
                            g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_tot, g.stream);
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T_tot, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        prof.end_gpu(sp_gdp_lin0, g.stream);

        const int sp_gdp_rec = prof.begin_gpu(ProfStage::GdpConvRec, g.dev_id, g.stream);
        NcGdpBatchPtrs gptrs{};
        for (int b = 0; b < B; ++b) {
            GdpState& st = gdp_state_of(slot_ids[b], gdp_idx);
            gptrs.q_st[b] = st.q_conv;
            gptrs.k_st[b] = st.k_conv;
            gptrs.v_st[b] = st.v_conv;
            gptrs.ssm[b]  = st.ssm;
            if (record_hist) {
                // Disjoint slice [b*V .. b*V + V - 1] inside shared 8-entry rollback history (B*V <= gdp_hist_slots).
                const size_t h_off = (size_t)b * (size_t)V;
                gptrs.q_hist[b]   = st.q_conv_hist ? (st.q_conv_hist + h_off * (size_t)dq * 3) : nullptr;
                gptrs.k_hist[b]   = st.k_conv_hist ? (st.k_conv_hist + h_off * (size_t)dk * 3) : nullptr;
                gptrs.v_hist[b]   = st.v_conv_hist ? (st.v_conv_hist + h_off * (size_t)dv * 3) : nullptr;
                gptrs.ssm_hist[b] = st.ssm_hist    ? (st.ssm_hist    + h_off * (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim) : nullptr;
            }
        }
        uint8_t* onorm_q8 = (T_tot <= 8 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        const bool use_fused_gdp = (V == 1 && !record_hist) && nc_fuse_gdp_enabled() && (B <= 6) &&
                                   cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                   cfg.gdp_num_householder == 3;
        if (use_fused_gdp) {
            nc_gdp_decode_fused_batch(p_q, w.q_conv1d, p_k, w.k_conv1d, p_v, w.v_conv1d,
                                      p_g, p_d, p_b, w.A_log, w.dt_bias,
                                      gptrs, w.o_norm, g.d_gdp_onorm,
                                      B, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, cfg.norm_eps,
                                      g.stream, cfg.is_gguf, cfg.gdp_hh_outer, onorm_q8);
            prof.end_gpu(sp_gdp_rec, g.stream);

            const int sp_gdp_wo = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
            nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, B, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
            prof.end_gpu(sp_gdp_wo, g.stream);
        } else {
            nc_gdp_conv1d_silu_qkv_batch(p_q, g.d_gdp_q_c, w.q_conv1d, dq,
                                         p_k, g.d_gdp_k_c, w.k_conv1d, dk,
                                         p_v, g.d_gdp_v_c, w.v_conv1d, dv,
                                         gptrs, B, g.stream, V, record_hist);
            nc_gdp_recurrence_batch(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                    p_d, p_b,
                                    w.A_log, w.dt_bias, gptrs, g.d_gdp_o,
                                    B, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                    cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                    cfg.is_gguf, cfg.gdp_hh_outer, V, record_hist);
            prof.end_gpu(sp_gdp_rec, g.stream);

            const int sp_gdp_wo = prof.begin_gpu(ProfStage::GdpLinear, g.dev_id, g.stream);
            nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                                T_tot, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);
            nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T_tot, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
            prof.end_gpu(sp_gdp_wo, g.stream);
        }
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_gpu_tc_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_grp_pkt = false;
        bool use_zc_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int> cpu_tok_idx;
        std::vector<float> cpu_tok_wt;
        std::vector<int> cpu_grp_ext_off;
        struct StagedColdExp {
            int expert = 0;
            int tok_off = 0;
            int count = 0;
        };
        std::vector<StagedColdExp> staged_exps;
        std::vector<int32_t> staged_tok_idx;
        std::vector<float> staged_tok_wt;
        std::vector<int> promote_candidates;
    uint64_t pre_chunk_lru = 0;
    };

    void commit_completed_promotions(GpuCtx& g, MoeLayerWeights& m, int E) {
        if (!m.promo_in_flight || m.promo_ev == nullptr || cudaEventQuery(m.promo_ev) != cudaSuccess) return;
        NcSlotUpdateBatch upd{};
        upd.count = 0;
        for (int pi = 0; pi < m.promo_count; ++pi) {
            const int c = m.promo_cands[pi];
            const int sl = m.promo_slots[pi];
            if (g.arena_active) {
                if (sl < 0 || sl >= g.arena_exp_limit) continue;
                m.expert_to_slot[(size_t)c]    = sl;
                g.arena_slot_layer[(size_t)sl] = (int16_t)m.moe_idx;
                g.arena_slot_exp[(size_t)sl]   = (int16_t)c;
                g.arena_slot_lru[(size_t)sl]   = ++m.lru_clock;
            } else {
                m.expert_to_slot[(size_t)c]  = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            if (upd.count < NcSlotUpdateBatch::MAX_UPDATES) {
                upd.expert[upd.count] = c;
                upd.slot[upd.count]   = sl;
                upd.count++;
            }
        }
        if (m.d_expert_to_slot != nullptr && upd.count > 0) {
            nc_update_slot_table_batch(m.d_expert_to_slot, E, upd, g.stream);
        }
        m.promo_in_flight = false;
        m.promo_count = 0;
    }

    // ---- Persistent CPU cold-expert service thread for single-submission decode mailbox ----
    std::thread mb_thread;
    std::atomic<bool> mb_stop{false};
    std::atomic<uint64_t> mb_arm_epoch{0};
    std::atomic<bool> mb_step_done{true};
    std::atomic<int> mb_sleeping{0};
    std::mutex mb_mu;
    std::condition_variable mb_cv;

    bool     mb_in_flight = false;
    uint32_t mb_step_seq = 0;
    int      mb_step_T = 0;
    int      mb_step_L = 0;
    int      mb_step_I = 0;
    int      mb_step_E = 0;
    int      mb_step_K = 0;
    float    mb_step_clamp = 16.0f;
    int      mb_step_promote_thresh = 0;
    int      mb_step_n_layers = 0;
    std::vector<MoeLayerWeights*> mb_step_layers;
    std::vector<float> mb_local_lat;
    std::vector<float> mb_local_out;
    double   mb_last_cpu_compute_ms = 0.0;
    double   mb_last_cpu_merge_ms = 0.0;
    uint64_t mb_last_cpu_groups = 0;
    uint64_t mb_last_cpu_tasks = 0;

    void mb_service_loop() {
        if (cpu_pool) cpu_pool->pin_current_thread_as_worker0();
        uint64_t seen = 0;
        while (true) {
            uint64_t cur = mb_arm_epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                bool woke = false;
                for (int sp = 0; sp < 2000; ++sp) {
                    cur = mb_arm_epoch.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    nc_host_relax();
                }
                if (!woke && !mb_stop.load(std::memory_order_acquire)) {
                    const auto y0 = std::chrono::steady_clock::now();
                    for (int y = 0; ; ++y) {
                        std::this_thread::yield();
                        cur = mb_arm_epoch.load(std::memory_order_acquire);
                        if (cur != seen) { woke = true; break; }
                        if (mb_stop.load(std::memory_order_acquire)) break;
                        if ((y & 63) == 63 &&
                            std::chrono::steady_clock::now() - y0 >= std::chrono::milliseconds(2)) {
                            break;
                        }
                    }
                }
                if (!woke) {
                    if (mb_stop.load(std::memory_order_acquire)) break;
                    std::unique_lock<std::mutex> lk(mb_mu);
                    mb_sleeping.fetch_add(1, std::memory_order_seq_cst);
                    mb_cv.wait(lk, [&]() {
                        return mb_arm_epoch.load(std::memory_order_seq_cst) != seen ||
                               mb_stop.load(std::memory_order_seq_cst);
                    });
                    mb_sleeping.fetch_sub(1, std::memory_order_relaxed);
                    cur = mb_arm_epoch.load(std::memory_order_acquire);
                    if (cur == seen && mb_stop.load(std::memory_order_acquire)) break;
                }
            }
            seen = cur;
            if (mb_stop.load(std::memory_order_acquire)) break;

            GpuCtx& g = gpus[0];
            const uint32_t seq = mb_step_seq;
            const int n_layers = mb_step_n_layers;
            const int T = mb_step_T;
            const int L = mb_step_L;
            const int I = mb_step_I;
            const int E = mb_step_E;
            const float clamp_sc = mb_step_clamp;
            const size_t lat_bytes = (size_t)T * (size_t)L * sizeof(float);
            mb_last_cpu_compute_ms = 0.0;
            mb_last_cpu_merge_ms = 0.0;
            mb_last_cpu_groups = 0;
            mb_last_cpu_tasks = 0;

            CpuExpertGroup groups[NcMailLayerReq::MAX_PAIRS];
            int grp_exp[NcMailLayerReq::MAX_PAIRS];

            for (int l = 0; l < n_layers; ++l) {
                NcMailLayerReq& req = g.h_mb_req[l];
                int spin_cnt = 0;
                while (true) {
                    const uint32_t rs = nc_host_ld_acq_u32(&req.req_seq);
                    if ((int32_t)(rs - seq) >= 0) break;
                    if (nc_host_ld_acq_u32(&g.h_mb_ctrl->abort_flag) != 0u ||
                        mb_stop.load(std::memory_order_acquire)) {
                        goto step_exit;
                    }
                    if (++spin_cnt < 50000) {
                        nc_host_relax();
                    } else {
                        std::this_thread::yield();
                        spin_cnt = 0;
                    }
                }
                const int nc = std::min(req.n_cold, NcMailLayerReq::MAX_PAIRS);
                if (nc <= 0) continue;

                MoeLayerWeights* m = mb_step_layers[(size_t)l];
                int ng = 0;
                for (int i = 0; i < nc; ++i) {
                    const int e = req.cold_exp[i];
                    const int tok = req.cold_tok[i];
                    const float wt = req.cold_wt[i];
                    if (e < 0 || e >= E) continue;
                    int found = -1;
                    for (int gi = 0; gi < ng; ++gi) {
                        if (grp_exp[gi] == e && groups[gi].count < 8) { found = gi; break; }
                    }
                    if (found < 0) {
                        found = ng++;
                        grp_exp[found] = e;
                        CpuExpertGroup& cg = groups[found];
                        cg = CpuExpertGroup{};
                        cg.fmt       = m->slices[(size_t)e].fmt;
                        cg.w2_colmajor = m->w2_colmajor;
                        cg.w1_qtype  = m->w1_qtype;
                        cg.w2_qtype  = m->w2_qtype;
                        cg.w1_packed = m->host_w1_p(e);
                        cg.w1_scale  = m->host_w1_s(e);
                        cg.w2_packed = m->host_w2_p(e);
                        cg.w2_scale  = m->host_w2_s(e);
                        cg.count     = 0;
                    }
                    CpuExpertGroup& cg = groups[found];
                    cg.token_idx[cg.count] = tok;
                    cg.weight[cg.count]    = wt;
                    cg.count++;
                }

                if (ng > 0) {
                    // Copy coherent mapped latent ONCE into WB L1/L2 buffer, run AVX-512 pool into WB output,
                    // then stream write-only into mapped response + WC fence before & after resp_seq release!
                    std::memcpy(mb_local_lat.data(), req.latent, lat_bytes);
                    std::memset(mb_local_out.data(), 0, lat_bytes);
                    cpu_pool->run_groups(groups, ng, mb_local_lat.data(), mb_local_out.data(), T, L, I, clamp_sc);
                    if (prof.enabled) {
                        mb_last_cpu_compute_ms += cpu_pool->last_compute_ms();
                        mb_last_cpu_merge_ms   += cpu_pool->last_merge_ms();
                        mb_last_cpu_groups     += (uint64_t)ng;
                        mb_last_cpu_tasks      += (uint64_t)nc;
                    }
                    std::memcpy(g.h_mb_resp[l].cpu_out, mb_local_out.data(), lat_bytes);
                } else {
                    std::memset(g.h_mb_resp[l].cpu_out, 0, lat_bytes);
                }
                nc_host_wc_fence();
                nc_host_st_rel_u32(&g.h_mb_resp[l].resp_seq, seq);
                nc_host_wc_fence();
            }
        step_exit:
            mb_step_done.store(true, std::memory_order_release);
        }
    }

    void start_mb_service() {
        stop_mb_service();
        if (gpus.size() != 1 || gpus[0].d_mb_req == nullptr || gpus[0].mb_n_layers <= 0) return;
        mb_local_lat.assign((size_t)NcMailLayerReq::MAX_T * NcMailLayerReq::MAX_L, 0.0f);
        mb_local_out.assign((size_t)NcMailLayerReq::MAX_T * NcMailLayerReq::MAX_L, 0.0f);
        mb_stop.store(false, std::memory_order_release);
        mb_arm_epoch.store(0, std::memory_order_release);
        mb_step_done.store(true, std::memory_order_release);
        mb_sleeping.store(0, std::memory_order_release);
        mb_in_flight = false;
        mb_step_seq = 0;
        mb_thread = std::thread(&Impl::mb_service_loop, this);
    }

    void stop_mb_service() {
        if (mb_in_flight) abort_decode_mailbox();
        if (mb_thread.joinable()) {
            mb_stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(mb_mu);
                mb_cv.notify_all();
            }
            mb_thread.join();
        }
        mb_in_flight = false;
    }

    bool can_use_decode_mailbox(const NcConfig& cfg, const NcEngineOpts& opts, int T, bool do_dump) const {
        if (!nc_decode_mailbox_enabled() || do_dump) return false;
        if (T <= 0 || T > NcMailLayerReq::MAX_T) return false;
        if (gpus.size() != 1 || peer.active() || opts.elastic) return false;
        if (!mb_thread.joinable() || gpus[0].d_mb_req == nullptr || gpus[0].d_mb_resp == nullptr || gpus[0].d_mb_ctrl == nullptr) {
            return false;
        }
        if (cfg.num_moe_layers <= 0 || cfg.num_moe_layers > gpus[0].mb_n_layers) return false;
        if (cfg.num_experts_per_tok <= 0 || cfg.num_experts_per_tok > NcMailLayerReq::MAX_K) return false;
        if (cfg.expert_latent_dim <= 0 || cfg.expert_latent_dim > NcMailLayerReq::MAX_L) return false;
        if (T * cfg.num_experts_per_tok > NcMailLayerReq::MAX_PAIRS) return false;
        for (const auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (bw.moe.is_kquant || bw.moe.d_expert_to_slot == nullptr ||
                bw.moe.slices.empty() || bw.moe.slices[0].fmt != ExpertFmt::MXFP4) {
                return false;
            }
        }
        return true;
    }

    uint32_t arm_decode_mailbox(const NcConfig& cfg, int T, int promote_thresh) {
        GpuCtx& g = gpus[0];
        mb_step_layers.clear();
        mb_step_layers.reserve((size_t)cfg.num_moe_layers);
        for (auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            commit_completed_promotions(g, bw.moe, cfg.num_experts);
            mb_step_layers.push_back(&bw.moe);
        }
        nc_host_st_rel_u32(&g.h_mb_ctrl->abort_flag, 0u);
        nc_host_st_rel_u32(&g.h_mb_ctrl->timed_out_layer, 0u);
        nc_host_wc_fence();

        uint32_t seq = ++mb_step_seq;
        if (seq == 0u) seq = ++mb_step_seq;
        mb_step_T = T;
        mb_step_L = cfg.expert_latent_dim;
        mb_step_I = cfg.expert_hidden_dim;
        mb_step_E = cfg.num_experts;
        mb_step_K = cfg.num_experts_per_tok;
        mb_step_clamp = cfg.clamp_scale;
        mb_step_promote_thresh = promote_thresh;
        mb_step_n_layers = (int)mb_step_layers.size();
        mb_in_flight = true;
        mb_step_done.store(false, std::memory_order_release);
        mb_arm_epoch.fetch_add(1, std::memory_order_seq_cst);
        if (mb_sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mb_mu);
            mb_cv.notify_one();
        }
        return seq;
    }

    void queue_moe_router_mailbox(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                  const __nv_bfloat16* shortcut_in, int T,
                                  const uint8_t* shortcut_q8, int moe_idx, uint32_t seq) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        const size_t off_s1 = m.eb.w1_packed;
        const size_t off_w2 = off_s1 + m.eb.w1_scale;
        const size_t off_s2 = off_w2 + m.eb.w2_packed;

        const int sp_router = prof.begin_gpu(ProfStage::MoeRouter, g.dev_id, g.stream);
        const bool use_fused_rt = nc_fuse_router_enabled() && E <= 512;
        const bool use_w2_part  = nc_fuse_w2part_enabled() && g.d_mb_w2_part != nullptr && g.d_mb_tok_hot != nullptr;
        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        if (use_fused_rt) {
            nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_moe_router_topk_and_mail_publish(
                g.d_router_logits, m.router_biases, m.d_expert_to_slot, m.d_expert_pool,
                m.eb.total(), off_s1, off_w2, off_s2,
                g.d_latent_in, use_w2_part ? nullptr : g.d_latent_accum,
                g.d_mb_hot_groups, g.d_mb_hot_toks, g.d_mb_hot_wts,
                g.d_mb_hot_ngrp, g.d_mb_n_cold,
                g.d_mb_req + moe_idx, T, E, K, L,
                cfg.routed_scale, cfg.router_bias_in_score_space, seq, g.stream,
                use_w2_part ? g.d_mb_tok_hot : nullptr);
        } else {
            nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                               T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
            nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_moe_mail_publish(g.d_topk_ids, g.d_topk_wts, m.d_expert_to_slot, m.d_expert_pool,
                                m.eb.total(), off_s1, off_w2, off_s2,
                                g.d_latent_in, use_w2_part ? nullptr : g.d_latent_accum,
                                g.d_mb_hot_groups, g.d_mb_hot_toks, g.d_mb_hot_wts,
                                g.d_mb_hot_ngrp, g.d_mb_n_cold,
                                g.d_mb_req + moe_idx, T, E, K, L, seq, g.stream,
                                use_w2_part ? g.d_mb_tok_hot : nullptr);
        }
        prof.end_gpu(sp_router, g.stream);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        const int kick = nc_decode_mailbox_kick();
        if ((kick == 1 && moe_idx == 0) || (kick > 1 && (moe_idx % kick) == 0)) {
            (void)cudaStreamQuery(g.stream);
        }
#endif
    }

    void queue_moe_routed_mailbox(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                  __nv_bfloat16* routed_out, int T, int moe_idx, uint32_t seq) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int K = cfg.num_experts_per_tok;
        const bool use_w2_part = nc_fuse_w2part_enabled() && g.d_mb_w2_part != nullptr && g.d_mb_tok_hot != nullptr;

        const int sp_gpu_exp = prof.begin_gpu(ProfStage::MoeGpuExp, g.dev_id, g.stream);
        nc_mxfp4_experts_gpu_grouped(
            g.d_latent_in, g.d_mb_hot_groups, T * K,
            g.d_mb_hot_toks, g.d_mb_hot_wts,
            g.d_moe_inter, use_w2_part ? nullptr : g.d_latent_accum,
            L, I, cfg.clamp_scale, g.stream, false, 0, g.d_mb_hot_ngrp,
            use_w2_part ? g.d_mb_w2_part : nullptr, m.gpu_w2_colmajor);
        prof.end_gpu(sp_gpu_exp, g.stream);

        const int sp_lat = prof.begin_gpu(ProfStage::MoeLatentOut, g.dev_id, g.stream);
        uint8_t* lat_q8 = (T <= 8 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_moe_mb_wait_and_rmsnorm(
            use_w2_part ? nullptr : g.d_latent_accum, g.d_mb_n_cold, g.d_mb_resp + moe_idx, g.d_mb_ctrl,
            moe_idx, seq, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps,
            g.stream, lat_q8, nc_decode_mailbox_timeout_ns(),
            use_w2_part ? g.d_mb_w2_part : nullptr,
            use_w2_part ? g.d_mb_tok_hot : nullptr);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        prof.end_gpu(sp_lat, g.stream);
    }

    void abort_decode_mailbox() {
        if (!mb_in_flight) return;
        if (!gpus.empty() && gpus[0].h_mb_ctrl != nullptr) {
            nc_host_st_rel_u32(&gpus[0].h_mb_ctrl->abort_flag, 1u);
            nc_host_wc_fence();
        }
        while (!mb_step_done.load(std::memory_order_acquire)) {
            nc_host_relax();
        }
        if (!gpus.empty() && gpus[0].stream != nullptr) {
            cudaSetDevice(gpus[0].dev_id);
            (void)cudaStreamSynchronize(gpus[0].stream);
        }
        if (!gpus.empty() && gpus[0].h_mb_ctrl != nullptr) {
            nc_host_st_rel_u32(&gpus[0].h_mb_ctrl->abort_flag, 0u);
            nc_host_st_rel_u32(&gpus[0].h_mb_ctrl->timed_out_layer, 0u);
            nc_host_wc_fence();
        }
        mb_in_flight = false;
    }

    bool finish_decode_mailbox_step(NcStats& stats, std::string& err) {
        if (!mb_in_flight) return true;
        while (!mb_step_done.load(std::memory_order_acquire)) {
            nc_host_relax();
        }
        mb_in_flight = false;
        GpuCtx& g = gpus[0];
        const uint32_t to_layer = nc_host_ld_acq_u32(&g.h_mb_ctrl->timed_out_layer);
        const uint32_t ab_flag  = nc_host_ld_acq_u32(&g.h_mb_ctrl->abort_flag);
        if (to_layer != 0u || ab_flag != 0u) {
            nc_host_st_rel_u32(&g.h_mb_ctrl->abort_flag, 0u);
            nc_host_st_rel_u32(&g.h_mb_ctrl->timed_out_layer, 0u);
            nc_host_wc_fence();
            err = "Decode mailbox aborted/timed out at MoE layer " + std::to_string(to_layer > 0 ? (int)to_layer - 1 : -1);
            return false;
        }

        const int T = mb_step_T;
        const int E = mb_step_E;
        const int K = mb_step_K;
        const int total_pairs = T * K;
        const int promote_thresh = mb_step_promote_thresh;
        const int bkt = (T == 1) ? 1 : 2;

        if (prof.enabled) {
            prof.cpu_worker_compute_ms += mb_last_cpu_compute_ms;
            prof.cpu_worker_merge_ms   += mb_last_cpu_merge_ms;
            prof.cpu_groups            += mb_last_cpu_groups;
            prof.cpu_tasks             += mb_last_cpu_tasks;
        }

        for (int l = 0; l < mb_step_n_layers; ++l) {
            MoeLayerWeights& m = *mb_step_layers[(size_t)l];
            const NcMailLayerReq& req = g.h_mb_req[l];
            const uint64_t pre_step_lru = m.lru_clock;
            int best_cand = -1;
            uint32_t best_hits = (promote_thresh > 0) ? ((uint32_t)promote_thresh - 1u) : UINT32_MAX;

            for (int i = 0; i < total_pairs; ++i) {
                const int e = req.all_ids[i];
                if (e < 0 || e >= E) continue;
                stats.total_expert_lookups++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                const int sl = m.expert_to_slot[(size_t)e];
                if (sl >= 0) {
                    stats.vram_expert_hits++;
                    touch_slot_lru(g, m, sl);
                } else {
                    stats.cpu_expert_misses++;
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        const uint32_t h = ++m.expert_hits[(size_t)e];
                        if (h > best_hits) {
                            best_hits = h;
                            best_cand = e;
                        }
                    }
                }
            }
            if (prof.enabled) {
                prof.hits[bkt]    += (uint64_t)req.n_hot;
                prof.lookups[bkt] += (uint64_t)(req.n_hot + req.n_cold);
            }

            const int cur_moe_idx = promo_layer_seen++;
            const int promo_cap = std::clamp(step_promo_cap, 1, 28);
            const int n_moe_tot = std::max(1, (int)mb_step_layers.size());
            const bool layer_turn_ok = (promo_cap >= n_moe_tot) ||
                                       (cur_moe_idx >= promo_layer_cursor) ||
                                       (promo_layer_cursor + promo_cap > n_moe_tot &&
                                        cur_moe_idx < (promo_layer_cursor + promo_cap) - n_moe_tot);
            if (promote_thresh > 0 && decode_promos_this_step < promo_cap && layer_turn_ok &&
                best_cand >= 0 && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
                const bool zero_copy = m.host_arena_pinned;
                const int ri = g.promo_ring_cur;
                if (zero_copy || (g.h_promo_ring[ri] != nullptr && cudaEventQuery(g.promo_ring_ev[ri]) == cudaSuccess)) {
                    const uint64_t safe_ts_cap = std::min(pre_step_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
                    const int victim_slot = find_promo_victim_slot(g, m, best_cand, safe_ts_cap, false, nullptr, 0);
                    if (victim_slot >= 0) {
                        const int old_e = g.arena_active ? (int)g.arena_slot_exp[(size_t)victim_slot]
                                                         : m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) {
                            m.expert_to_slot[(size_t)old_e] = -1;
                            if (m.d_expert_to_slot != nullptr) {
                                NcSlotUpdateBatch ev_u{};
                                ev_u.expert[0] = old_e;
                                ev_u.slot[0]   = -1;
                                ev_u.count     = 1;
                                nc_update_slot_table_batch(m.d_expert_to_slot, E, ev_u, g.stream);
                            }
                        }
                        if (g.arena_active) {
                            g.arena_slot_exp[(size_t)victim_slot] = -1;
                        } else {
                            m.slot_to_expert[(size_t)victim_slot] = -1;
                        }
                        const uint8_t* h_src = m.host_w1_p(best_cand);
                        if (!zero_copy) {
                            std::memcpy(g.h_promo_ring[ri], h_src, m.eb.total());
                            h_src = g.h_promo_ring[ri];
                        }
                        copy_expert_h2d_async(g, m, m.gpu_slot_base(victim_slot, m.eb),
                                              h_src, arena_repack_L, arena_repack_I, g.copy_stream);
                        if (!zero_copy) {
                            cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                            g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                        }
                        m.promo_cands[0] = best_cand;
                        m.promo_slots[0] = victim_slot;
                        m.expert_hits[(size_t)best_cand] = 0;
                        cudaEventRecord(m.promo_ev, g.copy_stream);
                        m.promo_count = 1;
                        m.promo_in_flight = true;
                        decode_promos_this_step += 1;
                        stats.lru_promotions++;
                    }
                }
            }
        }
        return true;
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
        commit_completed_promotions(g, m, E);

        const bool use_zc = (T <= GpuCtx::ZC_MAX_T && K <= GpuTaskPacket::MAX_K &&
                             nc_zerocopy_t6_enabled() && g.d_router_d2h_mapped != nullptr);
        const bool single_d2h = (!use_zc && T == 1 && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        int32_t* d_tids = use_zc     ? reinterpret_cast<int32_t*>(g.d_router_d2h_mapped + GpuCtx::ROUTER_IDS_OFF)
                        : single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = use_zc     ? reinterpret_cast<float*>(g.d_router_d2h_mapped + GpuCtx::ROUTER_WTS_OFF)
                        : single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 64) : g.d_topk_wts;
        float*   d_latf = use_zc     ? reinterpret_cast<float*>(g.d_router_d2h_mapped + GpuCtx::ROUTER_LAT_OFF)
                        : single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 128) : g.d_latent_in_f32;

        const int sp_router = prof.begin_gpu(ProfStage::MoeRouter, g.dev_id, g.stream);
        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T == 1 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        // Fold d_latent_accum zeroing into bf16->f32 kernel (eliminates 28 SDMA cudaMemsetAsync switches/step!)
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, g.d_latent_accum);

        if (!use_zc) {
            if (single_d2h) {
                cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, 128u + (size_t)L * sizeof(float),
                                cudaMemcpyDeviceToHost, g.stream);
            } else {
                cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            }
        }
        cudaEventRecord(g.ev_router, g.stream);
        prof.end_gpu(sp_router, g.stream);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        // Kick WDDM queue immediately so GPU executes router + mixer + shared in parallel!
        (void)cudaStreamQuery(g.stream);
#endif
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int sp_sh = prof.begin_gpu(ProfStage::MoeShared, g.dev_id, g.stream);
        const int I = cfg.expert_hidden_dim;
        const bool fused_sh = nc_fuse_ffn_enabled() && T <= 8 && ffn_q8 != nullptr &&
                              g.d_act_q8_out != nullptr && nc_qtype_is_kquant(m.shared_w2.qtype) &&
                              nc_kquant_linear_relu2_q8(ffn_q8, m.shared_w1, g.d_act_q8_out, T, cfg.clamp_scale, g.stream);
        if (fused_sh) {
            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream,
                      g.d_act_q8_out, g.d_act_q8_out, g.fp8_deq_elems);
        } else {
            nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
            uint8_t* sh_q8 = (T <= 8 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
            nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        prof.end_gpu(sp_sh, g.stream);
        // On Windows WDDM, flushing after shared FFN overlaps large prefill chunks (+9% pp)
        // without paying +56/step WDDM submit latency during small-batch decode (T<=8).
        if (T > 8 && nc_wddm_kick_enabled()) {
            (void)cudaStreamQuery(g.stream);
        }
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        const auto p_t0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cudaEventSynchronize(g.ev_router);
        const auto p_t1 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof.enabled) {
            prof.cpu_ev_router_wait_ms += std::chrono::duration<double, std::milli>(p_t1 - p_t0).count();
        }

        plan.cpu_groups.clear();
        plan.cpu_tok_idx.clear();
        plan.cpu_tok_wt.clear();
        plan.cpu_grp_ext_off.clear();
        plan.staged_exps.clear();
        plan.staged_tok_idx.clear();
        plan.staged_tok_wt.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_gpu_tc_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        const bool use_zc = (T <= GpuCtx::ZC_MAX_T && K <= GpuTaskPacket::MAX_K &&
                             nc_zerocopy_t6_enabled() && g.d_router_d2h_mapped != nullptr);
        plan.use_grp_pkt = (plan.use_grouped_gpu && T <= GpuCtx::ZC_MAX_T &&
                            T * K <= GpuGroupPacket::MAX_TASKS && g.h_grp_pkt != nullptr);
        plan.use_zc_pkt = use_zc && ((plan.use_task_pkt && g.d_task_pkt_mapped != nullptr) ||
                                     (plan.use_grp_pkt && g.d_grp_pkt_mapped != nullptr));

        const bool single_d2h = (!use_zc && T == 1 && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const int32_t* h_tids = use_zc     ? reinterpret_cast<const int32_t*>(g.h_router_d2h + GpuCtx::ROUTER_IDS_OFF)
                              : single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = use_zc     ? reinterpret_cast<const float*>(g.h_router_d2h + GpuCtx::ROUTER_WTS_OFF)
                              : single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 64) : g.h_topk_wts;
        const float*   h_latf = use_zc     ? reinterpret_cast<const float*>(g.h_router_d2h + GpuCtx::ROUTER_LAT_OFF)
                              : single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 128) : g.h_latent_in;

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    touch_slot_lru(g, m, slot);
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        m.expert_hits[(size_t)e]++;
                    }
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w2_colmajor = m.w2_colmajor;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    if (!plan.use_zc_pkt) {
                        cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                        cudaMemcpyHostToDevice, g.stream);
                    } else if (m.is_kquant) {
                        // Compute-queue copy avoids both WDDM SDMA switch and uncached PCIe fan-out
                        nc_copy_u4(g.d_task_pkt + pkt_slot, g.d_task_pkt_mapped + pkt_slot,
                                   (int)(sizeof(GpuTaskPacket) / 16u), g.stream);
                    }
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else if (T <= 6 && !peer.active() && T * K <= 64) {
            // Fast small-batch path (B=2..6): avoid clearing/scanning 512 buckets x 3 per MoE layer,
            // and dispatch cold CPU groups BEFORE GPU packet staging for earlier CPU/GPU overlap!
            // Invariant: both T<=6 and T>6 paths clear every populated bucket before exit.
#ifndef NDEBUG
            for (int e = 0; e < E; ++e) {
                assert(gpu_buckets[(size_t)e].empty() && cpu_buckets[(size_t)e].empty());
            }
#endif
            if (!plan.use_grp_pkt && g.h2d_groups_pending) {
                cudaEventSynchronize(g.ev_h2d_groups);
                g.h2d_groups_pending = false;
            }
            int touched_gpu[64], n_tg = 0;
            int touched_cpu[64], n_tc = 0;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    if (T >= 256 && (size_t)e < m.prompt_hits.size()) m.prompt_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        touch_slot_lru(g, m, slot);
                        if (gpu_buckets[(size_t)e].empty()) touched_gpu[n_tg++] = e;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        if (cpu_buckets[(size_t)e].empty()) touched_cpu[n_tc++] = e;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            std::sort(touched_cpu, touched_cpu + n_tc);
            std::sort(touched_gpu, touched_gpu + n_tg);

            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 && n_tc > 0) {
                uint32_t best_h = (uint32_t)promote_thresh - 1u;
                int best_e = -1;
                for (int ci = 0; ci < n_tc; ++ci) {
                    int e = touched_cpu[ci];
                    if (m.expert_to_slot[(size_t)e] < 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] > best_h) {
                        best_h = m.expert_hits[(size_t)e];
                        best_e = e;
                    }
                }
                if (best_e >= 0) plan.promote_candidates.push_back(best_e);
            }

            // Build cold CPU groups FIRST and wake CPU worker pool immediately before GPU packet copy!
            for (int ci = 0; ci < n_tc; ++ci) {
                int e = touched_cpu[ci];
                auto& cb = cpu_buckets[(size_t)e];
                int c = (int)cb.size();
                CpuExpertGroup cg;
                cg.fmt       = m.slices[(size_t)e].fmt;
                cg.w2_colmajor = m.w2_colmajor;
                cg.w1_qtype  = m.w1_qtype;
                cg.w2_qtype  = m.w2_qtype;
                cg.w1_packed = m.host_w1_p(e);
                cg.w1_scale  = m.host_w1_s(e);
                cg.w2_packed = m.host_w2_p(e);
                cg.w2_scale  = m.host_w2_s(e);
                cg.count     = c;
                for (int j = 0; j < c; ++j) {
                    cg.token_idx[j] = cb[(size_t)j].first;
                    cg.weight[j]    = cb[(size_t)j].second;
                }
                plan.cpu_groups.push_back(cg);
                cb.clear();
            }
            if (!plan.cpu_groups.empty()) {
                const int cslot = g.cpu_ring_cur;
                g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
                if (g.cpu_ring_busy[cslot]) {
                    cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                    g.cpu_ring_busy[cslot] = false;
                }
                plan.cpu_slot = cslot;
                float* h_cpu = g.h_latent_cpu_ring[cslot];
                std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
                if (overlap_cpu) {
                    cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                                 h_latf, h_cpu, T, L,
                                                 cfg.expert_hidden_dim, cfg.clamp_scale);
                    plan.cpu_async_started = true;
                }
            }

            const size_t max_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            int tok_off = 0, grp_cnt = 0;
            GpuExpertGroup* dst_grps = g.h_groups;
            int32_t* dst_toks = g.h_task_tok;
            float* dst_wts = g.h_task_wt;
            if (plan.use_grp_pkt) {
                const int gslot = g.grp_pkt_cur;
                g.grp_pkt_cur = (gslot + 1) % GpuCtx::TASK_PKT_RING;
                plan.grp_pkt_slot = gslot;
                dst_grps = g.h_grp_pkt[gslot].groups;
                dst_toks = g.h_grp_pkt[gslot].tok_idx;
                dst_wts  = g.h_grp_pkt[gslot].weights;
            }
            for (int gi = 0; gi < n_tg; ++gi) {
                int e = touched_gpu[gi];
                auto& gb = gpu_buckets[(size_t)e];
                int slot = m.expert_to_slot[(size_t)e];
                for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                    int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                    GpuExpertGroup grp;
                    grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                    grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                    grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                    grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                    grp.tok_offset = tok_off;
                    grp.count      = c;
                    dst_grps[grp_cnt++] = grp;
                    for (int j = 0; j < c; ++j) {
                        dst_toks[tok_off + j] = gb[i + j].first;
                        dst_wts[tok_off + j]  = gb[i + j].second;
                    }
                    tok_off += c;
                }
                gb.clear();
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            if (grp_cnt > 0) {
                if (plan.use_grp_pkt) {
                    if (!plan.use_zc_pkt) {
                        cudaMemcpyAsync(g.d_grp_pkt + plan.grp_pkt_slot, g.h_grp_pkt + plan.grp_pkt_slot,
                                        sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, g.stream);
                    } else {
                        nc_copy_u4(g.d_grp_pkt + plan.grp_pkt_slot, g.d_grp_pkt_mapped + plan.grp_pkt_slot,
                                   (int)(sizeof(GpuGroupPacket) / 16u), g.stream);
                    }
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        } else {
            if (!plan.use_grp_pkt && g.h2d_groups_pending) {
                cudaEventSynchronize(g.ev_h2d_groups);
                g.h2d_groups_pending = false;
            }
            if (peer.active() && peer.h2d_groups_pending) {
                cudaSetDevice(peer.dev_id);
                cudaEventSynchronize(peer.ev_h2d_groups);
                peer.h2d_groups_pending = false;
                cudaSetDevice(g.dev_id);
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    if (T >= 256 && (size_t)e < m.prompt_hits.size()) m.prompt_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        touch_slot_lru(g, m, slot);
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
#if !defined(STRATA_USE_HIP)
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
#else
            const bool hip_wmma_on = nc_hip_wmma_enabled();
            const bool mxfp4_tc_shape = (hip_wmma_on && nc_hip_has_gfx11_wmma(g.dev_id) &&
                                         !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
#endif
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
#if defined(STRATA_USE_HIP)
            // On RDNA3 (gfx1100), coalesced BK=128 WMMA BF16 beats 0B-SMEM uint4 starting at cnt >= 8
            // (measured on 599 MiB cold VRAM: 1.20x at cnt=8, 1.91x at cnt=16, 2.45x at cnt=20, 3.70x at cnt=32).
            // Partition h_groups into [0..n_gpu_tc_groups) with 8<=cnt<=64 and [n_gpu_tc_groups..grp_cnt) with cnt<8.
            const bool hip_hybrid_tc = (T >= 32 && mxfp4_tc_shape);
            const size_t max_gpu_g  = base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && peer.sm_version >= 80 && mxfp4_tc_shape) ? 64 : base_gpu_g;
#else
            const bool hip_hybrid_tc = false;
            const size_t max_gpu_g  = (T >= 32 && g.sm_version >= 80 && mxfp4_tc_shape) ? 64 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && peer.sm_version >= 80 && mxfp4_tc_shape) ? 64 : base_gpu_g;
#endif
            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            GpuExpertGroup* dst_grps = g.h_groups;
            int32_t* dst_toks = g.h_task_tok;
            float* dst_wts = g.h_task_wt;
            if (plan.use_grp_pkt) {
                const int gslot = g.grp_pkt_cur;
                g.grp_pkt_cur = (gslot + 1) % GpuCtx::TASK_PKT_RING;
                plan.grp_pkt_slot = gslot;
                dst_grps = g.h_grp_pkt[gslot].groups;
                dst_toks = g.h_grp_pkt[gslot].tok_idx;
                dst_wts  = g.h_grp_pkt[gslot].weights;
            }
            if (hip_hybrid_tc) {
                for (int e = 0; e < E; ++e) {
                    const auto& gb = gpu_buckets[(size_t)e];
                    if (gb.size() < 8) continue;
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i + 8 <= gb.size(); ) {
                        int c = (int)std::min<size_t>(64, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        dst_grps[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            dst_toks[tok_off + j] = gb[i + j].first;
                            dst_wts[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                        i += (size_t)c;
                    }
                }
                plan.n_gpu_tc_groups = grp_cnt;
            }
            // Pre-decide CPU vs PCIe-staged GPU split across all non-empty cold experts for this layer
            const int cold_min = nc_prefill_gpu_cold_min();
            const bool dyn_split = nc_prefill_dynamic_split_enabled();
            const bool stage_buf_ok = (g.d_cold_stage != nullptr) ||
                (g.d_fp8_deq != nullptr &&
                 g.fp8_deq_elems * sizeof(__nv_bfloat16) >= (size_t)(GpuCtx::COLD_STAGE_RING * g.cold_stage_cap) * m.eb.total());
            const bool stage_capable =
                ((dyn_split || cold_min > 0) && T >= 256 &&
                 !m.is_kquant && !peer.active() && !m.slices.empty() &&
                 g.cold_stage_cap >= 2 && m.eb.total() > 0 &&
                 m.eb.total() <= g.cold_stage_eb_bytes &&
                 stage_buf_ok &&
                 g.h_cold_stage[0] != nullptr);
            std::vector<uint8_t> cold_stage_mask;
            if (stage_capable && dyn_split) {
                std::vector<int> cold_ids;
                std::vector<int> cold_cnts;
                cold_ids.reserve((size_t)E);
                cold_cnts.reserve((size_t)E);
                for (int e = 0; e < E; ++e) {
                    const auto& cb = cpu_buckets[(size_t)e];
                    if (!cb.empty() && m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) {
                        cold_ids.push_back(e);
                        cold_cnts.push_back((int)cb.size());
                    }
                }
                if (!cold_ids.empty()) {
                    const auto sp = nc_prefill_split_params();
                    size_t res_gpu_tasks = 0;
                    for (int e = 0; e < E; ++e) res_gpu_tasks += gpu_buckets[(size_t)e].size();
                    // Account for overlapped GPU mixer + shared + resident VRAM expert work before PCIe staging!
                    const double gpu_headstart_us = (double)T * sp.t_gpu_base_per_tok + (double)res_gpu_tasks * sp.t_gpu_tok_us;
                    std::vector<uint8_t> is_gpu;
                    if (nc_plan_cold_expert_split(cold_cnts, sp, is_gpu, gpu_headstart_us) > 0) {
                        cold_stage_mask.assign((size_t)E, 0u);
                        for (size_t i = 0; i < cold_ids.size(); ++i) {
                            cold_stage_mask[(size_t)cold_ids[i]] = is_gpu[i];
                        }
                    }
                }
            }

            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    size_t i0 = 0;
                    if (hip_hybrid_tc && gb.size() >= 8) {
                        // Advance past the chunks already emitted in the WMMA pass above
                        while (i0 + 8 <= gb.size()) i0 += std::min<size_t>(64, gb.size() - i0);
                    }
                    for (size_t i = i0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        dst_grps[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            dst_toks[tok_off + j] = gb[i + j].first;
                            dst_wts[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            peer.h_groups[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                const auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    const bool stage_to_gpu = stage_capable && m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 &&
                        (dyn_split ? (!cold_stage_mask.empty() && cold_stage_mask[(size_t)e] != 0u)
                                   : (cold_min > 0 && (int)cb.size() >= cold_min));
                    if (stage_to_gpu) {
                        const int off = (int)plan.staged_tok_idx.size();
                        const int c = (int)cb.size();
                        for (int j = 0; j < c; ++j) {
                            plan.staged_tok_idx.push_back(cb[(size_t)j].first);
                            plan.staged_tok_wt.push_back(cb[(size_t)j].second);
                        }
                        plan.staged_exps.push_back({e, off, c});
                    } else {
                        const int cap = nc_cpu_max_group();
                        const size_t step = (cap > 0) ? (size_t)cap : cb.size();
                        for (size_t i = 0; i < cb.size(); i += step) {
                            int c = (int)std::min<size_t>(step, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w2_colmajor = m.w2_colmajor;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            if (c <= 8) {
                                for (int j = 0; j < c; ++j) {
                                    cg.token_idx[j] = cb[i + j].first;
                                    cg.weight[j]    = cb[i + j].second;
                                }
                                plan.cpu_grp_ext_off.push_back(-1);
                            } else {
                                const int off = (int)plan.cpu_tok_idx.size();
                                for (int j = 0; j < c; ++j) {
                                    plan.cpu_tok_idx.push_back(cb[i + j].first);
                                    plan.cpu_tok_wt.push_back(cb[i + j].second);
                                }
                                plan.cpu_grp_ext_off.push_back(off);
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            if (plan.staged_exps.size() > 1) {
                std::sort(plan.staged_exps.begin(), plan.staged_exps.end(),
                          [](const MoeDispatchPlan::StagedColdExp& a, const MoeDispatchPlan::StagedColdExp& b) {
                              return a.count > b.count;
                          });
            }
            for (size_t gi = 0; gi < plan.cpu_groups.size(); ++gi) {
                const int off = plan.cpu_grp_ext_off[gi];
                if (off >= 0) {
                    plan.cpu_groups[gi].ext_token_idx = plan.cpu_tok_idx.data() + off;
                    plan.cpu_groups[gi].ext_weight    = plan.cpu_tok_wt.data() + off;
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (plan.use_grp_pkt) {
                    if (!plan.use_zc_pkt) {
                        cudaMemcpyAsync(g.d_grp_pkt + plan.grp_pkt_slot, g.h_grp_pkt + plan.grp_pkt_slot,
                                        sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, g.stream);
                    } else {
                        // Stage mapped host packet into L2-cached VRAM via 1-block compute copy (0 SDMA switch, 0 PCIe fan-out!)
                        nc_copy_u4(g.d_grp_pkt + plan.grp_pkt_slot, g.d_grp_pkt_mapped + plan.grp_pkt_slot,
                                   (int)(sizeof(GpuGroupPacket) / 16u), g.stream);
                    }
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            for (int i = 0; i < n_lat; ++i) dst_bf16[i] = host_f32_to_bf16(h_latf[i]);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream, m.gpu_w2_colmajor);
                }
            } else {
                cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                peer.h2d_groups_pending = true;
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        peer.d_groups, plan.n_peer_groups, plan.n_peer_tasks,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, peer.d_groups, plan.n_peer_groups,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
#if !defined(STRATA_USE_HIP)
                        (T >= 32 && peer.sm_version >= 80 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
#else
                        (T >= 32 && nc_hip_has_gfx11_wmma(peer.dev_id) && nc_hip_wmma_enabled() &&
                         !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
#endif
                        0, nullptr, nullptr, m.gpu_w2_colmajor);
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        if (!plan.cpu_groups.empty() && plan.cpu_slot < 0) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
        if (prof.enabled) {
            const auto p_t2 = std::chrono::steady_clock::now();
            prof.cpu_plan_ms += std::chrono::duration<double, std::milli>(p_t2 - p_t1).count();
            const int bkt = prof.in_mtp ? 3 : ((T > 6) ? 0 : ((T == 1) ? 1 : 2));
            uint64_t cpu_t = 0;
            for (const auto& cg : plan.cpu_groups) cpu_t += (uint64_t)cg.count;
            const uint64_t gpu_t = (uint64_t)plan.n_gpu_tasks + (uint64_t)plan.n_peer_tasks;
            prof.hits[bkt] += gpu_t;
            prof.lookups[bkt] += gpu_t + cpu_t;
            if (plan.use_grouped_gpu) {
                const GpuExpertGroup* prof_grps = plan.use_grp_pkt ? g.h_grp_pkt[plan.grp_pkt_slot].groups : g.h_groups;
                for (int gi = 0; gi < plan.n_gpu_groups; ++gi) {
                    const int c = prof_grps[gi].count;
                    const int hb = (c <= 7) ? 0 : (c <= 16) ? 1 : (c <= 32) ? 2 : (c <= 64) ? 3 : 4;
                    prof.gpu_grp_hist[hb]++;
                }
            }
            if (!plan.cpu_groups.empty()) {
                prof.cpu_groups += (uint64_t)plan.cpu_groups.size();
                prof.cpu_tasks += cpu_t;
                const int fused_cap = std::max(1, nc_mxfp4_expert_fused_chunk_cap());
                uint64_t cpu_sweeps = 0;
                const uint8_t* prev_p = nullptr;
                uint64_t distinct_e = 0;
                for (const auto& cg : plan.cpu_groups) {
                    cpu_sweeps += (uint64_t)((cg.count + fused_cap - 1) / fused_cap);
                    if (cg.w1_packed != prev_p) { distinct_e++; prev_p = cg.w1_packed; }
                }
                prof.cpu_capped_bytes += cpu_sweeps * (uint64_t)m.eb.total();
                prof.cpu_distinct_exps += distinct_e;
                prof.cpu_distinct_bytes += distinct_e * (uint64_t)m.eb.total();
            }
            if (!plan.staged_exps.empty()) {
                prof.staged_exps += (uint64_t)plan.staged_exps.size();
                prof.staged_tasks += (uint64_t)plan.staged_tok_idx.size();
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        const int sp_gpu_exp = (plan.n_gpu_tasks > 0 || !plan.staged_exps.empty())
                               ? prof.begin_gpu(ProfStage::MoeGpuExp, g.dev_id, g.stream) : -1;
        if (!plan.staged_exps.empty() && g.d_cold_stage == nullptr) {
            // Non-arena fallback: d_fp8_deq is idle after queue_moe_shared until up_proj; wait on ev_deq_free.
            // Arena path uses dedicated g.d_cold_stage so copy_stream overlaps ALL mixer + shared + resident MoE!
            cudaEventRecord(g.ev_deq_free, g.stream);
            cudaStreamWaitEvent(g.copy_stream, g.ev_deq_free, 0);
        }
        if (plan.n_gpu_tasks > 0) {
            const GpuTaskPacket* d_tpkt = g.d_task_pkt;
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? d_tpkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuGroupPacket* d_gpkt = g.d_grp_pkt;
            const GpuExpertGroup* dp_grps   = plan.use_grp_pkt ? d_gpkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dp_gtk    = plan.use_grp_pkt ? d_gpkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_gwt    = plan.use_grp_pkt ? d_gpkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dp_gtk, dp_gwt, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                if (plan.use_zc_pkt && plan.use_task_pkt && plan.n_gpu_tasks <= NcMxfp4BatchedArgs::MAX_TASKS) {
                    const GpuTaskPacket& hp = g.h_task_pkt[plan.pkt_slot];
                    NcMxfp4BatchedArgs args{};
                    for (int i = 0; i < plan.n_gpu_tasks; ++i) {
                        args.w1_ptrs[i] = hp.w1_ptrs[i];
                        args.s1_ptrs[i] = hp.s1_ptrs[i];
                        args.w2_ptrs[i] = hp.w2_ptrs[i];
                        args.s2_ptrs[i] = hp.s2_ptrs[i];
                        args.tok_idx[i] = hp.tok_idx[i];
                        args.weights[i] = hp.weights[i];
                    }
                    nc_mxfp4_experts_gpu_batched_val(
                        g.d_latent_in, args, g.d_moe_inter, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, m.gpu_w2_colmajor);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                        dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, m.gpu_w2_colmajor);
                }
            } else {
                const GpuExpertGroup* hp_grps = plan.use_grp_pkt ? g.h_grp_pkt[plan.grp_pkt_slot].groups : g.h_groups;
                const int wave_cap = (g.moe_inter_cap > 0) ? g.moe_inter_cap : INT_MAX;
                auto launch_mxfp4_waved = [&](int g_start, int g_count, bool use_tc_flag) {
                    int i = 0;
                    while (i < g_count) {
                        const int tok_base = hp_grps[g_start + i].tok_offset;
                        int j = i;
                        int last_end = tok_base;
                        while (j < g_count) {
                            const int end_j = hp_grps[g_start + j].tok_offset + hp_grps[g_start + j].count;
                            if (j > i && (end_j - tok_base) > wave_cap) break;
                            last_end = end_j;
                            ++j;
                        }
                        (void)last_end;
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, dp_grps + g_start + i, j - i,
                            dp_gtk, dp_gwt, g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, use_tc_flag, tok_base,
                            nullptr, nullptr, m.gpu_w2_colmajor);
                        i = j;
                    }
                };
#if !defined(STRATA_USE_HIP)
                const bool use_tc_cuda = (T >= 32 && g.sm_version >= 80 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4);
                launch_mxfp4_waved(0, plan.n_gpu_groups, use_tc_cuda);
#else
                if (plan.n_gpu_tc_groups > 0) {
                    launch_mxfp4_waved(0, plan.n_gpu_tc_groups, true);
                }
                const int n_rem = plan.n_gpu_groups - plan.n_gpu_tc_groups;
                if (n_rem > 0) {
                    launch_mxfp4_waved(plan.n_gpu_tc_groups, n_rem, false);
                }
#endif
            }
        }
        if (!plan.staged_exps.empty()) {
            // Kick resident GPU experts onto WDDM before main thread prepares staged H2D batches!
            if (nc_wddm_kick_enabled()) (void)cudaStreamQuery(g.stream);
            const size_t eb_tot = m.eb.total();
            const size_t off_s1 = m.eb.w1_packed;
            const size_t off_w2 = off_s1 + m.eb.w1_scale;
            const size_t off_s2 = off_w2 + m.eb.w2_packed;
            const int cap = g.cold_stage_cap;
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
#if defined(STRATA_USE_HIP)
            const bool use_tc_stage = nc_hip_wmma_enabled() && nc_hip_has_gfx11_wmma(g.dev_id) &&
                                      (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0;
#else
            const bool use_tc_stage = (g.sm_version >= 80) &&
                                      (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0;
#endif
            const size_t max_st_tasks = (g.cold_stage_max_tasks > 0) ? g.cold_stage_max_tasks : (size_t)INT_MAX;
            const size_t max_st_grps  = (g.cold_stage_max_groups > 0) ? g.cold_stage_max_groups : (size_t)INT_MAX;
            uint8_t* const d_stage_root = (g.d_cold_stage != nullptr)
                ? g.d_cold_stage
                : reinterpret_cast<uint8_t*>(g.d_fp8_deq);
            const int n_st = (int)plan.staged_exps.size();
            for (int base = 0, batch_idx = 0; base < n_st; ++batch_idx) {
                const int hb = batch_idx % GpuCtx::COLD_STAGE_RING;
                int cnt_e = 0;
                size_t b_toks = 0, b_grps = 0;
                while (base + cnt_e < n_st && cnt_e < cap) {
                    const int c = plan.staged_exps[(size_t)(base + cnt_e)].count;
                    const size_t eg = use_tc_stage
                        ? ((size_t)(c / 64) + (size_t)((c % 64 >= 8) ? 1 : 0) + (size_t)((c % 64 > 0 && c % 64 < 8) ? ((c % 64 + (int)base_gpu_g - 1) / (int)base_gpu_g) : 0) + 2u)
                        : (size_t)((c + (int)base_gpu_g - 1) / (int)base_gpu_g);
                    if (cnt_e > 0 && (b_toks + (size_t)c > max_st_tasks || b_grps + eg > max_st_grps)) break;
                    b_toks += (size_t)c;
                    b_grps += eg;
                    ++cnt_e;
                }
                if (cnt_e <= 0) break;
                if (g.cold_h2d_pending[hb]) {
                    cudaEventSynchronize(g.ev_cold_h2d[hb]);
                    g.cold_h2d_pending[hb] = false;
                }
                uint8_t* h_half = g.h_cold_stage[hb];
                uint8_t* d_half = d_stage_root + (size_t)hb * (size_t)cap * eb_tot;
                GpuExpertGroup* dst_grps = g.h_staged_groups[hb];
                int32_t* dst_toks = g.h_staged_tok[hb];
                float* dst_wts = g.h_staged_wt[hb];
                int tok_off = 0, grp_cnt = 0, n_tc = 0;

                const int copy_thr = std::min(nc_stage_copy_threads(), cnt_e);
                if (copy_thr <= 1) {
                    for (int si = 0; si < cnt_e; ++si) {
                        const auto& se = plan.staged_exps[(size_t)(base + si)];
                        std::memcpy(h_half + (size_t)si * eb_tot, m.host_w1_p(se.expert), eb_tot);
                    }
                } else {
                    std::vector<std::thread> copiers;
                    copiers.reserve((size_t)(copy_thr - 1));
                    auto copy_slice = [&](int s0, int s1) {
                        for (int si = s0; si < s1; ++si) {
                            const auto& se = plan.staged_exps[(size_t)(base + si)];
                            std::memcpy(h_half + (size_t)si * eb_tot, m.host_w1_p(se.expert), eb_tot);
                        }
                    };
                    const int per = (cnt_e + copy_thr - 1) / copy_thr;
                    for (int ti = 1; ti < copy_thr; ++ti) {
                        const int s0 = ti * per;
                        const int s1 = std::min(cnt_e, s0 + per);
                        if (s0 < s1) copiers.emplace_back(copy_slice, s0, s1);
                    }
                    copy_slice(0, std::min(cnt_e, per));
                    for (auto& th : copiers) th.join();
                }
                if (use_tc_stage) {
                    for (int si = 0; si < cnt_e; ++si) {
                        const auto& se = plan.staged_exps[(size_t)(base + si)];
                        if (se.count < 8) continue;
                        const uint8_t* d_base = d_half + (size_t)si * eb_tot;
                        for (int i = 0; i + 8 <= se.count; ) {
                            const int c = std::min(64, se.count - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = d_base;
                            grp.w1_scale   = d_base + off_s1;
                            grp.w2_packed  = d_base + off_w2;
                            grp.w2_scale   = d_base + off_s2;
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            dst_grps[grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                dst_toks[tok_off + j] = plan.staged_tok_idx[(size_t)(se.tok_off + i + j)];
                                dst_wts[tok_off + j]  = plan.staged_tok_wt[(size_t)(se.tok_off + i + j)];
                            }
                            tok_off += c;
                            i += c;
                        }
                    }
                    n_tc = grp_cnt;
                }
                for (int si = 0; si < cnt_e; ++si) {
                    const auto& se = plan.staged_exps[(size_t)(base + si)];
                    int i0 = 0;
                    if (use_tc_stage && se.count >= 8) {
                        while (i0 + 8 <= se.count) i0 += std::min(64, se.count - i0);
                    }
                    if (i0 >= se.count) continue;
                    const uint8_t* d_base = d_half + (size_t)si * eb_tot;
                    for (int i = i0; i < se.count; i += (int)base_gpu_g) {
                        const int c = std::min((int)base_gpu_g, se.count - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = d_base;
                        grp.w1_scale   = d_base + off_s1;
                        grp.w2_packed  = d_base + off_w2;
                        grp.w2_scale   = d_base + off_s2;
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        dst_grps[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            dst_toks[tok_off + j] = plan.staged_tok_idx[(size_t)(se.tok_off + i + j)];
                            dst_wts[tok_off + j]  = plan.staged_tok_wt[(size_t)(se.tok_off + i + j)];
                        }
                        tok_off += c;
                    }
                }

                if (g.cold_gpu_pending[hb]) {
                    // GPU-side stream wait (zero host stall!): copy_stream waits until previous WMMA batch on hb finishes!
                    cudaStreamWaitEvent(g.copy_stream, g.ev_cold_gpu_done[hb], 0);
                    g.cold_gpu_pending[hb] = false;
                }
                cudaMemcpyAsync(d_half, h_half, (size_t)cnt_e * eb_tot, cudaMemcpyHostToDevice, g.copy_stream);
                if (m.w2_colmajor && !m.gpu_w2_colmajor) {
                    for (int si = 0; si < cnt_e; ++si) {
                        repack_expert_w2_gpu_inplace(g, m, d_half + (size_t)si * eb_tot, L, I, g.copy_stream);
                    }
                }
                cudaMemcpyAsync(g.d_staged_groups[hb], dst_grps, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_staged_tok[hb], dst_toks, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_staged_wt[hb], dst_wts, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_h2d[hb], g.copy_stream);
                g.cold_h2d_pending[hb] = true;
                if (nc_wddm_kick_enabled()) (void)cudaStreamQuery(g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_h2d[hb], 0);
                if (n_tc > 0) {
                    const int wcap = (g.moe_inter_cap > 0) ? g.moe_inter_cap : INT_MAX;
                    for (int i = 0; i < n_tc; ) {
                        const int tb = dst_grps[i].tok_offset;
                        int j = i;
                        while (j < n_tc) {
                            const int ej = dst_grps[j].tok_offset + dst_grps[j].count;
                            if (j > i && (ej - tb) > wcap) break;
                            ++j;
                        }
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, g.d_staged_groups[hb] + i, j - i,
                            g.d_staged_tok[hb], g.d_staged_wt[hb], g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, true, tb,
                            nullptr, nullptr, m.gpu_w2_colmajor);
                        i = j;
                    }
                }
                const int n_rem = grp_cnt - n_tc;
                if (n_rem > 0) {
                    const int wcap = (g.moe_inter_cap > 0) ? g.moe_inter_cap : INT_MAX;
                    for (int i = 0; i < n_rem; ) {
                        const int tb = dst_grps[n_tc + i].tok_offset;
                        int j = i;
                        while (j < n_rem) {
                            const int ej = dst_grps[n_tc + j].tok_offset + dst_grps[n_tc + j].count;
                            if (j > i && (ej - tb) > wcap) break;
                            ++j;
                        }
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, g.d_staged_groups[hb] + n_tc + i, j - i,
                            g.d_staged_tok[hb], g.d_staged_wt[hb], g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, false, tb,
                            nullptr, nullptr, m.gpu_w2_colmajor);
                        i = j;
                    }
                }
                cudaEventRecord(g.ev_cold_gpu_done[hb], g.stream);
                g.cold_gpu_pending[hb] = true;
                if (nc_wddm_kick_enabled()) (void)cudaStreamQuery(g.stream);
                base += cnt_e;
            }
        }
        prof.end_gpu(sp_gpu_exp, g.stream);
        static const bool b4_kick_on = []() {
            const char* v = std::getenv("STRATA_NC_WDDM_B4_KICK");
            return !v || !v[0] || v[0] != '0';
        }();
        if (nc_wddm_kick_enabled() && !plan.cpu_groups.empty() &&
            (T > 6 || (b4_kick_on && T >= 2 && plan.cpu_groups.size() >= 3))) {
            // Flush WDDM user-mode command buffer BEFORE blocking on CPU cold experts so MoeGpuExp overlaps!
            (void)cudaStreamQuery(g.stream);
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        const float* cpu_add_ptr = nullptr;
        bool cpu_need_ring_ev = false;
        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            const auto cw0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool use_zc_sync = (T <= GpuCtx::ZC_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K &&
                                          nc_zerocopy_t6_enabled() && g.d_router_d2h_mapped != nullptr);
                const float* h_lat_sync = use_zc_sync
                                        ? reinterpret_cast<const float*>(g.h_router_d2h + GpuCtx::ROUTER_LAT_OFF)
                                        : ((T == 1 && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr)
                                           ? reinterpret_cast<const float*>(g.h_router_d2h + 128) : g.h_latent_in);
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            if (prof.enabled) {
                const auto cw1 = std::chrono::steady_clock::now();
                prof.cpu_exposed_wait_ms += std::chrono::duration<double, std::milli>(cw1 - cw0).count();
                prof.cpu_worker_compute_ms += cpu_pool->last_compute_ms();
                prof.cpu_worker_merge_ms += cpu_pool->last_merge_ms();
            }
            const bool use_zc_cpu = (T <= GpuCtx::ZC_MAX_T && nc_zerocopy_t6_enabled() &&
                                     g.d_latent_cpu_mapped[plan.cpu_slot] != nullptr);
            if (use_zc_cpu) {
                cpu_add_ptr = g.d_latent_cpu_mapped[plan.cpu_slot];
                cpu_need_ring_ev = true;
            } else {
                const int sp_lat0 = prof.begin_gpu(ProfStage::MoeLatentOut, g.dev_id, g.stream);
                cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                g.cpu_ring_busy[plan.cpu_slot] = true;
                prof.end_gpu(sp_lat0, g.stream);
                cpu_add_ptr = g.d_latent_cpu_in;
            }
        }

        const int sp_lat1 = prof.begin_gpu(ProfStage::MoeLatentOut, g.dev_id, g.stream);
        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        if (cpu_add_ptr != nullptr) {
            nc_add_rmsnorm_f32_to_bf16(g.d_latent_accum, cpu_add_ptr, m.latent_norm, g.d_latent_normed,
                                       T, L, cfg.norm_eps, g.stream, lat_q8);
            if (cpu_need_ring_ev) {
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                g.cpu_ring_busy[plan.cpu_slot] = true;
            }
        } else {
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        }
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        prof.end_gpu(sp_lat1, g.stream);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        // Pace decode promotions (T<=6) to at most 1 expert per step, rotating the starting MoE layer
        // across steps so early layers do not starve later layers, and require the candidate to be hotter
        // than its victim unless the victim has been cold for > 128 clocks.
        const bool is_mtp_moe = (&m == &mtp.moe);
        const int cur_moe_idx = is_mtp_moe ? -1 : promo_layer_seen++;
        const int promo_cap = std::clamp(step_promo_cap, 1, 28);
        const int n_moe_tot = std::max(1, cfg.num_moe_layers);
        const bool layer_turn_ok = (T >= 32) || is_mtp_moe || (promo_cap >= n_moe_tot) ||
                                   (cur_moe_idx >= promo_layer_cursor) ||
                                   (promo_layer_cursor + promo_cap > n_moe_tot &&
                                    cur_moe_idx < (promo_layer_cursor + promo_cap) - n_moe_tot);
        const bool decode_promo_paced = (T <= 6 && (decode_promos_this_step >= promo_cap || !layer_turn_ok));
        if (!decode_promo_paced && !plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            const bool zero_copy = m.host_arena_pinned;
            const bool use_ring_throttle = !zero_copy || (T >= 32);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (!zero_copy && g.h_promo_ring[ri] == nullptr) break;
                if (use_ring_throttle && (g.promo_ring_ev[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess)) break;
                const int victim_slot = find_promo_victim_slot(g, m, cand, safe_ts_cap, T >= 32, m.promo_slots, launched);
                if (victim_slot < 0) break;
                const int old_e = g.arena_active ? (int)g.arena_slot_exp[(size_t)victim_slot]
                                                 : m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) {
                    m.expert_to_slot[(size_t)old_e] = -1;
                    if (m.d_expert_to_slot != nullptr) {
                        NcSlotUpdateBatch ev_u{};
                        ev_u.expert[0] = old_e;
                        ev_u.slot[0]   = -1;
                        ev_u.count     = 1;
                        nc_update_slot_table_batch(m.d_expert_to_slot, cfg.num_experts, ev_u, g.stream);
                    }
                }
                if (g.arena_active) {
                    g.arena_slot_exp[(size_t)victim_slot] = -1;
                } else {
                    m.slot_to_expert[(size_t)victim_slot] = -1;
                }
                const uint8_t* h_src = m.host_w1_p(cand);
                if (!zero_copy) {
                    std::memcpy(g.h_promo_ring[ri], h_src, m.eb.total());
                    h_src = g.h_promo_ring[ri];
                }
                copy_expert_h2d_async(g, m, m.gpu_slot_base(victim_slot, m.eb),
                                      h_src, L, I, g.copy_stream);
                if (use_ring_throttle) {
                    cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                    g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                }
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
                if (T <= 6) decode_promos_this_step += launched;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup).
    // When emb_bf16 != nullptr, copies precomputed embeddings (e.g. Pixtral vision tokens) instead of
    // looking up tok_ids, while still tagging MTP KV with tok_ids (synthetic cache keys) for prefix reuse.
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false, const uint16_t* emb_bf16 = nullptr,
                       int spec_overflow_slot = -1, int slot = -1) {
        auto& m = mtp;
        const int owner = (slot >= 0) ? slot : ((m.owner_slot >= 0 && m.owner_slot < (int)slot_prefix_kv.size()) ? m.owner_slot : 0);
        DsaCache& mc = m.cache_of(owner);
        const int cur_mpos = m.pos_of(owner);
        const bool pos_ok = (mc.ring_window > 0)
            ? (cur_mpos >= 0)
            : (cur_mpos >= 0 && (max_ctx <= 0 || cur_mpos + T <= max_ctx));
        if (T <= 0 || !m.loaded || !pos_ok) return;
        const bool prev_in_mtp = prof.in_mtp;
        prof.in_mtp = true;
        const int sp_mtp = prof.begin_gpu(is_speculative_draft ? ProfStage::MtpDraft : ProfStage::MtpCatchup,
                                          gl.dev_id, gl.stream, true);
        const int H = cfg.dim;
        auto track_mtp_write = [&](int write_pos, const int* tids, int count, bool is_spec) {
            if (mc.ring_window > 0 && write_pos + count > mc.ring_window) {
                prefix_kv_of(owner).on_mtp_ring_invalidate(checkpoints_of(owner));
            } else {
                prefix_kv_of(owner).on_mtp_write(write_pos, tids, count, is_spec, checkpoints_of(owner));
            }
        };
        sync_emb_stage();
        cudaSetDevice(gl.dev_id);
        if (emb_bf16 != nullptr) {
            std::memcpy(h_emb_stage, emb_bf16, (size_t)T * H * sizeof(uint16_t));
        } else {
            stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        }
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        record_emb_stage(m.gpu_slot);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        uint8_t* cat_q8 = (T <= 6 && nc_qtype_is_kquant(m.linear.qtype)) ? gl.d_act_q8 : nullptr;
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream, cat_q8);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, cat_q8, gl.d_act_q8, gl.fp8_deq_elems);

        // KV-only catchup fast path: when caller discards out_h (prefill catchup & bonus-token catchup),
        // only the DSA K/V + indexer-K cache writes are observable by subsequent draft steps!
        if (out_h == nullptr) {
            uint8_t* kv_q8 = (T <= 6 && (nc_qtype_is_kquant(m.dsa.wk.qtype) || nc_qtype_is_kquant(m.dsa.w_fused_in.qtype)))
                             ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream, kv_q8);
            track_mtp_write(cur_mpos, tok_ids, T, is_speculative_draft);
            run_dsa_kv_only(gl, m.dsa, mc, cfg, gl.d_normed, cur_mpos, T, kv_q8);
            m.set_pos_of(owner, cur_mpos + T);
            prof.end_gpu(sp_mtp, gl.stream);
            prof.in_mtp = prev_in_mtp;
            return;
        }

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        // Lossless 100% GPU-side VRAM-only MTP drafting fast path (T=1): masks MTP router to VRAM-resident
        // experts and executes W1+W2 directly from device slot map — zero ev_router sync, zero CPU misses!
        const bool gpu_vram_only_draft = (T == 1 && nc_mtp_vram_only_enabled() && !m.moe.is_kquant &&
                                          m.moe.d_expert_to_slot != nullptr &&
                                          m.moe.vram_slots >= cfg.num_experts_per_tok);
        if (gpu_vram_only_draft) {
            if (has_sc) {
                uint8_t* sc_q8 = (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype))
                                 ? gl.d_act_q8 : nullptr;
                nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, 1, H, cfg.norm_eps, gl.stream, sc_q8);
                nc_linear_f32(gl.cublas, gl.d_shortcut, m.moe.gate, gl.d_router_logits, 1, gl.d_fp8_deq, gl.stream, sc_q8, gl.d_act_q8, gl.fp8_deq_elems);
                nc_moe_router_topk(gl.d_router_logits, m.moe.router_biases, gl.d_topk_ids, gl.d_topk_wts,
                                   1, cfg.num_experts, cfg.num_experts_per_tok, cfg.routed_scale,
                                   cfg.router_bias_in_score_space, gl.stream, m.moe.d_expert_to_slot);
                nc_linear(gl.cublas, gl.d_shortcut, m.moe.down_proj, gl.d_latent_in, 1, gl.d_fp8_deq, gl.stream, sc_q8, gl.d_act_q8, gl.fp8_deq_elems);
            }
            uint8_t* attn_q8 = (nc_qtype_is_kquant(m.dsa.w_fused_in.qtype) || nc_qtype_is_kquant(m.dsa.wq.qtype))
                               ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, 1, H, cfg.norm_eps, gl.stream, attn_q8);
            track_mtp_write(cur_mpos, tok_ids, 1, is_speculative_draft);
            run_dsa_mixer(gl, m.dsa, mc, cfg, gl.d_normed, gl.d_mixer_out, cur_mpos, 1, attn_q8, spec_overflow_slot);
            m.set_pos_of(owner, cur_mpos + 1);

            nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)H, gl.stream);
            uint8_t* ffn_q8 = (nc_qtype_is_kquant(m.moe.shared_w1.qtype) ||
                               (!has_sc && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype))))
                              ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, 1, H, cfg.norm_eps, gl.stream, ffn_q8);
            if (!has_sc) {
                nc_linear_f32(gl.cublas, gl.d_ffn_in, m.moe.gate, gl.d_router_logits, 1, gl.d_fp8_deq, gl.stream, ffn_q8, gl.d_act_q8, gl.fp8_deq_elems);
                nc_moe_router_topk(gl.d_router_logits, m.moe.router_biases, gl.d_topk_ids, gl.d_topk_wts,
                                   1, cfg.num_experts, cfg.num_experts_per_tok, cfg.routed_scale,
                                   cfg.router_bias_in_score_space, gl.stream, m.moe.d_expert_to_slot);
                nc_linear(gl.cublas, gl.d_ffn_in, m.moe.down_proj, gl.d_latent_in, 1, gl.d_fp8_deq, gl.stream, ffn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            }
            queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, 1, ffn_q8);
            const size_t off_s1 = m.moe.eb.w1_packed;
            const size_t off_w2 = off_s1 + m.moe.eb.w1_scale;
            const size_t off_s2 = off_w2 + m.moe.eb.w2_packed;
            nc_mxfp4_experts_gpu_from_slots(
                gl.d_latent_in, gl.d_topk_ids, gl.d_topk_wts, m.moe.d_expert_to_slot, m.moe.d_expert_pool,
                m.moe.eb.total(), off_s1, off_w2, off_s2, gl.d_moe_inter, gl.d_latent_accum,
                cfg.num_experts_per_tok, cfg.num_experts, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.clamp_scale, gl.stream, 1, m.moe.gpu_w2_colmajor);
            uint8_t* lat_q8 = nc_qtype_is_kquant(m.moe.up_proj.qtype) ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(gl.d_latent_accum, m.moe.latent_norm, gl.d_latent_normed, 1,
                                   cfg.expert_latent_dim, cfg.norm_eps, gl.stream, lat_q8);
            nc_linear(gl.cublas, gl.d_latent_normed, m.moe.up_proj, gl.d_routed_out, 1, gl.d_fp8_deq, gl.stream,
                      lat_q8, gl.d_act_q8, gl.fp8_deq_elems);
            stats.total_expert_lookups += (uint64_t)cfg.num_experts_per_tok;
            stats.vram_expert_hits += (uint64_t)cfg.num_experts_per_tok;
            if (prof.enabled) {
                prof.hits[3] += (uint64_t)cfg.num_experts_per_tok;
                prof.lookups[3] += (uint64_t)cfg.num_experts_per_tok;
            }
        } else {
            MoeDispatchPlan plan;
            if (has_sc) {
                uint8_t* sc_q8 = (T <= 6 && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype)))
                                 ? gl.d_act_q8 : nullptr;
                nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream, sc_q8);
                queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T, sc_q8);
            }

            uint8_t* attn_q8 = (T <= 6 && (nc_qtype_is_kquant(m.dsa.w_fused_in.qtype) || nc_qtype_is_kquant(m.dsa.wq.qtype)))
                               ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream, attn_q8);
            track_mtp_write(cur_mpos, tok_ids, T, is_speculative_draft);
            run_dsa_mixer(gl, m.dsa, mc, cfg, gl.d_normed, gl.d_mixer_out, cur_mpos, T, attn_q8, spec_overflow_slot);
            m.set_pos_of(owner, cur_mpos + T);

            nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
            uint8_t* ffn_q8 = (T <= 6 && (nc_qtype_is_kquant(m.moe.shared_w1.qtype) ||
                                          (!has_sc && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype)))))
                              ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream, ffn_q8);
            if (!has_sc) {
                queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T, ffn_q8);
            }
            queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T, ffn_q8);
            sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            uint8_t* out_q8 = (T <= 6 && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream, out_q8);
        }
        prof.end_gpu(sp_mtp, gl.stream);
        prof.in_mtp = prev_in_mtp;
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false, const uint16_t* emb_bf16 = nullptr,
                      int spec_overflow_slot = -1, int slot = -1) {
        const int* tok_ptr = (tok_id >= 0) ? &tok_id : nullptr;
        run_mtp_batch(gl, cfg, tok_ptr, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft, emb_bf16, spec_overflow_slot, slot);
    }

    // Phase 12C: Single-pass 100% GPU VRAM-only batched MTP drafting across B<=6 slots (0 CPU sync, 0 CPU misses!)
    bool run_mtp_batch_slots_draft(GpuCtx& gl, const NcConfig& cfg,
                                   const int* slot_ids, const int* tok_ids, const __nv_bfloat16* prev_h_in,
                                   int B, __nv_bfloat16* out_h, int spec_overflow_slot,
                                   int* out_draft_ids, NcStats& stats, bool is_spec_draft) {
        auto& m = mtp;
        if (B <= 0 || B > 6 || !m.loaded || !m.has_per_slot_cache()) return false;
        if (m.moe.is_kquant || m.moe.d_expert_to_slot == nullptr || m.moe.vram_slots < cfg.num_experts_per_tok) return false;
        const bool prev_in_mtp = prof.in_mtp;
        prof.in_mtp = true;
        const int sp_mtp = prof.begin_gpu(ProfStage::MtpDraft, gl.dev_id, gl.stream, true);
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        sync_emb_stage();
        cudaSetDevice(gl.dev_id);
        stage_token_embeddings(tok_ids, B, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)B * H * 2, cudaMemcpyHostToDevice, gl.stream);
        record_emb_stage(m.gpu_slot);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, B, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h_in, m.norm_h, gl.d_ffn_in, B, H, cfg.norm_eps, gl.stream);
        uint8_t* cat_q8 = (B <= 6 && nc_qtype_is_kquant(m.linear.qtype)) ? gl.d_act_q8 : nullptr;
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, B, H, gl.stream, cat_q8);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, B, gl.d_fp8_deq, gl.stream, cat_q8, gl.d_act_q8, gl.fp8_deq_elems);
        NcCopyRows8 id_map{};
        for (int b = 0; b < B; ++b) { id_map.src_row[b] = b; id_map.dst_row[b] = b; }
        nc_copy_rows_bf16(gl.d_mtp_x, gl.d_mtp_res, id_map, B, H, gl.stream);

        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            uint8_t* sc_q8 = (B <= 6 && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype)))
                             ? gl.d_act_q8 : nullptr;
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, B, H, cfg.norm_eps, gl.stream, sc_q8);
            nc_linear_f32(gl.cublas, gl.d_shortcut, m.moe.gate, gl.d_router_logits, B, gl.d_fp8_deq, gl.stream, sc_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_moe_router_topk(gl.d_router_logits, m.moe.router_biases, gl.d_topk_ids, gl.d_topk_wts,
                               B, cfg.num_experts, cfg.num_experts_per_tok, cfg.routed_scale,
                               cfg.router_bias_in_score_space, gl.stream, m.moe.d_expert_to_slot);
            nc_linear(gl.cublas, gl.d_shortcut, m.moe.down_proj, gl.d_latent_in, B, gl.d_fp8_deq, gl.stream, sc_q8, gl.d_act_q8, gl.fp8_deq_elems);
        }

        uint8_t* attn_q8 = (B <= 6 && (nc_qtype_is_kquant(m.dsa.w_fused_in.qtype) || nc_qtype_is_kquant(m.dsa.wq.qtype)))
                           ? gl.d_act_q8 : nullptr;
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, B, H, cfg.norm_eps, gl.stream, attn_q8);
        const DsaWeights& d = m.dsa;
        const __nv_bfloat16* p_q  = gl.d_dsa_q;
        const __nv_bfloat16* p_k  = gl.d_dsa_k;
        const __nv_bfloat16* p_v  = gl.d_dsa_v;
        const __nv_bfloat16* p_ik = gl.d_idx_k;
        const __nv_bfloat16* p_iw = gl.d_idx_w;
        if (d.fused_in_mode == 5) {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_5_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim, gl.d_dsa_v, kv_dim,
                            gl.d_idx_k, idx_k_dim, gl.d_idx_w, idx_w_dim, B, gl.stream);
        } else if (d.fused_in_mode == 40) {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_4_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim, gl.d_dsa_v, kv_dim,
                            gl.d_idx_k, idx_k_dim, B, gl.stream);
        } else if (d.fused_in_mode == 4) {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.wv, gl.d_dsa_v, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_4_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim,
                            gl.d_idx_k, idx_k_dim, gl.d_idx_w, idx_w_dim, B, gl.stream);
        } else {
            nc_linear(gl.cublas, gl.d_normed, d.wq, gl.d_dsa_q, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.wk, gl.d_dsa_k, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.wv, gl.d_dsa_v, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.idx_wk, gl.d_idx_k, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
        }
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, gl.d_idx_kn, B, idx_k_dim, cfg.dsa_norm_eps, gl.stream);

        NcDsaBatchArgs dargs{};
        int eff_positions[6] = {};
        bool any_sparse = false;
        int mqa_max_kv = 0;
        const DsaCache& mc0 = m.cache_of(slot_ids[0]);
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            DsaCache& mc = m.cache_of(s);
            const int lpos = std::max(0, m.pos_of(s));
            const int W = mc.ring_window;
            const int wpos = (W > 0) ? ((spec_overflow_slot >= 0 && lpos >= W) ? (W + spec_overflow_slot) : (lpos % W)) : lpos;
            const int epos = (W > 0 && lpos >= W) ? ((spec_overflow_slot >= 0) ? (W + spec_overflow_slot) : (W - 1)) : lpos;
            dargs.k_cache[b]     = mc.k_cache;
            dargs.v_cache[b]     = mc.v_cache;
            dargs.idx_k_cache[b] = mc.idx_k_cache;
            dargs.idx_k_scale[b] = mc.idx_k_scale;
            dargs.page_ptrs[b]   = nullptr;
            dargs.pos[b]         = wpos;
            eff_positions[b]     = epos;
            if (epos + 1 > cfg.dsa_topk) any_sparse = true;
            const int ekv = (epos + 1 > cfg.dsa_topk) ? cfg.dsa_topk : (epos + 1);
            if (ekv > mqa_max_kv) mqa_max_kv = ekv;
            if (W > 0 && lpos + 1 > W) {
                prefix_kv_of(s).on_mtp_ring_invalidate(checkpoints_of(s));
            } else {
                prefix_kv_of(s).on_mtp_write(lpos, tok_ids + b, 1, is_spec_draft, checkpoints_of(s));
            }
            m.set_pos_of(s, lpos + 1);
        }
        nc_dsa_kv_idx_append_batch(p_k, p_v, gl.d_idx_kn, dargs, B, cfg.head_dim, idx_k_dim, gl.stream, mc0.kv_type, mc0.idx_kv_type);
        for (int b = 0; b < B; ++b) dargs.pos[b] = eff_positions[b];

        const int32_t* sparse_ptr = nullptr;
        if (any_sparse) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 40) {
                nc_linear(gl.cublas, gl.d_normed, d.idx_w_proj, gl.d_idx_w, B, gl.d_fp8_deq, gl.stream, attn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = nc_qtype_is_kquant(d.idx_wq_b.qtype) ? gl.d_act_q8 : nullptr;
            nc_layernorm_bf16(gl.d_normed, d.idx_q_norm_w, d.idx_q_norm_b, gl.d_idx_qin, B, cfg.dim, cfg.dsa_norm_eps, gl.stream, idxq_q8);
            nc_linear(gl.cublas, gl.d_idx_qin, d.idx_wq_b, gl.d_idx_q, B, gl.d_fp8_deq, gl.stream, idxq_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_dsa_indexer_topk_batch(gl.d_idx_q, p_iw, dargs, B,
                                      gl.d_idx_scores, gl.d_idx_topk,
                                      cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                      gl.stream, gl.d_idx_topk_scratch,
                                      (B <= gl.idx_topk_scratch_slots) ? gl.idx_topk_scratch_stride : 0u,
                                      mc0.idx_kv_type);
            sparse_ptr = gl.d_idx_topk;
        }
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) ||
                                    (B == 1 && mqa_max_kv >= 512) ||
                                    (B >= 2 && B <= 8 && mqa_max_kv >= 256);
        uint8_t* wo_q8 = (B <= 8 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? gl.d_act_q8 : nullptr;
        nc_mqa_attention_batch(p_q, dargs, B, sparse_ptr, cfg.dsa_topk,
                               gl.d_dsa_o, gl.d_attn_split_o, gl.d_attn_split_ml,
                               cfg.n_heads, cfg.head_dim, gl.stream, wo_q8, mc0.kv_type);
        nc_linear(gl.cublas, gl.d_dsa_o, d.wo, gl.d_mixer_out, B, gl.d_fp8_deq, gl.stream, wo_q8, gl.d_act_q8, gl.fp8_deq_elems);

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)B * H, gl.stream);
        uint8_t* ffn_q8 = (B <= 6 && (nc_qtype_is_kquant(m.moe.shared_w1.qtype) ||
                                      (!has_sc && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype)))))
                          ? gl.d_act_q8 : nullptr;
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, B, H, cfg.norm_eps, gl.stream, ffn_q8);
        if (!has_sc) {
            nc_linear_f32(gl.cublas, gl.d_ffn_in, m.moe.gate, gl.d_router_logits, B, gl.d_fp8_deq, gl.stream, ffn_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_moe_router_topk(gl.d_router_logits, m.moe.router_biases, gl.d_topk_ids, gl.d_topk_wts,
                               B, cfg.num_experts, cfg.num_experts_per_tok, cfg.routed_scale,
                               cfg.router_bias_in_score_space, gl.stream, m.moe.d_expert_to_slot);
            nc_linear(gl.cublas, gl.d_ffn_in, m.moe.down_proj, gl.d_latent_in, B, gl.d_fp8_deq, gl.stream, ffn_q8, gl.d_act_q8, gl.fp8_deq_elems);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, B, ffn_q8);
        const size_t off_s1 = m.moe.eb.w1_packed;
        const size_t off_w2 = off_s1 + m.moe.eb.w1_scale;
        const size_t off_s2 = off_w2 + m.moe.eb.w2_packed;
        nc_mxfp4_experts_gpu_from_slots(
            gl.d_latent_in, gl.d_topk_ids, gl.d_topk_wts, m.moe.d_expert_to_slot, m.moe.d_expert_pool,
            m.moe.eb.total(), off_s1, off_w2, off_s2, gl.d_moe_inter, gl.d_latent_accum,
            cfg.num_experts_per_tok, cfg.num_experts, cfg.expert_latent_dim, cfg.expert_hidden_dim,
            cfg.clamp_scale, gl.stream, B, m.moe.gpu_w2_colmajor);
        uint8_t* lat_q8 = (B <= 6 && nc_qtype_is_kquant(m.moe.up_proj.qtype)) ? gl.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(gl.d_latent_accum, m.moe.latent_norm, gl.d_latent_normed, B,
                               cfg.expert_latent_dim, cfg.norm_eps, gl.stream, lat_q8);
        nc_linear(gl.cublas, gl.d_latent_normed, m.moe.up_proj, gl.d_routed_out, B, gl.d_fp8_deq, gl.stream,
                  lat_q8, gl.d_act_q8, gl.fp8_deq_elems);
        stats.total_expert_lookups += (uint64_t)(B * cfg.num_experts_per_tok);
        stats.vram_expert_hits     += (uint64_t)(B * cfg.num_experts_per_tok);
        if (prof.enabled) {
            prof.hits[3]    += (uint64_t)(B * cfg.num_experts_per_tok);
            prof.lookups[3] += (uint64_t)(B * cfg.num_experts_per_tok);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)B * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)B * H, gl.stream);
        uint8_t* out_q8 = (B <= 6 && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, B, H, cfg.norm_eps, gl.stream, out_q8);

        NcLinearWeight draft_w = gl.output_w;
        const int draft_vocab_cap = nc_draft_vocab();
        if (draft_vocab_cap >= 1024 && draft_w.N >= 65536 && draft_vocab_cap < draft_w.N) {
            draft_w.N = draft_vocab_cap;
        }
        nc_linear_f32(gl.cublas, out_h, draft_w, gl.d_logits, B, gl.d_fp8_deq, gl.stream, out_q8, gl.d_act_q8, gl.fp8_deq_elems);
        nc_argmax_f32_batched(gl.d_logits, draft_w.N, B, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        prof.end_gpu(sp_mtp, gl.stream);
        prof.in_mtp = prev_in_mtp;

        cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
        cudaStreamSynchronize(gl.stream);
        if (prof.enabled) prof.drain_gpu();
        for (int b = 0; b < B; ++b) out_draft_ids[b] = gl.h_argmax_id[b];
        return true;
    }

    // Phase 12C: Single-pass batched KV-only MTP catchup across up to 8 (slot, tok, h) entries
    void run_mtp_kv_only_batch_slots(GpuCtx& gl, const NcConfig& cfg,
                                     const int* entry_slots, const int* entry_toks,
                                     const __nv_bfloat16* prev_h_packed, int cnt) {
        auto& m = mtp;
        if (cnt <= 0 || cnt > 8 || !m.loaded || !m.has_per_slot_cache()) return;
        const bool prev_in_mtp = prof.in_mtp;
        prof.in_mtp = true;
        const int sp_mtp = prof.begin_gpu(ProfStage::MtpCatchup, gl.dev_id, gl.stream, true);
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        sync_emb_stage();
        cudaSetDevice(gl.dev_id);
        stage_token_embeddings(entry_toks, cnt, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)cnt * H * 2, cudaMemcpyHostToDevice, gl.stream);
        record_emb_stage(m.gpu_slot);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, cnt, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h_packed, m.norm_h, gl.d_ffn_in, cnt, H, cfg.norm_eps, gl.stream);
        uint8_t* cat_q8 = (cnt <= 8 && nc_qtype_is_kquant(m.linear.qtype)) ? gl.d_act_q8 : nullptr;
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, cnt, H, gl.stream, cat_q8);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, cnt, gl.d_fp8_deq, gl.stream, cat_q8, gl.d_act_q8, gl.fp8_deq_elems);

        const DsaWeights& d = m.dsa;
        uint8_t* kv_q8 = (cnt <= 8 && (nc_qtype_is_kquant(d.wk.qtype) || nc_qtype_is_kquant(d.w_fused_in.qtype)))
                         ? gl.d_act_q8 : nullptr;
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, cnt, H, cfg.norm_eps, gl.stream, kv_q8);
        const __nv_bfloat16* p_k  = gl.d_dsa_k;
        const __nv_bfloat16* p_v  = gl.d_dsa_v;
        const __nv_bfloat16* p_ik = gl.d_idx_k;
        if (d.fused_in_mode == 0) {
            nc_linear(gl.cublas, gl.d_normed, d.wk, gl.d_dsa_k, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.wv, gl.d_dsa_v, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.idx_wk, gl.d_idx_k, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
        } else if (d.fused_in_mode == 5) {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_5_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim, gl.d_dsa_v, kv_dim,
                            gl.d_idx_k, idx_k_dim, gl.d_idx_w, idx_w_dim, cnt, gl.stream);
        } else if (d.fused_in_mode == 40) {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_4_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim, gl.d_dsa_v, kv_dim,
                            gl.d_idx_k, idx_k_dim, cnt, gl.stream);
        } else {
            nc_linear(gl.cublas, gl.d_normed, d.w_fused_in, gl.d_dsa_fused, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_linear(gl.cublas, gl.d_normed, d.wv, gl.d_dsa_v, cnt, gl.d_fp8_deq, gl.stream, kv_q8, gl.d_act_q8, gl.fp8_deq_elems);
            nc_split_4_bf16(gl.d_dsa_fused, gl.d_dsa_q, q_dim, gl.d_dsa_k, kv_dim,
                            gl.d_idx_k, idx_k_dim, gl.d_idx_w, idx_w_dim, cnt, gl.stream);
        }
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, gl.d_idx_kn, cnt, idx_k_dim, cfg.dsa_norm_eps, gl.stream);

        NcDsaBatchArgs dargs{};
        const DsaCache& mc0 = m.cache_of(entry_slots[0]);
        for (int i = 0; i < cnt; ++i) {
            const int s = entry_slots[i];
            DsaCache& mc = m.cache_of(s);
            const int lpos = std::max(0, m.pos_of(s));
            const int W = mc.ring_window;
            dargs.k_cache[i]     = mc.k_cache;
            dargs.v_cache[i]     = mc.v_cache;
            dargs.idx_k_cache[i] = mc.idx_k_cache;
            dargs.idx_k_scale[i] = mc.idx_k_scale;
            dargs.page_ptrs[i]   = nullptr;
            dargs.pos[i]         = (W > 0) ? (lpos % W) : lpos;
            if (W > 0 && lpos + 1 > W) {
                prefix_kv_of(s).on_mtp_ring_invalidate(checkpoints_of(s));
            } else {
                prefix_kv_of(s).on_mtp_write(lpos, entry_toks + i, 1, false, checkpoints_of(s));
            }
            m.set_pos_of(s, lpos + 1);
        }
        nc_dsa_kv_idx_append_batch(p_k, p_v, gl.d_idx_kn, dargs, cnt, cfg.head_dim, idx_k_dim, gl.stream, mc0.kv_type, mc0.idx_kv_type);
        prof.end_gpu(sp_mtp, gl.stream);
        prof.in_mtp = prev_in_mtp;
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::reset_stage_profile() {
    if (impl_) impl_->prof.reset();
}

void NcEngine::print_stage_profile(const char* label) const {
    if (impl_) impl_->prof.print(label);
}

void NcEngine::pin_host_thread() const noexcept {
    if (impl_ && impl_->cpu_pool) impl_->cpu_pool->pin_current_thread_as_host();
}

void NcEngine::set_suffix_shadow_codec(void* ctx,
                                       bool (*piece)(void*, int32_t, const char**, size_t*),
                                       bool (*decode)(void*, const int32_t*, size_t, std::string&),
                                       bool (*encode)(void*, const char*, size_t, std::vector<int32_t>&)) {
    if (!impl_) return;
    const char* es = std::getenv("STRATA_SUFFIX_SHADOW");
    if (es && es[0] == '0' && es[1] == '\0') return;
    const char* ev3 = std::getenv("STRATA_SUFFIX_V3");
    const bool enable_v3 = !(ev3 && ev3[0] == '0' && ev3[1] == '\0');
    strata::spec::ShadowCodec codec{};
    codec.ctx = ctx;
    codec.piece = piece;
    codec.decode = decode;
    codec.encode = encode;
    for (auto& sd : impl_->slot_suffix_drafters) {
        if (!sd) continue;
        sd->set_shadow_codec(codec);
        if (enable_v3) sd->set_v3(true);
    }
}

void NcEngine::unload() {
    if (!impl_) return;
    if (!opts_.freeze_eprof && !impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)(cfg_.num_moe_layers + 1) * (size_t)cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (impl_->mtp.loaded && impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = impl_->mtp.moe.profile_hits[(size_t)e];
                if (h > 0) any_new = true;
                uint64_t& dst = merged[(size_t)cfg_.num_moe_layers * cfg_.num_experts + e];
                dst = (dst * 7u) / 8u + h;
            }
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->emb_stage_owner_gpu = -1;
    impl_->eprof_path.clear();
    impl_->stop_mb_service();
    impl_->eprof_counts.clear();
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    impl_->prof.destroy();
    impl_->arena_free_host_resources();
    for (auto& g : impl_->gpus) g.free_all();
    impl_->unpin_all_moe_host_arenas();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->extra_gdp_states.clear();
    impl_->extra_dsa_caches.clear();
    slot_pos_.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->slot_checkpoints.clear();
    impl_->slot_prefix_kv.clear();
    impl_->slot_suffix_drafters.clear();
    impl_->slot_suffix_synced_len.clear();
    cur_pos_ = 0;
    slot_active_tokens_.clear();
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    opts_.parallel_slots = std::max(1, std::min(6, opts.parallel_slots));
    slot_pos_.assign((size_t)opts_.parallel_slots, 0);
    slot_active_tokens_.assign((size_t)opts_.parallel_slots, {});
    impl_->slot_checkpoints.assign((size_t)opts_.parallel_slots, {});
    impl_->slot_prefix_kv.assign((size_t)opts_.parallel_slots, {});
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.idx_kv_type != NcIdxKvType::BF16 && (cfg_.dsa_head_dim % 32) != 0) {
        err = "Quantized indexer K cache (--idx-kv q8_0) requires dsa_head_dim % 32 == 0 (got " + std::to_string(cfg_.dsa_head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        g.init_free_vram = fb;
#if defined(STRATA_USE_HIP)
        const char* prio_env = std::getenv("STRATA_NC_COPY_STREAM_PRIO");
        const bool use_prio = (!prio_env || !prio_env[0] || std::atoi(prio_env) != 0);
        int least_prio = 0, greatest_prio = 0;
        if (use_prio && hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == hipSuccess &&
            least_prio != greatest_prio) {
            NC_CUDA_CHECK(hipStreamCreateWithPriority(&g.stream, hipStreamDefault, greatest_prio));
            NC_CUDA_CHECK(hipStreamCreateWithPriority(&g.copy_stream, hipStreamNonBlocking, least_prio));
        } else {
            NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        }
#else
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
#endif
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.weights_gib.assign((size_t)n_gpus, 0.0);
    placement_.dsa_kv_gib.assign((size_t)n_gpus, 0.0);
    placement_.mtp_kv_gib.assign((size_t)n_gpus, 0.0);
    placement_.gdp_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.scratch_gib.assign((size_t)n_gpus, 0.0);
    placement_.bf16_cache_gib.assign((size_t)n_gpus, 0.0);
    placement_.runtime_overhead_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t idx_row_b = nc_idx_kv_row_bytes(cfg_.dsa_head_dim, opts.idx_kv_type);
        const size_t kv_est = (size_t)opts_.parallel_slots * (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + idx_row_b);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        if (headroom >= (8ULL << 30))      Tmax = 4096;
        else if (headroom >= (4ULL << 30)) Tmax = 2048;
        else if (headroom >= (1536ULL << 20)) Tmax = 1024;
        else                               Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    impl_->max_ctx = opts_.max_ctx;
    if (opts_.parallel_slots > 1) {
        if (cfg_.num_gdp_layers > 0 &&
            (cfg_.gdp_qk_head_dim != 128 || cfg_.gdp_v_head_dim != 64 ||
             cfg_.gdp_n_qk_heads != cfg_.gdp_n_v_heads || cfg_.gdp_n_v_heads <= 0)) {
            err = "Batched --parallel > 1 requires GDP qk=128, v=64, n_qk_heads==n_v_heads>0 (got qk=" +
                  std::to_string(cfg_.gdp_qk_head_dim) + ", v=" + std::to_string(cfg_.gdp_v_head_dim) +
                  ", n_qk=" + std::to_string(cfg_.gdp_n_qk_heads) + ", n_v=" + std::to_string(cfg_.gdp_n_v_heads) + ")";
            return false;
        }
        if (cfg_.num_dsa_layers > 0 &&
            (cfg_.dsa_head_dim != 128 || cfg_.dsa_n_heads <= 0 || cfg_.dsa_n_heads > 8 ||
             cfg_.n_kv_heads != 1 || cfg_.dsa_topk <= 0 || cfg_.dsa_topk > 2048)) {
            err = "Batched --parallel > 1 requires DSA idx_dim=128, 1<=idx_heads<=8, n_kv_heads=1, 1<=topk<=2048 (got " +
                  std::to_string(cfg_.dsa_head_dim) + ", " + std::to_string(cfg_.dsa_n_heads) +
                  ", kv_heads=" + std::to_string(cfg_.n_kv_heads) + ", topk=" + std::to_string(cfg_.dsa_topk) + ")";
            return false;
        }
    }
    // Note: full weight-sampled 64-bit model_fingerprint is computed after MTP weights load below.
    // Scratch/staging buffers must hold at least max(8, parallel_slots) rows even when --chunk 1 is requested
    // (required for MTP/lookup verify T<=8 and forward_batch_slots B<=6).
    const int Tmax_alloc = std::max(Tmax, std::max(8, opts_.parallel_slots));
    // Opt-in STRATA_NC_MIX_CHUNK: run mixer, dense FFN, shared expert and MTP prefill catchup in sub-chunks
    // of Tmix tokens so their ~200 KB/tok scratch buffers scale with Tmix instead of Tmax, enabling large
    // MoE prefill chunks (2048/4096) that stream cold CPU experts once instead of 2-4x!
    int Tmix = Tmax;
    if (const char* mc = std::getenv("STRATA_NC_MIX_CHUNK")) {
        if (mc[0] == '0' && mc[1] == '\0') {
            Tmix = Tmax;
        } else {
            const int v = std::atoi(mc);
            if (v >= 32 && v < Tmax) Tmix = v;
        }
    } else if (Tmax > 4096) {
        // Auto-cap mixer/dense/shared scratch at 2048 tokens for --chunk 8192/16384: measured +100-150 tok/s
        // faster across 512..16384 and +174 more VRAM experts vs Tmix=4096 on RX 7900 XTX.
        Tmix = 2048;
    }
    impl_->mix_chunk = (Tmix < Tmax) ? Tmix : 0;
    const int Tmix_alloc = std::max(Tmix, std::max(8, opts_.parallel_slots));
    const int Temb_alloc = opts.dump_taps_dir.empty() ? Tmix_alloc : Tmax_alloc;
    if (impl_->mix_chunk > 0 && !opts.quiet) {
        std::fprintf(stderr, "[nc]   prefill: chunk %d, mixer/dense/shared sub-chunk %d (STRATA_NC_MIX_CHUNK)\n",
                     Tmax, Tmix);
    }
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax_alloc * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax_alloc * R * H * sizeof(float)));

    bool has_kquant_moe_global = false;
    bool uniform_gguf_moe = true;
    NcQuantType first_moe_q1 = NcQuantType::UNKNOWN;
    NcQuantType first_moe_q2 = NcQuantType::UNKNOWN;
    if (impl_->is_gguf) {
        auto scan_kq_exps = [&](const NcGgufDir& dir) {
            for (const auto& kv : dir.tensors()) {
                if (kv.first.find(".ffn_up_exps.weight") != std::string::npos) {
                    if (nc_qtype_is_kquant(kv.second.qtype)) has_kquant_moe_global = true;
                    if (first_moe_q1 == NcQuantType::UNKNOWN) first_moe_q1 = kv.second.qtype;
                    else if (first_moe_q1 != kv.second.qtype) uniform_gguf_moe = false;
                } else if (kv.first.find(".ffn_down_exps.weight") != std::string::npos) {
                    if (nc_qtype_is_kquant(kv.second.qtype)) has_kquant_moe_global = true;
                    if (first_moe_q2 == NcQuantType::UNKNOWN) first_moe_q2 = kv.second.qtype;
                    else if (first_moe_q2 != kv.second.qtype) uniform_gguf_moe = false;
                }
            }
        };
        scan_kq_exps(impl_->gguf);
        if (impl_->has_mtp_gguf) scan_kq_exps(impl_->mtp_gguf);
    }

    const bool use_vram_arena = nc_vram_arena_enabled() && !opts.elastic && n_gpus == 1 &&
                                opts.peer_device < 0 && cfg_.num_moe_layers > 0 && cfg_.num_dsa_layers > 0 &&
                                impl_->gpus[0].has_bf16_tc && opts.dump_taps_dir.empty() &&
                                opts.vram_experts_cap_gib < 0.0 && (!impl_->is_gguf || uniform_gguf_moe);

    const int Tmax_perm = use_vram_arena ? std::max(8, opts_.parallel_slots) : Tmax_alloc;
    const int Tmix_perm = use_vram_arena ? std::max(8, opts_.parallel_slots) : Tmix_alloc;
    const int Temb_perm = use_vram_arena ? std::max(8, opts_.parallel_slots) : Temb_alloc;

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);
        const size_t tr0 = g.tracked_alloc_bytes;

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax_perm * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Temb_perm * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmix_perm, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        g.idx_topk_scratch_slots  = 8;
        g.idx_topk_scratch_stride = nc_dsa_topk_scratch_row_u32(opts.max_ctx);
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)g.idx_topk_scratch_slots * g.idx_topk_scratch_stride, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmix_perm * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmix_perm, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax_perm * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax_perm * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax_perm * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax_perm * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * L, err))) return false;
        const int cfg_inter_cap = nc_moe_inter_cap();
        const int prefill_inter_tasks = (!has_kquant_moe_global && cfg_inter_cap > 0)
            ? std::min(Tmax_alloc * K, std::max(cfg_inter_cap, 64 * K))
            : (Tmax_alloc * K);
        const int perm_inter_tasks = use_vram_arena
            ? std::max(128, Tmax_perm * K)
            : prefill_inter_tasks;
        g.moe_inter_cap = use_vram_arena ? 0 : ((!has_kquant_moe_global && cfg_inter_cap > 0) ? prefill_inter_tasks : 0);
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)perm_inter_tasks * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax_perm * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax_perm * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8     = g.dev_alloc<uint8_t>((size_t)8 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_act_q8_out = g.dev_alloc<uint8_t>((size_t)8 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (has_kquant_moe_global) {
                if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax_perm * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax_perm * K * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax_perm * K * nc_act_img_col_bytes(I), err))) return false;
            }
        }
        if (use_vram_arena) {
            g.prefill_Tmax          = Tmax_alloc;
            g.prefill_Tmix          = Tmix_alloc;
            g.prefill_Temb          = Temb_alloc;
            g.prefill_inter_tasks   = prefill_inter_tasks;
            g.prefill_moe_inter_cap = (!has_kquant_moe_global && cfg_inter_cap > 0) ? prefill_inter_tasks : 0;
            g.prefill_has_kq_moe    = has_kquant_moe_global;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax_alloc * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax_alloc * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax_alloc * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax_alloc * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax_alloc * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax_alloc * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax_alloc * K * sizeof(GpuExpertGroup)));
        const size_t router_d2h_bytes = GpuCtx::ROUTER_LAT_OFF + (size_t)GpuCtx::ZC_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(router_d2h_bytes, err))) return false;
        NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_router_d2h, router_d2h_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        if (cudaHostGetDevicePointer((void**)&g.d_router_d2h_mapped, g.h_router_d2h, 0) != cudaSuccess) {
            cudaGetLastError();
            g.d_router_d2h_mapped = nullptr;
        }
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        if (cudaHostGetDevicePointer((void**)&g.d_task_pkt_mapped, g.h_task_pkt, 0) != cudaSuccess) {
            cudaGetLastError();
            g.d_task_pkt_mapped = nullptr;
        }
        if (!(g.d_grp_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_grp_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuGroupPacket),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        if (cudaHostGetDevicePointer((void**)&g.d_grp_pkt_mapped, g.h_grp_pkt, 0) != cudaSuccess) {
            cudaGetLastError();
            g.d_grp_pkt_mapped = nullptr;
        }
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_emb_h2d, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaHostAlloc((void**)&g.h_latent_cpu_ring[ri], (size_t)Tmax_alloc * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            if (cudaHostGetDevicePointer((void**)&g.d_latent_cpu_mapped[ri], g.h_latent_cpu_ring[ri], 0) != cudaSuccess) {
                cudaGetLastError();
                g.d_latent_cpu_mapped[ri] = nullptr;
            }
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        if (n_gpus == 1 && gi == 0 && cfg_.num_moe_layers > 0) {
            if (!(g.d_mb_hot_groups = g.dev_alloc<GpuExpertGroup>(NcMailLayerReq::MAX_PAIRS, err))) return false;
            if (!(g.d_mb_hot_toks   = g.dev_alloc<int32_t>(NcMailLayerReq::MAX_PAIRS, err))) return false;
            if (!(g.d_mb_hot_wts    = g.dev_alloc<float>(NcMailLayerReq::MAX_PAIRS, err))) return false;
            if (!(g.d_mb_hot_ngrp   = g.dev_alloc<int32_t>(1, err))) return false;
            if (!(g.d_mb_n_cold     = g.dev_alloc<int32_t>(1, err))) return false;
            if (!(g.d_mb_w2_part    = g.dev_alloc<float>((size_t)NcMailLayerReq::MAX_PAIRS * (size_t)L, err))) return false;
            if (!(g.d_mb_tok_hot    = g.dev_alloc<NcMailTokHot>(1, err))) return false;
            g.mb_n_layers = cfg_.num_moe_layers;
            const size_t req_b  = (size_t)g.mb_n_layers * sizeof(NcMailLayerReq);
            const size_t resp_b = (size_t)g.mb_n_layers * sizeof(NcMailLayerResp);
            const size_t ctrl_b = sizeof(NcMailControl);
            if (cudaHostAlloc((void**)&g.h_mb_req, req_b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                cudaHostAlloc((void**)&g.h_mb_resp, resp_b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                cudaHostAlloc((void**)&g.h_mb_ctrl, ctrl_b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer((void**)&g.d_mb_req, g.h_mb_req, 0) == cudaSuccess &&
                cudaHostGetDevicePointer((void**)&g.d_mb_resp, g.h_mb_resp, 0) == cudaSuccess &&
                cudaHostGetDevicePointer((void**)&g.d_mb_ctrl, g.h_mb_ctrl, 0) == cudaSuccess) {
                std::memset(g.h_mb_req,  0, req_b);
                std::memset(g.h_mb_resp, 0, resp_b);
                std::memset(g.h_mb_ctrl, 0, ctrl_b);
            } else {
                cudaGetLastError();
                if (g.h_mb_req)  { cudaFreeHost(g.h_mb_req);  g.h_mb_req = nullptr; }
                if (g.h_mb_resp) { cudaFreeHost(g.h_mb_resp); g.h_mb_resp = nullptr; }
                if (g.h_mb_ctrl) { cudaFreeHost(g.h_mb_ctrl); g.h_mb_ctrl = nullptr; }
                g.d_mb_req = nullptr; g.d_mb_resp = nullptr; g.d_mb_ctrl = nullptr;
                g.mb_n_layers = 0;
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
        placement_.scratch_gib[(size_t)gi]  += (double)(g.tracked_alloc_bytes - tr0) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    {
        int hs = 0;
        const bool mtp_ok = opts.load_mtp && (cfg_.has_mtp || !impl_->is_gguf);
        if (mtp_ok || opts.lookup_min_match > 0) {
            const int md = mtp_ok ? std::clamp(opts.mtp_depth, 1, 7) : 0;
            const int ld = (opts.lookup_min_match > 0) ? std::clamp(opts.lookup_max_t, 1, 7) : 0;
            hs = std::clamp(1 + std::max(md, ld), 2, 8);
            if (nc_batch_spec_mode() > 0 && opts_.parallel_slots > 1) {
                const int need_b = std::min(8, 2 * opts_.parallel_slots);
                hs = std::max(hs, need_b);
                if (opts_.parallel_slots >= 2 && md >= 2) hs = std::max(hs, 6);
                if (opts_.parallel_slots >= 2 && md >= 3 && nc_batch_spec_mode() == 5) hs = 8;
            }
        }
        impl_->gdp_hist_slots = hs;
    }
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        const size_t blk_tr0 = g.tracked_alloc_bytes;
        size_t blk_state_bytes = 0;
        size_t blk_kv_bytes = 0;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                const size_t st0 = g.tracked_alloc_bytes;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (impl_->gdp_hist_slots > 0) {
                    const size_t hs = (size_t)impl_->gdp_hist_slots;
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>(hs * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
                blk_state_bytes += (g.tracked_alloc_bytes - st0);
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                const size_t kv0 = g.tracked_alloc_bytes;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err, 0, use_vram_arena)) return false;
                blk_kv_bytes += (g.tracked_alloc_bytes - kv0);
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                const size_t st0 = g.tracked_alloc_bytes;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (impl_->gdp_hist_slots > 0) {
                    const size_t hs = (size_t)impl_->gdp_hist_slots;
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>(hs * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>(hs * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
                blk_state_bytes += (g.tracked_alloc_bytes - st0);
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                const size_t kv0 = g.tracked_alloc_bytes;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err, 0, use_vram_arena)) return false;
                blk_kv_bytes += (g.tracked_alloc_bytes - kv0);
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
        const size_t blk_tot = g.tracked_alloc_bytes - blk_tr0;
        const size_t blk_w_b = (blk_tot > blk_state_bytes + blk_kv_bytes) ? (blk_tot - blk_state_bytes - blk_kv_bytes) : 0;
        placement_.weights_gib[(size_t)gi]   += (double)blk_w_b / (1024.0 * 1024.0 * 1024.0);
        placement_.gdp_state_gib[(size_t)gi] += (double)blk_state_bytes / (1024.0 * 1024.0 * 1024.0);
        placement_.dsa_kv_gib[(size_t)gi]    += (double)blk_kv_bytes / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate per-slot GDP states & DSA KV caches for extra concurrent batch slots (1..parallel_slots-1)
    if (opts_.parallel_slots > 1) {
        const int n_extra = opts_.parallel_slots - 1;
        impl_->extra_gdp_states.resize((size_t)n_extra);
        impl_->extra_dsa_caches.resize((size_t)n_extra);
        for (int si = 0; si < n_extra; ++si) {
            impl_->extra_gdp_states[(size_t)si].resize((size_t)cfg_.num_gdp_layers);
            impl_->extra_dsa_caches[(size_t)si].resize((size_t)cfg_.num_dsa_layers);
            for (int b = 0; b < n_blocks; ++b) {
                const auto& spec = cfg_.blocks[(size_t)b];
                const int gi = gpu_of_block(b);
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t fb0 = 0, fb1 = 0, tb = 0;
                cudaMemGetInfo(&fb0, &tb);
                const size_t tr_ex0 = g.tracked_alloc_bytes;
                if (spec.mixer == MixerKind::GDP) {
                    auto& gs = impl_->extra_gdp_states[(size_t)si][(size_t)spec.gdp_idx];
                    if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                    // Phase 11: share slot-0 GDP rollback history scratch across all slots (0.00 GiB extra VRAM;
                    // exclusively written during single-slot speculative verify when record_gdp_hist == true).
                    const auto& gs0 = impl_->gdp_states[(size_t)spec.gdp_idx];
                    gs.q_conv_hist = gs0.q_conv_hist;
                    gs.k_conv_hist = gs0.k_conv_hist;
                    gs.v_conv_hist = gs0.v_conv_hist;
                    gs.ssm_hist    = gs0.ssm_hist;
                    placement_.gdp_state_gib[(size_t)gi] += (double)(g.tracked_alloc_bytes - tr_ex0) / (1024.0 * 1024.0 * 1024.0);
                } else {
                    auto& dc = impl_->extra_dsa_caches[(size_t)si][(size_t)spec.dsa_idx];
                    if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err, 0, use_vram_arena)) return false;
                    placement_.dsa_kv_gib[(size_t)gi] += (double)(g.tracked_alloc_bytes - tr_ex0) / (1024.0 * 1024.0 * 1024.0);
                }
                cudaMemGetInfo(&fb1, &tb);
                if (fb0 > fb1) {
                    placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
                }
            }
        }
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);
        const size_t tr_out_w0 = gl.tracked_alloc_bytes;

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        placement_.weights_gib[(size_t)(n_gpus - 1)] += (double)(gl.tracked_alloc_bytes - tr_out_w0) / (1024.0 * 1024.0 * 1024.0);
        const size_t tr_out_sc0 = gl.tracked_alloc_bytes;
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax_perm * H, err))) return false;
        const size_t n_slots_h = (size_t)std::max(1, opts.parallel_slots);
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(n_slots_h * (size_t)H, err))) return false;
        NC_CUDA_CHECK(cudaMemset(gl.d_saved_last_h, 0, n_slots_h * (size_t)H * sizeof(__nv_bfloat16)));
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)8 * cfg_.vocab_size, err))) return false;
        // Phase 11: nc_argmax_f32_batched requires 33 * B elements (264 at B=8 greedy MTP); allocate 512!
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(512, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(512, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(GpuCtx::CAND_BATCH_CAP, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>((size_t)GpuCtx::CAND_BATCH_CAP * GpuCtx::CAND_MAX, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>((size_t)GpuCtx::CAND_BATCH_CAP * GpuCtx::CAND_ID_STRIDE, err))) return false;
        placement_.scratch_gib[(size_t)(n_gpus - 1)] += (double)(gl.tracked_alloc_bytes - tr_out_sc0) / (1024.0 * 1024.0 * 1024.0);
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_argmax_id, (size_t)16 * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_argmax_val, (size_t)16 * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_cnt, (size_t)GpuCtx::CAND_BATCH_CAP * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_val, (size_t)GpuCtx::CAND_BATCH_CAP * GpuCtx::CAND_MAX * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_id,  (size_t)GpuCtx::CAND_BATCH_CAP * GpuCtx::CAND_ID_STRIDE * sizeof(int32_t)));

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            const size_t tr_mtp_w0 = gl.tracked_alloc_bytes;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err, false)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            placement_.weights_gib[(size_t)(n_gpus - 1)] += (double)(gl.tracked_alloc_bytes - tr_mtp_w0) / (1024.0 * 1024.0 * 1024.0);
            const size_t tr_mtp_kv0 = gl.tracked_alloc_bytes;
            const int mtp_win = nc_mtp_kv_window();
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err, mtp_win)) return false;
            m.extra_caches.clear();
            m.slot_pos.assign((size_t)std::max(1, opts_.parallel_slots), 0);
            if (opts_.parallel_slots > 1 && m.cache.ring_window > 0) {
                m.extra_caches.resize((size_t)(opts_.parallel_slots - 1));
                for (int s = 1; s < opts_.parallel_slots; ++s) {
                    if (!impl_->alloc_dsa_cache(gl, m.extra_caches[(size_t)(s - 1)], cfg_, opts, err, mtp_win)) return false;
                }
            }
            placement_.mtp_kv_gib[(size_t)(n_gpus - 1)] += (double)(gl.tracked_alloc_bytes - tr_mtp_kv0) / (1024.0 * 1024.0 * 1024.0);
            placement_.mtp_kv_cap = (m.cache.ring_window > 0) ? m.cache.ring_window : opts.max_ctx;
            const size_t tr_mtp_sc0 = gl.tracked_alloc_bytes;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmix_perm * H, err))) return false;
            if (use_vram_arena) gl.prefill_has_mtp = true;
            placement_.scratch_gib[(size_t)(n_gpus - 1)] += (double)(gl.tracked_alloc_bytes - tr_mtp_sc0) / (1024.0 * 1024.0 * 1024.0);
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        // Compute content-bound 64-bit model+weights fingerprint (sampling start/mid/end of EVERY tensor
        // across main model + optional external MTP file + all state-affecting config hyperparameters).
        {
            uint64_t fp = 0x243F6A8885A308D3ULL;
            auto mix_u64 = [&](uint64_t v) {
                fp ^= v + 0x9E3779B97F4A7C15ULL + (fp << 6) + (fp >> 2);
                fp = (fp ^ (fp >> 30)) * 0xBF58476D1CE4E5B9ULL;
            };
            auto mix_bytes = [&](const void* p, size_t n) {
                const uint8_t* b = static_cast<const uint8_t*>(p);
                size_t i = 0;
                for (; i + 8 <= n; i += 8) {
                    uint64_t w = 0;
                    std::memcpy(&w, b + i, 8);
                    mix_u64(w);
                }
                if (i < n) {
                    uint64_t tail = 0;
                    std::memcpy(&tail, b + i, n - i);
                    mix_u64(tail ^ ((uint64_t)(n - i) << 56));
                }
            };
            auto mix_f32 = [&](float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); mix_u64((uint64_t)u); };
            mix_u64((uint64_t)cfg_.vocab_size);
            mix_u64((uint64_t)cfg_.dim);
            mix_u64((uint64_t)cfg_.hidden_dim);
            mix_u64((uint64_t)cfg_.num_experts);
            mix_u64((uint64_t)cfg_.num_experts_per_tok);
            mix_u64((uint64_t)cfg_.expert_latent_dim);
            mix_u64((uint64_t)cfg_.expert_hidden_dim);
            mix_u64((uint64_t)cfg_.num_gdp_layers);
            mix_u64((uint64_t)cfg_.num_dsa_layers);
            mix_u64((uint64_t)cfg_.head_dim);
            mix_u64((uint64_t)cfg_.dsa_head_dim);
            mix_u64((uint64_t)cfg_.dsa_n_heads);
            mix_u64((uint64_t)cfg_.dsa_topk);
            mix_u64((uint64_t)cfg_.n_heads);
            mix_u64((uint64_t)cfg_.n_kv_heads);
            mix_u64((uint64_t)cfg_.gdp_n_v_heads);
            mix_u64((uint64_t)cfg_.gdp_n_qk_heads);
            mix_u64((uint64_t)cfg_.gdp_qk_head_dim);
            mix_u64((uint64_t)cfg_.gdp_v_head_dim);
            mix_u64((uint64_t)cfg_.gdp_num_householder);
            mix_f32(cfg_.norm_eps);
            mix_f32(cfg_.dsa_norm_eps);
            mix_f32(cfg_.routed_scale);
            mix_f32(cfg_.gdp_decay_lower_bound);
            mix_f32(cfg_.wide_max_forget);
            mix_f32(cfg_.clamp_scale);
            mix_u64(impl_->mtp.loaded ? 1ULL : 0ULL);

            uint8_t sample_buf[256];
            auto mix_gguf_dir = [&](const NcGgufDir& gdir) {
                std::vector<std::string> names;
                names.reserve(gdir.tensors().size());
                for (const auto& kv : gdir.tensors()) names.push_back(kv.first);
                std::sort(names.begin(), names.end());
                std::string serr;
                for (const auto& nm : names) {
                    const auto& t = gdir.tensors().at(nm);
                    mix_bytes(nm.data(), nm.size());
                    mix_u64((uint64_t)t.nbytes);
                    mix_u64((uint64_t)t.qtype);
                    for (int64_t d : t.dims) mix_u64((uint64_t)d);
                    if (t.nbytes > 0) {
                        const uint64_t offs[3] = {
                            0ULL,
                            (t.nbytes > 256ULL) ? ((t.nbytes / 2ULL) & ~7ULL) : 0ULL,
                            (t.nbytes > 256ULL) ? (t.nbytes - 256ULL) : 0ULL
                        };
                        const int n_pts = (t.nbytes <= 256ULL) ? 1 : 3;
                        for (int pi = 0; pi < n_pts; ++pi) {
                            const size_t take = (size_t)std::min<uint64_t>(256ULL, t.nbytes - offs[pi]);
                            if (gdir.read_slice(nm, offs[pi], sample_buf, take, serr)) {
                                mix_bytes(sample_buf, take);
                            }
                        }
                    }
                }
            };
            if (impl_->is_gguf) {
                mix_gguf_dir(impl_->gguf);
                if (impl_->has_mtp_gguf && impl_->mtp.loaded) {
                    mix_u64(0x4D54504747554631ULL); // "MTPGGUF1"
                    mix_gguf_dir(impl_->mtp_gguf);
                }
            } else {
                std::vector<std::string> names;
                names.reserve(impl_->st.tensors.size());
                for (const auto& kv : impl_->st.tensors) names.push_back(kv.first);
                std::sort(names.begin(), names.end());
                for (const auto& nm : names) {
                    const auto& t = impl_->st.tensors.at(nm);
                    mix_bytes(nm.data(), nm.size());
                    mix_u64((uint64_t)t.nbytes);
                    mix_bytes(t.dtype.data(), t.dtype.size());
                    for (int64_t d : t.shape) mix_u64((uint64_t)d);
                    if (t.shard_idx >= 0 && (size_t)t.shard_idx < impl_->st.shard_paths.size() && t.nbytes > 0) {
                        std::ifstream sf(impl_->st.shard_paths[(size_t)t.shard_idx], std::ios::binary);
                        if (sf) {
                            const uint64_t offs[3] = {
                                0ULL,
                                (t.nbytes > 256ULL) ? ((t.nbytes / 2ULL) & ~7ULL) : 0ULL,
                                (t.nbytes > 256ULL) ? (t.nbytes - 256ULL) : 0ULL
                            };
                            const int n_pts = (t.nbytes <= 256ULL) ? 1 : 3;
                            for (int pi = 0; pi < n_pts; ++pi) {
                                const size_t take = (size_t)std::min<uint64_t>(256ULL, t.nbytes - offs[pi]);
                                sf.seekg((std::streamoff)(t.abs_offset + offs[pi]), std::ios::beg);
                                if (sf.read(reinterpret_cast<char*>(sample_buf), (std::streamsize)take)) {
                                    mix_bytes(sample_buf, take);
                                }
                            }
                        }
                    }
                }
            }
            impl_->model_fingerprint = fp;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+) OR Turing sm_75 FP16 TC scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const size_t tr_deq0 = g.tracked_alloc_bytes;
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = std::max((size_t)2 * (size_t)Tmax * g.max_f32_io,
                                            (size_t)Tmax * g.max_f16_io);
        if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0 || f32_io_need > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (use_vram_arena) {
                g.prefill_fp8_deq_elems = need;
                g.d_fp8_deq = nullptr;
                g.fp8_deq_elems = 0;
            } else {
                if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
                g.fp8_deq_elems = need;
            }
        }
        // Build per-GPU, per-slot batched GDP rollback pointer tables (enables zero-replay rollback on ANY slot!)
        {
            const int n_sl = std::max(1, opts.parallel_slots);
            g.d_gdp_rb_entries_slot.assign((size_t)n_sl, nullptr);
            g.n_gdp_rb_entries = 0;
            for (int s = 0; s < n_sl; ++s) {
                std::vector<GdpRollbackEntry> rbs;
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP) continue;
                    const auto& gs = impl_->gdp_state_of(s, bw.spec.gdp_idx);
                    if (gs.ssm_hist != nullptr) {
                        rbs.push_back(GdpRollbackEntry{
                            gs.q_conv, gs.q_conv_hist, gs.k_conv, gs.k_conv_hist,
                            gs.v_conv, gs.v_conv_hist, gs.ssm, gs.ssm_hist
                        });
                    }
                }
                if (!rbs.empty()) {
                    if (!(g.d_gdp_rb_entries_slot[(size_t)s] = g.dev_alloc<GdpRollbackEntry>(rbs.size(), err))) return false;
                    NC_CUDA_CHECK(cudaMemcpy(g.d_gdp_rb_entries_slot[(size_t)s], rbs.data(),
                                             rbs.size() * sizeof(GdpRollbackEntry), cudaMemcpyHostToDevice));
                    g.n_gdp_rb_entries = (int)rbs.size();
                }
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        if (nc_w2_colmajor_enabled() && !nc_w2_colmajor_gpu_enabled() && impl_->max_eb_total > 0) {
            impl_->arena_repack_L = cfg_.expert_latent_dim;
            impl_->arena_repack_I = cfg_.expert_hidden_dim;
            const size_t w2_need = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2) +
                                   (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
            if (!Impl::ensure_w2_repack_tmp(g, w2_need, err)) return false;
        }
        const bool want_cold_stage = (nc_prefill_gpu_cold_min() > 0 || nc_prefill_dynamic_split_enabled());
        const size_t deq_elems_for_stage = use_vram_arena ? g.prefill_fp8_deq_elems : g.fp8_deq_elems;
        if (want_cold_stage && Tmax >= 256 && impl_->max_eb_total > 0 && (use_vram_arena || deq_elems_for_stage > 0)) {
            const size_t deq_bytes = deq_elems_for_stage * sizeof(__nv_bfloat16);
            int half_cap = use_vram_arena
                ? 8
                : std::min(8, (int)(deq_bytes / ((size_t)GpuCtx::COLD_STAGE_RING * impl_->max_eb_total)));
            if (const char* v = std::getenv("STRATA_NC_COLD_STAGE_SLOTS"); v && v[0]) {
                const int ov = std::atoi(v);
                if (ov >= 2 && ov <= 16) half_cap = ov;
            }
            if (half_cap >= 2) {
                g.cold_stage_cap = half_cap;
                g.cold_stage_eb_bytes = impl_->max_eb_total;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_deq_free, cudaEventDisableTiming));
                const size_t max_tasks = std::min<size_t>(
                    (size_t)Tmax_alloc * (size_t)K,
                    std::max<size_t>((size_t)Tmax_alloc, 32768u));
                g.cold_stage_max_tasks  = max_tasks;
                g.cold_stage_max_groups = max_tasks;
                for (int ri = 0; ri < GpuCtx::COLD_STAGE_RING; ++ri) {
                    NC_CUDA_CHECK(cudaMallocHost(&g.h_cold_stage[ri], (size_t)half_cap * impl_->max_eb_total));
                    NC_CUDA_CHECK(cudaMallocHost(&g.h_staged_groups[ri], max_tasks * sizeof(GpuExpertGroup)));
                    NC_CUDA_CHECK(cudaMallocHost(&g.h_staged_tok[ri], max_tasks * sizeof(int32_t)));
                    NC_CUDA_CHECK(cudaMallocHost(&g.h_staged_wt[ri], max_tasks * sizeof(float)));
                    if (!use_vram_arena) {
                        if (!(g.d_staged_groups[ri] = g.dev_alloc<GpuExpertGroup>(max_tasks, err))) return false;
                        if (!(g.d_staged_tok[ri]    = g.dev_alloc<int32_t>(max_tasks, err))) return false;
                        if (!(g.d_staged_wt[ri]     = g.dev_alloc<float>(max_tasks, err))) return false;
                    }
                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_h2d[ri], cudaEventDisableTiming));
                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_gpu_done[ri], cudaEventDisableTiming));
                    g.cold_h2d_pending[ri] = false;
                    g.cold_gpu_pending[ri] = false;
                }
                if (!opts.quiet) {
                    const char* where = use_vram_arena ? "dedicated arena ring" : "d_fp8_deq";
                    if (nc_prefill_dynamic_split_enabled()) {
                        const auto sp = nc_prefill_split_params();
                        std::fprintf(stderr, "[nc]   GPU %d: prefill cold-expert PCIe staging active (%dx%d slots in %s, dynamic split pcie=%.0fus read=%.0fus tok=%.2fus base=%.2fus/t min_c=%d)\n",
                                     g.dev_id, GpuCtx::COLD_STAGE_RING, half_cap, where, sp.t_pcie_us, sp.t_cpu_read_us, sp.t_cpu_tok_us, sp.t_gpu_base_per_tok, sp.min_gpu_toks);
                    } else {
                        std::fprintf(stderr, "[nc]   GPU %d: prefill cold-expert PCIe staging active (%dx%d slots in %s, thresh>=%d tok)\n",
                                     g.dev_id, GpuCtx::COLD_STAGE_RING, half_cap, where, nc_prefill_gpu_cold_min());
                    }
                }
            }
        }
        if (use_vram_arena) {
            g.capture_scratch(g.dec_scratch);
            GpuCtx::ScratchPtrSet dummy_ps{};
            g.prefill_scratch_bytes = Impl::arena_layout_prefill_scratch(nullptr, dummy_ps, g, cfg_, opts.max_ctx);
        }
        placement_.scratch_gib[(size_t)gi] += (double)(g.tracked_alloc_bytes - tr_deq0) / (1024.0 * 1024.0 * 1024.0);
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax_alloc * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax_alloc * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax_alloc * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax_alloc * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf && impl_->gpus[0].d_moe_lat_q8 != nullptr) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax_alloc * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax_alloc * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax_alloc * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax_alloc * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax_alloc * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax_alloc * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax_alloc * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax_alloc * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax_alloc * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, cfg_.num_moe_layers});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        if (use_vram_arena && gi == 0 && !gpu_moes.empty()) {
            const size_t eb0 = gpu_moes[0].first->eb.total();
            bool uniform_eb = (eb0 > 0);
            for (const auto& pr : gpu_moes) {
                if (pr.first->eb.total() != eb0) { uniform_eb = false; break; }
            }
            if (!uniform_eb) {
                err = "STRATA_NC_VRAM_ARENA requires uniform MoE expert slot size across layers (set STRATA_NC_VRAM_ARENA=0)";
                return false;
            }
            // 1. Load all MoE host arenas (slots=0, promote_thresh=1) and tiny device metadata BEFORE sizing d_arena!
            for (size_t li = 0; li < gpu_moes.size(); ++li) {
                MoeLayerWeights* mp = gpu_moes[li].first;
                const int mi = gpu_moes[li].second;
                const uint64_t* hot_ptr = nullptr;
                if (placement_.eprof_loaded && mi >= 0 && mi <= cfg_.num_moe_layers &&
                    (size_t)(mi + 1) * (size_t)cfg_.num_experts <= impl_->eprof_counts.size()) {
                    const uint64_t* cand = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                    for (int e = 0; e < cfg_.num_experts; ++e) {
                        if (cand[e] > 0) { hot_ptr = cand; break; }
                    }
                }
                const bool use_gguf_exp = (mp->gguf_src != nullptr);
                bool ok = use_gguf_exp
                    ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, 0, 1, err, nullptr, 0, hot_ptr)
                    : impl_->load_moe_experts_placed(g, *mp, cfg_, 0, 1, err, nullptr, 0, hot_ptr);
                if (!ok) return false;
                mp->moe_idx = (int)li;
                mp->pinned_mxfp4_no_host = false;
                if (opts.promote_thresh > 0) {
                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
                }
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!(mp->d_expert_to_slot = g.dev_alloc<int32_t>((size_t)cfg_.num_experts, err))) return false;
                total_ram_bytes += mp->host_arena_bytes;
            }
            for (int ri = 0; ri < GpuCtx::ARENA_REFILL_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.arena_refill[ri].h_buf, eb0));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.arena_refill[ri].ev, cudaEventDisableTiming));
                g.arena_refill[ri].in_flight = false;
            }
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_arena_prefill_done, cudaEventDisableTiming));

            // 2. Allocate ONE single contiguous d_arena consuming all remaining free_b - reserve_b!
            cudaMemGetInfo(&free_b, &tot_b);
            size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
            const size_t arena_bytes = avail_b & ~size_t(255u);
            const size_t page_b = impl_->dsa_caches[0].page_bytes;
            const size_t bundle_b = (size_t)cfg_.num_dsa_layers * page_b;
            const int E = cfg_.num_experts;
            const int floor_per_layer = std::min(E, std::max(16, cfg_.num_experts_per_tok));
            const int min_exp_slots = (int)gpu_moes.size() * floor_per_layer;
            const size_t min_need = (size_t)min_exp_slots * eb0 + g.prefill_scratch_bytes + bundle_b + 512u;
            if (arena_bytes < min_need) {
                err = "STRATA_NC_VRAM_ARENA: insufficient VRAM (" +
                      std::to_string(arena_bytes / (1024 * 1024)) + " MiB avail, need >= " +
                      std::to_string(min_need / (1024 * 1024)) + " MiB; lower --chunk or set STRATA_NC_VRAM_ARENA=0)";
                return false;
            }
            if (!(g.d_arena = g.dev_alloc<uint8_t>(arena_bytes, err))) return false;
            g.arena_active        = true;
            g.arena_bytes         = arena_bytes;
            g.arena_slot_stride   = eb0;
            g.arena_total_slots   = (int)(arena_bytes / eb0);
            g.arena_min_exp_slots = std::min(g.arena_total_slots, min_exp_slots);
            g.arena_page_bytes    = page_b;
            g.arena_bundle_bytes  = bundle_b;
            g.arena_kv_bundles_hwm = 0;
            g.arena_host_overflow_bundles = 0;
            g.arena_moes.clear();
            for (const auto& pr : gpu_moes) g.arena_moes.push_back(pr.first);
            g.arena_slot_layer.assign((size_t)g.arena_total_slots, -1);
            g.arena_slot_exp.assign((size_t)g.arena_total_slots, -1);
            g.arena_slot_lru.assign((size_t)g.arena_total_slots, 0);
            g.arena_free_slots.clear();
            g.arena_evicted_stack.clear();
            g.arena_bundle_owner.clear();

            // 3. Build global bottom-up .eprof placement: hottest experts at bottom (gslot=0), coldest at top!
            const size_t M = gpu_moes.size();
            std::vector<std::vector<int>> exp_orders(M);
            std::vector<std::vector<double>> norm_scores(M);
            std::vector<bool> layer_profiled(M, false);
            std::vector<double> avg_rank_score((size_t)E, 0.0);
            int n_prof = 0;
            for (size_t li = 0; li < M; ++li) {
                MoeLayerWeights* mp = gpu_moes[li].first;
                auto& ord = exp_orders[li];
                ord.reserve((size_t)E);
                for (int e = 0; e < E; ++e) {
                    if (mp->slices[(size_t)e].fmt == ExpertFmt::MXFP4 || mp->slices[(size_t)e].fmt == ExpertFmt::KQUANT) {
                        ord.push_back(e);
                    }
                }
                double lsum = 0.0;
                if (mp->eprof_seed_hits.size() == (size_t)E) {
                    for (int e : ord) lsum += (double)mp->eprof_seed_hits[(size_t)e];
                }
                if (lsum > 0.0) {
                    layer_profiled[li] = true;
                    n_prof++;
                    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                        return mp->eprof_seed_hits[(size_t)a] > mp->eprof_seed_hits[(size_t)b];
                    });
                    norm_scores[li].resize(ord.size(), 0.0);
                    for (size_t k = 0; k < ord.size(); ++k) {
                        const double sc = (double)mp->eprof_seed_hits[(size_t)ord[k]] / lsum;
                        norm_scores[li][k] = sc;
                        avg_rank_score[k] += sc;
                    }
                } else {
                    norm_scores[li].resize(ord.size(), 0.0);
                }
            }
            if (n_prof > 0) {
                for (int k = 0; k < E; ++k) avg_rank_score[(size_t)k] /= (double)n_prof;
            } else {
                for (int k = 0; k < E; ++k) avg_rank_score[(size_t)k] = 1.0 / (double)(k + 1);
            }
            for (size_t li = 0; li < M; ++li) {
                if (!layer_profiled[li]) {
                    for (size_t k = 0; k < norm_scores[li].size(); ++k) {
                        norm_scores[li][k] = avg_rank_score[k];
                    }
                }
            }

            struct GlobalCand {
                double score;
                int    li;
                int    e;
                int    rank;
            };
            std::vector<GlobalCand> floor_cands;
            std::vector<GlobalCand> tail_cands;
            floor_cands.reserve(M * (size_t)floor_per_layer);
            tail_cands.reserve(M * (size_t)E);
            const int mtp_cap = nc_mtp_arena_max_slots();
            for (size_t li = 0; li < M; ++li) {
                const auto& ord = exp_orders[li];
                const bool is_mtp_li = (impl_->mtp.loaded && gpu_moes[li].second == cfg_.num_moe_layers);
                const int lim_ord = (is_mtp_li && mtp_cap > 0) ? std::min((int)ord.size(), mtp_cap) : (int)ord.size();
                const int fl = std::min(lim_ord, floor_per_layer);
                for (int k = 0; k < fl; ++k) {
                    floor_cands.push_back({norm_scores[li][(size_t)k], (int)li, ord[(size_t)k], k});
                }
                for (int k = fl; k < lim_ord; ++k) {
                    tail_cands.push_back({norm_scores[li][(size_t)k], (int)li, ord[(size_t)k], k});
                }
            }
            std::stable_sort(tail_cands.begin(), tail_cands.end(), [](const GlobalCand& a, const GlobalCand& b) {
                if (a.score != b.score) return a.score > b.score;
                if (a.rank != b.rank) return a.rank < b.rank;
                return a.li < b.li;
            });

            std::vector<GlobalCand> placed;
            placed.reserve((size_t)g.arena_total_slots);
            for (const auto& c : floor_cands) {
                if ((int)placed.size() < g.arena_total_slots) placed.push_back(c);
            }
            for (const auto& c : tail_cands) {
                if ((int)placed.size() < g.arena_total_slots) placed.push_back(c);
                else break;
            }
            const int init_slots = (int)placed.size();
            g.arena_exp_limit = g.arena_total_slots;
            for (int sl = g.arena_total_slots - 1; sl >= init_slots; --sl) {
                g.arena_free_slots.push_back(sl);
            }
            for (size_t li = 0; li < M; ++li) {
                MoeLayerWeights* mp = gpu_moes[li].first;
                mp->d_expert_pool = g.d_arena;
                mp->arena_gslots.clear();
                mp->expert_to_slot.assign((size_t)E, -1);
                mp->lru_clock = 1;
            }

            constexpr int UP_BATCH = 16;
            std::vector<uint8_t> up_stage((size_t)UP_BATCH * eb0);
            for (int s0 = 0; s0 < init_slots; s0 += UP_BATCH) {
                const int cnt = std::min(UP_BATCH, init_slots - s0);
                for (int j = 0; j < cnt; ++j) {
                    const auto& c = placed[(size_t)(s0 + j)];
                    MoeLayerWeights* mp = gpu_moes[(size_t)c.li].first;
                    const int gslot = s0 + j;
                    std::memcpy(up_stage.data() + (size_t)j * eb0, mp->host_w1_p(c.e), eb0);
                    mp->expert_to_slot[(size_t)c.e] = gslot;
                    mp->arena_gslots.push_back(gslot);
                    g.arena_slot_layer[(size_t)gslot] = (int16_t)c.li;
                    g.arena_slot_exp[(size_t)gslot]   = (int16_t)c.e;
                    g.arena_slot_lru[(size_t)gslot]   = 1;
                }
                NC_CUDA_CHECK(cudaMemcpy(g.d_arena + (size_t)s0 * eb0, up_stage.data(),
                                         (size_t)cnt * eb0, cudaMemcpyHostToDevice));
                for (int j = 0; j < cnt; ++j) {
                    const auto& c = placed[(size_t)(s0 + j)];
                    MoeLayerWeights* mp = gpu_moes[(size_t)c.li].first;
                    if (mp->w2_colmajor && !mp->gpu_w2_colmajor) {
                        Impl::repack_expert_w2_gpu_inplace(
                            g, *mp, g.d_arena + (size_t)(s0 + j) * eb0,
                            cfg_.expert_latent_dim, cfg_.expert_hidden_dim, g.stream);
                    }
                }
            }
            if (nc_w2_colmajor_enabled() && !nc_w2_colmajor_gpu_enabled()) {
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            }
            int mn_sl = E, mx_sl = 0;
            int mtp_sl = -1;
            for (size_t li = 0; li < M; ++li) {
                MoeLayerWeights* mp = gpu_moes[li].first;
                mp->vram_slots = (int)mp->arena_gslots.size();
                if (impl_->mtp.loaded && gpu_moes[li].second == cfg_.num_moe_layers) {
                    mtp_sl = mp->vram_slots;
                } else {
                    mn_sl = std::min(mn_sl, mp->vram_slots);
                    mx_sl = std::max(mx_sl, mp->vram_slots);
                }
                NC_CUDA_CHECK(cudaMemcpy(mp->d_expert_to_slot, mp->expert_to_slot.data(),
                                         (size_t)E * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            if (mn_sl > mx_sl) mn_sl = mx_sl;
            total_vram_exp = init_slots;
            placement_.vram_slots_per_moe[0] = (M > 0) ? (init_slots / (int)M) : 0;
            placement_.expert_vram_gib[0]    = (double)((size_t)init_slots * eb0) / (1024.0 * 1024.0 * 1024.0);
            placement_.vram_arena_active     = true;
            placement_.vram_arena_gib        = (double)arena_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: Logical VRAM Arena active (%.2f GiB single pool | %d/%d experts [trunk=%d..%d avg=%d mtp=%d] | prefill_borrow=%.2f GiB | kv_bundle=%.2f MiB max_vram_bundles=%d)\n",
                             g.dev_id, placement_.vram_arena_gib,
                             init_slots, total_moe_exp, mn_sl, mx_sl, placement_.vram_slots_per_moe[0], mtp_sl,
                             (double)g.prefill_scratch_bytes / (1024.0 * 1024.0 * 1024.0),
                             (double)bundle_b / (1024.0 * 1024.0),
                             g.arena_max_vram_bundles());
            }
            continue;
        }
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        std::vector<int> layer_slots(gpu_moes.size(), slots_per_layer);
        if (nc_nonuniform_experts_enabled() && placement_.eprof_loaded && !opts.elastic &&
            gpu_moes.size() > 1 && slots_per_layer > 0 && slots_per_layer < cfg_.num_experts) {
            bool uniform_eb = true;
            const size_t eb0 = gpu_moes[0].first->eb.total();
            for (const auto& pr : gpu_moes) {
                if (pr.first->eb.total() != eb0) { uniform_eb = false; break; }
            }
            if (uniform_eb && eb0 > 0) {
                const int min_s = std::max(4, slots_per_layer / 4);
                struct Cand { double score; size_t li; };
                std::vector<Cand> cands;
                cands.reserve(gpu_moes.size() * (size_t)cfg_.num_experts);
                std::vector<int> assigned(gpu_moes.size(), slots_per_layer);
                size_t profiled_layers = 0;
                for (size_t li = 0; li < gpu_moes.size(); ++li) {
                    const int mi = gpu_moes[li].second;
                    if (mi < 0 || (size_t)(mi + 1) * (size_t)cfg_.num_experts > impl_->eprof_counts.size()) {
                        continue;
                    }
                    const uint64_t* cnts = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                    std::vector<uint64_t> sorted_c(cnts, cnts + cfg_.num_experts);
                    std::sort(sorted_c.begin(), sorted_c.end(), std::greater<uint64_t>());
                    double lsum = 0.0;
                    for (uint64_t v : sorted_c) lsum += (double)v;
                    if (lsum <= 0.0) {
                        // Unprofiled layer (e.g. MTP layer 28 on a trunk-only .eprof) keeps uniform slots_per_layer
                        // without disabling nonuniform hot placement for the profiled trunk layers!
                        continue;
                    }
                    assigned[li] = min_s;
                    profiled_layers++;
                    for (int k = min_s; k < cfg_.num_experts; ++k) {
                        cands.push_back({(double)sorted_c[(size_t)k] / lsum, li});
                    }
                }
                const size_t prof_budget = (size_t)slots_per_layer * profiled_layers;
                if (profiled_layers > 1 && prof_budget > (size_t)min_s * profiled_layers) {
                    const size_t rem = prof_budget - (size_t)min_s * profiled_layers;
                    std::nth_element(cands.begin(), cands.begin() + (std::ptrdiff_t)std::min(rem, cands.size()), cands.end(),
                                     [](const Cand& a, const Cand& b) { return a.score > b.score; });
                    const size_t take = std::min(rem, cands.size());
                    for (size_t i = 0; i < take; ++i) {
                        if (assigned[cands[i].li] < cfg_.num_experts) assigned[cands[i].li]++;
                    }
                    layer_slots = std::move(assigned);
                    if (!opts.quiet) {
                        int mn = layer_slots[0], mx = layer_slots[0];
                        for (int v : layer_slots) { mn = std::min(mn, v); mx = std::max(mx, v); }
                        std::fprintf(stderr, "[nc]   GPU %d: nonuniform eprof placement active (%zu/%zu layers, avg=%d, min=%d, max=%d slots/MoE)\n",
                                     g.dev_id, profiled_layers, gpu_moes.size(), slots_per_layer, mn, mx);
                    }
                }
            }
        }
        for (size_t li = 0; li < gpu_moes.size(); ++li) {
            auto& pr = gpu_moes[li];
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const int my_slots = layer_slots[li];
            const uint64_t* hot_ptr = nullptr;
            if (placement_.eprof_loaded && mi >= 0 && mi <= cfg_.num_moe_layers &&
                (size_t)(mi + 1) * (size_t)cfg_.num_experts <= impl_->eprof_counts.size()) {
                const uint64_t* cand = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    if (cand[e] > 0) { hot_ptr = cand; break; }
                }
            }
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, my_slots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, my_slots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            if (!mp->expert_to_slot.empty()) {
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!(mp->d_expert_to_slot = g.dev_alloc<int32_t>((size_t)cfg_.num_experts, err))) return false;
                NC_CUDA_CHECK(cudaMemcpy(mp->d_expert_to_slot, mp->expert_to_slot.data(),
                                         (size_t)cfg_.num_experts * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Phase 14: Optional safe page-locking of per-layer host expert arenas for zero-copy async DMA promotions.
    // Stops gracefully on OS budget cap or first cudaHostRegister failure; unpinned layers transparently use h_promo_ring.
    if (nc_pin_experts_enabled() && !impl_->gpus.empty()) {
        const size_t pin_budget = nc_pin_experts_budget_bytes();
        if (pin_budget == 0u) {
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   Host expert zero-copy DMA pin: skipped (budget=0.00 GiB)\n");
            }
        } else {
            size_t pinned_bytes = 0;
            int pinned_layers = 0, total_layers = 0;
            bool reg_failed = false;
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
            auto try_pin_layer = [&](MoeLayerWeights& m) {
                if (!m.host_arena || m.host_arena_bytes == 0 || m.pinned_mxfp4_no_host) return;
                ++total_layers;
                if (reg_failed) return;
                if (m.host_arena_bytes > pin_budget || pinned_bytes > pin_budget - m.host_arena_bytes) return;
                const cudaError_t rc = cudaHostRegister(m.host_arena.get(), m.host_arena_bytes, 0u);
                if (rc == cudaSuccess) {
                    m.host_arena_pinned = true;
                    pinned_bytes += m.host_arena_bytes;
                    ++pinned_layers;
                } else {
                    (void)cudaGetLastError();
                    reg_failed = true;
                }
            };
            for (auto& bw : impl_->blocks) {
                if (bw.spec.ffn == FfnKind::MOE) try_pin_layer(bw.moe);
            }
            if (impl_->mtp.loaded) try_pin_layer(impl_->mtp.moe);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   Host expert zero-copy DMA pin: %d/%d MoE layers (%.2f GiB / %.2f GiB budget%s)\n",
                             pinned_layers, total_layers,
                             (double)pinned_bytes / (1024.0 * 1024.0 * 1024.0),
                             (double)pin_budget / (1024.0 * 1024.0 * 1024.0),
                             reg_failed ? ", stopped at OS limit" : "");
            }
        }
    }

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom or overrides an explicit cap).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    const char* env_bf16_cache = std::getenv("STRATA_NC_DENSE_BF16_CACHE");
    const bool allow_bf16_cache = (opts.vram_experts_cap_gib < 0.0) &&
                                  (!env_bf16_cache || env_bf16_cache[0] != '0');
    for (int gi = 0; allow_bf16_cache && gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            const double cg = (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            placement_.dense_gib[(size_t)gi] += cg;
            placement_.bf16_cache_gib[(size_t)gi] += cg;
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, cg);
            }
        }
    }

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb_end = 0, tb_end = 0;
        cudaMemGetInfo(&fb_end, &tb_end);
        const size_t total_delta = (g.init_free_vram > fb_end) ? (g.init_free_vram - fb_end) : 0;
        const size_t ovh = (total_delta > g.tracked_alloc_bytes) ? (total_delta - g.tracked_alloc_bytes) : 0;
        placement_.runtime_overhead_gib[(size_t)gi] = (double)ovh / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    impl_->cpu_pool->set_profile_timing(opts.profile_stages);
    impl_->start_mb_service();
    impl_->prof.init(impl_->gpus.empty() ? -1 : impl_->gpus[0].dev_id, opts.profile_stages);
    impl_->slot_suffix_drafters.clear();
    impl_->slot_suffix_synced_len.assign((size_t)std::max(1, opts_.parallel_slots), 0u);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->slot_suffix_drafters.resize((size_t)std::max(1, opts_.parallel_slots));
        for (int s = 0; s < opts_.parallel_slots; ++s) {
            impl_->slot_suffix_drafters[(size_t)s] = std::make_unique<strata::spec::SuffixDrafter>(
                min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
            impl_->slot_suffix_drafters[(size_t)s]->configure_from_env();
        }
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | mb=%d | w2cm=%d | promote=%d | MTP=%d | eprof=%d | kv=%s idx_kv=%s | slots=%d | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, (int)nc_decode_mailbox_enabled(),
                     (int)nc_w2_colmajor_enabled(), opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), nc_idx_kv_type_name(opts.idx_kv_type),
                     opts_.parallel_slots, opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            size_t fb_now = 0, tb_now = 0;
            cudaSetDevice(g.dev_id);
            cudaMemGetInfo(&fb_now, &tb_now);
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
            std::fprintf(stderr, "[nc]     VRAM audit: weights=%.2f dsa_kv=%.2f mtp_kv=%.2f(cap=%d) gdp=%.2f scratch=%.2f bf16_cache=%.2f rt_ovh=%.2f experts=%.2f%s | free=%.2f/%.2f GiB\n",
                         placement_.weights_gib[(size_t)gi], placement_.dsa_kv_gib[(size_t)gi],
                         placement_.mtp_kv_gib[(size_t)gi], placement_.mtp_kv_cap,
                         placement_.gdp_state_gib[(size_t)gi], placement_.scratch_gib[(size_t)gi],
                         placement_.bf16_cache_gib[(size_t)gi], placement_.runtime_overhead_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         (gi == 0 && placement_.vram_arena_active) ? " [ARENA]" : "",
                         (double)fb_now / (1024.0 * 1024.0 * 1024.0),
                         (double)tb_now / (1024.0 * 1024.0 * 1024.0));
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    pin_host_thread();
    return true;
}

int NcEngine::slot_pos(int slot) const {
    if (slot == 0) return cur_pos_;
    if (slot < 0 || slot >= (int)slot_pos_.size()) return 0;
    return slot_pos_[(size_t)slot];
}

void NcEngine::reset_slot(int slot) {
    if (impl_->mb_in_flight) impl_->abort_decode_mailbox();
    if (slot < 0 || slot >= opts_.parallel_slots) return;
    if (slot < (int)slot_pos_.size()) slot_pos_[(size_t)slot] = 0;
    if (slot < (int)slot_active_tokens_.size()) slot_active_tokens_[(size_t)slot].clear();
    if (slot == 0) {
        cur_pos_ = 0;
    }
    impl_->reset_suffix_slot(slot);
    if (impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || slot == impl_->mtp.owner_slot)) {
        impl_->reset_mtp_controller(opts_.mtp_depth);
        impl_->mtp.set_pos_of(slot, 0);
    }
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        auto& gs = impl_->gdp_state_of(slot, bw.spec.gdp_idx);
        cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
    if (!impl_->gpus.empty() && impl_->gpus[0].arena_active && cfg_.num_dsa_layers > 0) {
        int max_cp_pos = 0;
        for (const auto& cp : impl_->checkpoints_of(slot)) {
            if (cp.pos > max_cp_pos) max_cp_pos = cp.pos;
        }
        const int keep_pages = (max_cp_pos > 0)
            ? ((max_cp_pos + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS)
            : 0;
        impl_->arena_free_slot_kv(slot, keep_pages, cfg_);
        auto& pkv = impl_->prefix_kv_of(slot);
        const size_t keep_toks = (size_t)keep_pages * (size_t)NcDsaPageLayout::PAGE_TOKS;
        if (pkv.kv_tokens.size() > keep_toks) pkv.kv_tokens.resize(keep_toks);
    }
}

void NcEngine::invalidate_slot(int slot) {
    if (slot < 0 || slot >= opts_.parallel_slots) return;
    impl_->checkpoints_of(slot).clear();
    impl_->prefix_kv_of(slot).clear();
    reset_slot(slot);
    if (impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || slot == impl_->mtp.owner_slot)) {
        impl_->mtp.set_pos_of(slot, 0); // slot is now completely wiped and clean for fresh MTP from pos=0
    }
}

void NcEngine::reset_state() {
    for (int s = 0; s < opts_.parallel_slots; ++s) {
        reset_slot(s);
    }
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
}

bool NcEngine::save_prefix_checkpoint() {
    return save_prefix_checkpoint_slot(0);
}

bool NcEngine::save_prefix_checkpoint_slot(int slot) {
    if (slot < 0 || slot >= opts_.parallel_slots) return false;
    std::string err;
    const int pos = slot_pos(slot);
    const auto& act_toks = slot_active_tokens_[(size_t)slot];
    const auto& pkv = impl_->prefix_kv_of(slot);
    auto& cps = impl_->checkpoints_of(slot);

    if (pos <= 0 || (int)act_toks.size() != pos) return false;
    if ((int)pkv.kv_tokens.size() < pos) return false;
    for (int i = 0; i < pos; ++i) {
        int t = act_toks[(size_t)i];
        if (t < 0 || pkv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    const bool use_mtp = impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || slot == impl_->mtp.owner_slot);
    const DsaCache& mdc_slot = impl_->mtp.cache_of(slot);
    const int cur_mpos = impl_->mtp.pos_of(slot);
    const bool use_mtp_ring = use_mtp && (mdc_slot.ring_window > 0);
    const bool mtp_ok_now = use_mtp && (cur_mpos >= 0) &&
                            (use_mtp_ring || cur_mpos <= (int)pkv.mtp_kv_tokens.size());

    Impl::PrefixCheckpoint cp;
    cp.pos = pos;
    cp.mtp_pos = use_mtp ? (mtp_ok_now ? cur_mpos : -1) : 0;
    cp.tokens = act_toks;
    if (mtp_ok_now && cp.mtp_pos > 0 && !use_mtp_ring) {
        cp.mtp_tokens.assign(pkv.mtp_kv_tokens.begin(), pkv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_state_of(slot, bw.spec.gdp_idx);
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    {
        auto& gl = impl_->gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cp.saved_last_h.resize((size_t)cfg_.dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), impl_->saved_last_h_of(gl, slot, cfg_.dim),
                                      (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));
        if (use_mtp_ring && mtp_ok_now && cp.mtp_pos > 0) {
            const auto& mdc = impl_->mtp.cache_of(slot);
            const int rows = std::min(cp.mtp_pos, mdc.ring_window);
            const size_t kv_row_b  = nc_kv_row_bytes(cfg_.head_dim, mdc.kv_type);
            const size_t idx_row_b = (mdc.idx_kv_type == NcIdxKvType::Q8_0)
                ? (size_t)cfg_.dsa_head_dim
                : ((size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
            const size_t idx_sc_b  = (mdc.idx_kv_type == NcIdxKvType::Q8_0 && mdc.idx_k_scale != nullptr)
                ? ((size_t)(cfg_.dsa_head_dim / 32) * sizeof(__half)) : 0u;
            cp.mtp_ring_rows = rows;
            cp.mtp_ring_k.resize((size_t)rows * kv_row_b);
            cp.mtp_ring_v.resize((size_t)rows * kv_row_b);
            cp.mtp_ring_ik.resize((size_t)rows * idx_row_b);
            NC_CUDA_CHECK(cudaMemcpyAsync(cp.mtp_ring_k.data(),  mdc.k_cache,     cp.mtp_ring_k.size(),  cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(cp.mtp_ring_v.data(),  mdc.v_cache,     cp.mtp_ring_v.size(),  cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(cp.mtp_ring_ik.data(), mdc.idx_k_cache, cp.mtp_ring_ik.size(), cudaMemcpyDeviceToHost, gl.stream));
            if (idx_sc_b > 0) {
                cp.mtp_ring_isc.resize((size_t)rows * idx_sc_b);
                NC_CUDA_CHECK(cudaMemcpyAsync(cp.mtp_ring_isc.data(), mdc.idx_k_scale, cp.mtp_ring_isc.size(), cudaMemcpyDeviceToHost, gl.stream));
            }
        }
    }

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : cps) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    const size_t max_cps = std::max<size_t>(4u, Impl::kMaxCheckpoints / (size_t)std::max(1, opts_.parallel_slots));
    while (cps.size() >= max_cps) {
        cps.erase(cps.begin());
    }
    cps.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    return reuse_prefix_slot(0, token_ids, prompt_len, err);
}

int NcEngine::reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err) {
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "reuse_prefix_slot: invalid slot " + std::to_string(slot);
        return -1;
    }
    if (!token_ids || prompt_len <= 1) {
        reset_slot(slot);
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits
    const int cur_p = slot_pos(slot);
    auto& act_toks = slot_active_tokens_[(size_t)slot];
    const auto& pkv = impl_->prefix_kv_of(slot);
    const auto& cps = impl_->checkpoints_of(slot);
    const bool use_mtp = impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || slot == impl_->mtp.owner_slot);
    const int cur_mpos = impl_->mtp.pos_of(slot);
    const bool use_mtp_ring = use_mtp && (impl_->mtp.cache_of(slot).ring_window > 0);

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback).
    // If slot has mtp_pos < 0 (desynced by prior batch/clone), trunk KV is STILL valid and reusable
    // (mtp_pos remains -1 sticky so MTP never runs on desynced state).
    if (cur_p > 0 && cur_p <= max_match &&
        (int)act_toks.size() == cur_p &&
        (int)pkv.kv_tokens.size() >= cur_p &&
        (!use_mtp || cur_mpos < 0 || use_mtp_ring || cur_mpos <= (int)pkv.mtp_kv_tokens.size())) {
        bool match = true;
        for (int i = 0; i < cur_p; ++i) {
            if (act_toks[(size_t)i] < 0 ||
                act_toks[(size_t)i] != token_ids[i] ||
                pkv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_p;
    }

    // Search saved checkpoints for longest trunk-valid prefix <= max_match (preferring MTP-valid at equal pos).
    int best_idx = -1;
    int best_pos = 0;
    bool best_has_valid_mtp = false;
    for (size_t idx = 0; idx < cps.size(); ++idx) {
        const auto& cp = cps[idx];
        if (cp.pos > max_match || !pkv.checkpoint_valid(cp, false)) continue;
        bool match = true;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
        }
        if (!match) continue;
        const bool has_mtp = use_mtp && pkv.checkpoint_valid(cp, true);
        if (cp.pos > best_pos || (cp.pos == best_pos && has_mtp && !best_has_valid_mtp)) {
            best_idx = (int)idx;
            best_pos = cp.pos;
            best_has_valid_mtp = has_mtp;
        }
    }
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &cps[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_slot(slot);
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_slot(slot);
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_state_of(slot, bw.spec.gdp_idx);
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    {
        auto& gl = impl_->gpus.back();
        if (!best->saved_last_h.empty()) {
            if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(impl_->saved_last_h_of(gl, slot, cfg_.dim), best->saved_last_h.data(),
                                          (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;
        }
        if (use_mtp_ring && best_has_valid_mtp && best->mtp_ring_rows > 0) {
            const auto& mdc = impl_->mtp.cache_of(slot);
            if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(mdc.k_cache,     best->mtp_ring_k.data(),  best->mtp_ring_k.size(),  cudaMemcpyHostToDevice, gl.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(mdc.v_cache,     best->mtp_ring_v.data(),  best->mtp_ring_v.size(),  cudaMemcpyHostToDevice, gl.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(mdc.idx_k_cache, best->mtp_ring_ik.data(), best->mtp_ring_ik.size(), cudaMemcpyHostToDevice, gl.stream))) return -1;
            if (!best->mtp_ring_isc.empty() && mdc.idx_k_scale != nullptr) {
                if (!cuda_chk(cudaMemcpyAsync(mdc.idx_k_scale, best->mtp_ring_isc.data(), best->mtp_ring_isc.size(), cudaMemcpyHostToDevice, gl.stream))) return -1;
            }
        }
    }

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    slot_pos_[(size_t)slot] = best->pos;
    act_toks = best->tokens;
    if (slot == 0) cur_pos_ = best->pos;
    if (use_mtp) {
        impl_->mtp.set_pos_of(slot, best_has_valid_mtp ? best->mtp_pos : -1);
        impl_->reset_mtp_controller(opts_.mtp_depth);
    }
    impl_->reset_suffix_slot(slot);
    return best->pos;
}

int NcEngine::find_best_slot_prefix_match(const int* token_ids, int prompt_len, int exclude_slot, int& out_src_slot) const {
    out_src_slot = -1;
    if (!token_ids || prompt_len <= 1) return 0;
    const int max_match = prompt_len - 1;
    int best_len = 0;
    for (int s = 0; s < opts_.parallel_slots; ++s) {
        if (s == exclude_slot) continue;
        const int sp = slot_pos(s);
        const auto& at = slot_active_tokens_[(size_t)s];
        const auto& pkv = impl_->prefix_kv_of(s);
        // Check live state exact prefix match
        if (sp > best_len && sp <= max_match && (int)at.size() == sp && (int)pkv.kv_tokens.size() >= sp) {
            bool match = true;
            for (int i = 0; i < sp; ++i) {
                if (at[(size_t)i] < 0 || at[(size_t)i] != token_ids[i] || pkv.kv_tokens[(size_t)i] != token_ids[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                best_len = sp;
                out_src_slot = s;
            }
        }
        // Check saved checkpoints on slot s
        const auto& cps = impl_->checkpoints_of(s);
        const int cidx = pkv.find_best_checkpoint_idx(token_ids, max_match, false, cps);
        if (cidx >= 0 && cps[(size_t)cidx].pos > best_len) {
            best_len = cps[(size_t)cidx].pos;
            out_src_slot = s;
        }
    }
    return best_len;
}

int NcEngine::find_best_free_slot_prefix_match(const int* token_ids, int prompt_len,
                                               const bool* slot_busy, int& out_slot,
                                               bool* out_exact_live) const {
    out_slot = -1;
    if (out_exact_live) *out_exact_live = false;
    if (!token_ids || prompt_len <= 1) return 0;
    const int max_match = prompt_len - 1;
    int best_len = 0;
    bool best_exact = false;
    for (int s = 0; s < opts_.parallel_slots; ++s) {
        if (slot_busy && slot_busy[s]) continue;
        const int sp = slot_pos(s);
        const auto& at = slot_active_tokens_[(size_t)s];
        const auto& pkv = impl_->prefix_kv_of(s);
        const bool use_mtp = impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || s == impl_->mtp.owner_slot);
        const int cur_mpos = impl_->mtp.pos_of(s);
        const bool use_mtp_ring = use_mtp && (impl_->mtp.cache_of(s).ring_window > 0);
        if (sp > 0 && sp <= max_match && (int)at.size() == sp && (int)pkv.kv_tokens.size() >= sp &&
            (!use_mtp || cur_mpos < 0 || use_mtp_ring || cur_mpos <= (int)pkv.mtp_kv_tokens.size())) {
            bool match = true;
            for (int i = 0; i < sp; ++i) {
                if (at[(size_t)i] < 0 || at[(size_t)i] != token_ids[i] || pkv.kv_tokens[(size_t)i] != token_ids[i]) {
                    match = false;
                    break;
                }
            }
            if (match && (sp > best_len || (sp == best_len && !best_exact))) {
                best_len = sp;
                out_slot = s;
                best_exact = true;
            }
        }
        const auto& cps = impl_->checkpoints_of(s);
        const int cidx = pkv.find_best_checkpoint_idx(token_ids, max_match, false, cps);
        if (cidx >= 0) {
            const int cpos = cps[(size_t)cidx].pos;
            const bool is_live = (cpos == sp);
            if (cpos > best_len || (cpos == best_len && is_live && !best_exact)) {
                best_len = cpos;
                out_slot = s;
                best_exact = is_live;
            }
        }
    }
    if (out_exact_live) *out_exact_live = best_exact;
    return best_len;
}

bool NcEngine::mtp_loaded() const {
    return impl_ && impl_->mtp.loaded;
}

int NcEngine::mtp_owner_slot() const {
    return (impl_ && impl_->mtp.loaded) ? impl_->mtp.owner_slot : -1;
}

bool NcEngine::mtp_valid_for_slot(int slot) const {
    if (!impl_ || !impl_->mtp.loaded || slot < 0 || slot >= opts_.parallel_slots) return false;
    return impl_->mtp.pos_of(slot) >= 0;
}

bool NcEngine::mtp_valid_for_slot0() const {
    return mtp_valid_for_slot(0);
}

bool NcEngine::claim_mtp_for_slot(int slot) {
    if (!impl_ || !impl_->mtp.loaded || slot < 0 || slot >= opts_.parallel_slots) return false;
    if (impl_->mtp.has_per_slot_cache()) {
        impl_->mtp.owner_slot = slot;
        if (impl_->mtp.pos_of(slot) >= 0) return true; // per-slot 4K ring already warm!
        impl_->mtp.set_pos_of(slot, 0);
        impl_->prefix_kv_of(slot).on_mtp_ring_invalidate(impl_->checkpoints_of(slot));
        impl_->reset_mtp_controller(opts_.mtp_depth);
        return true;
    }
    if (impl_->mtp.owner_slot == slot && impl_->mtp.pos >= 0) return true; // already hot on this slot
    const int prev_owner = impl_->mtp.owner_slot;
    if (prev_owner >= 0 && prev_owner < opts_.parallel_slots) {
        impl_->prefix_kv_of(prev_owner).on_mtp_ring_invalidate(impl_->checkpoints_of(prev_owner));
    }
    impl_->mtp.owner_slot = slot;
    // DSA is 100% NoPE: starting at pos=0 gives a clean local KV ring with zero cross-slot pollution
    // and zero re-prefill cost; MTP's eh_proj receives the full 40-layer trunk hidden state saved_last_h[slot].
    impl_->mtp.pos = 0;
    impl_->prefix_kv_of(slot).on_mtp_ring_invalidate(impl_->checkpoints_of(slot));
    impl_->reset_mtp_controller(opts_.mtp_depth);
    return true;
}

void NcEngine::set_defer_prefill_release(bool defer) {
    if (!impl_) return;
    impl_->defer_prefill_release = defer;
}

void NcEngine::release_prefill_scratch_now() {
    if (!impl_) return;
    impl_->defer_prefill_release = false;
    impl_->arena_release_prefill_scratch(cfg_, /*force_refill=*/true);
}

bool NcEngine::clone_slot_prefix(int dst_slot, int src_slot, int prefix_len, std::string& err) {
    if (dst_slot < 0 || dst_slot >= opts_.parallel_slots ||
        src_slot < 0 || src_slot >= opts_.parallel_slots ||
        dst_slot == src_slot) {
        err = "clone_slot_prefix: invalid slot pair";
        return false;
    }
    if (prefix_len <= 0 || prefix_len > opts_.max_ctx) {
        err = "clone_slot_prefix: invalid prefix_len " + std::to_string(prefix_len);
        return false;
    }
    const auto& src_pkv = impl_->prefix_kv_of(src_slot);
    if ((int)src_pkv.kv_tokens.size() < prefix_len) {
        err = "clone_slot_prefix: source DSA KV shorter than prefix_len";
        return false;
    }

    const int src_p = slot_pos(src_slot);
    const auto& src_at = slot_active_tokens_[(size_t)src_slot];
    bool use_live = (src_p == prefix_len && (int)src_at.size() == prefix_len);
    if (use_live) {
        for (int i = 0; i < prefix_len; ++i) {
            if (src_at[(size_t)i] < 0 || src_pkv.kv_tokens[(size_t)i] != src_at[(size_t)i]) {
                use_live = false;
                break;
            }
        }
    }
    const Impl::PrefixCheckpoint* src_cp = nullptr;
    if (!use_live) {
        for (const auto& cp : impl_->checkpoints_of(src_slot)) {
            if (cp.pos == prefix_len && src_pkv.checkpoint_valid(cp, false)) {
                src_cp = &cp;
                break;
            }
        }
        if (!src_cp) {
            err = "clone_slot_prefix: no live state or checkpoint at prefix_len=" + std::to_string(prefix_len);
            return false;
        }
    }

    if (!impl_->ensure_kv_mapped(prefix_len, cfg_, opts_, stats_, err)) return false;
    if (!impl_->arena_ensure_kv_pages(dst_slot, prefix_len, cfg_, err)) return false;

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? (size_t)cfg_.dsa_head_dim
        : ((size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
    const size_t idx_sc_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? ((size_t)(cfg_.dsa_head_dim / 32) * sizeof(__half)) : 0u;

    // Failure-atomic RAII guard: any mid-clone CUDA error destructively wipes dst_slot checkpoints & KV tracker.
    struct CloneFailGuard {
        NcEngine* eng;
        int dst;
        bool armed = true;
        ~CloneFailGuard() { if (armed) eng->invalidate_slot(dst); }
    } clone_guard{this, dst_slot, true};

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& dst_gs = impl_->gdp_state_of(dst_slot, bw.spec.gdp_idx);
            if (use_live) {
                const auto& src_gs = impl_->gdp_state_of(src_slot, bw.spec.gdp_idx);
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.q_conv, src_gs.q_conv, q_bytes, cudaMemcpyDeviceToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.k_conv, src_gs.k_conv, k_bytes, cudaMemcpyDeviceToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.v_conv, src_gs.v_conv, v_bytes, cudaMemcpyDeviceToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.ssm,    src_gs.ssm,    s_bytes, cudaMemcpyDeviceToDevice, g.stream));
            } else {
                const auto& snap = src_cp->gdp[(size_t)bw.spec.gdp_idx];
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream));
            }
        } else {
            const auto& src_dc = impl_->dsa_cache_of(src_slot, bw.spec.dsa_idx);
            auto& dst_dc = impl_->dsa_cache_of(dst_slot, bw.spec.dsa_idx);
            if (src_dc.paged && dst_dc.paged) {
                const int n_pages = (prefix_len + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS;
                auto copy_page_field = [&](int p, size_t f_off, size_t nbytes) -> bool {
                    if (nbytes == 0) return true;
                    const bool s_host = (src_dc.page_vram_bundle[(size_t)p] < 0);
                    const bool d_host = (dst_dc.page_vram_bundle[(size_t)p] < 0);
                    if (s_host && d_host) {
                        cudaStreamSynchronize(g.stream);
                        std::memcpy(dst_dc.h_page_host_ptrs[(size_t)p] + f_off,
                                    src_dc.h_page_host_ptrs[(size_t)p] + f_off, nbytes);
                        return true;
                    }
                    const void* sp = s_host ? (const void*)(src_dc.h_page_host_ptrs[(size_t)p] + f_off)
                                            : (const void*)(src_dc.h_page_ptrs[(size_t)p] + f_off);
                    void* dp = d_host ? (void*)(dst_dc.h_page_host_ptrs[(size_t)p] + f_off)
                                      : (void*)(dst_dc.h_page_ptrs[(size_t)p] + f_off);
                    const auto kind = (!s_host && !d_host) ? cudaMemcpyDeviceToDevice
                                      : (s_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
                    if (cudaMemcpyAsync(dp, sp, nbytes, kind, g.stream) != cudaSuccess) return false;
                    return true;
                };
                for (int p = 0; p < n_pages; ++p) {
                    const int rows = std::min(NcDsaPageLayout::PAGE_TOKS, prefix_len - p * NcDsaPageLayout::PAGE_TOKS);
                    if (!copy_page_field(p, 0,              (size_t)rows * kv_row_b) ||
                        !copy_page_field(p, src_dc.off_v,   (size_t)rows * kv_row_b) ||
                        !copy_page_field(p, src_dc.off_ik,  (size_t)rows * idx_row_b) ||
                        !copy_page_field(p, src_dc.off_isc, (size_t)rows * idx_sc_row_b)) {
                        err = "clone_slot_prefix: paged DSA KV copy failed";
                        return false;
                    }
                }
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_dc.k_cache,     src_dc.k_cache,     (size_t)prefix_len * kv_row_b,  cudaMemcpyDeviceToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_dc.v_cache,     src_dc.v_cache,     (size_t)prefix_len * kv_row_b,  cudaMemcpyDeviceToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_dc.idx_k_cache, src_dc.idx_k_cache, (size_t)prefix_len * idx_row_b, cudaMemcpyDeviceToDevice, g.stream));
                if (idx_sc_row_b > 0 && dst_dc.idx_k_scale && src_dc.idx_k_scale) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_dc.idx_k_scale, src_dc.idx_k_scale, (size_t)prefix_len * idx_sc_row_b, cudaMemcpyDeviceToDevice, g.stream));
                }
            }
        }
    }

    int cloned_mtp_pos = -1;
    {
        auto& gl = impl_->gpus.back();
        if (use_live) {
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(impl_->saved_last_h_of(gl, dst_slot, cfg_.dim),
                                          impl_->saved_last_h_of(gl, src_slot, cfg_.dim),
                                          (size_t)cfg_.dim * 2, cudaMemcpyDeviceToDevice, gl.stream));
        } else if (src_cp && !src_cp->saved_last_h.empty()) {
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(impl_->saved_last_h_of(gl, dst_slot, cfg_.dim),
                                          src_cp->saved_last_h.data(),
                                          (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream));
        }
        // Phase 12C: clone the tiny (~2.7 MiB) per-slot 4K MTP KV ring when source has valid MTP state
        // so cloned multi-agent slots start with warm MTP caches immediately (0.003 ms D2D)!
        if (impl_->mtp.loaded && impl_->mtp.has_per_slot_cache()) {
            auto& dst_mc = impl_->mtp.cache_of(dst_slot);
            const size_t mkv_row_b  = nc_kv_row_bytes(cfg_.head_dim, dst_mc.kv_type);
            const size_t midx_row_b = (dst_mc.idx_kv_type == NcIdxKvType::Q8_0)
                ? (size_t)cfg_.dsa_head_dim
                : ((size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
            const size_t midx_sc_b  = (dst_mc.idx_kv_type == NcIdxKvType::Q8_0 && dst_mc.idx_k_scale != nullptr)
                ? ((size_t)(cfg_.dsa_head_dim / 32) * sizeof(__half)) : 0u;
            if (use_live && impl_->mtp.pos_of(src_slot) >= 0) {
                const int src_mp = impl_->mtp.pos_of(src_slot);
                const auto& src_mc = impl_->mtp.cache_of(src_slot);
                const int rows = (dst_mc.ring_window > 0) ? std::min(src_mp, dst_mc.ring_window) : src_mp;
                if (rows > 0) {
                    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.k_cache,     src_mc.k_cache,     (size_t)rows * mkv_row_b,  cudaMemcpyDeviceToDevice, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.v_cache,     src_mc.v_cache,     (size_t)rows * mkv_row_b,  cudaMemcpyDeviceToDevice, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.idx_k_cache, src_mc.idx_k_cache, (size_t)rows * midx_row_b, cudaMemcpyDeviceToDevice, gl.stream));
                    if (midx_sc_b > 0 && src_mc.idx_k_scale != nullptr) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.idx_k_scale, src_mc.idx_k_scale, (size_t)rows * midx_sc_b, cudaMemcpyDeviceToDevice, gl.stream));
                    }
                }
                cloned_mtp_pos = src_mp;
            } else if (src_cp && src_cp->mtp_pos >= 0 && (src_cp->mtp_pos == 0 || src_cp->mtp_ring_rows > 0)) {
                if (src_cp->mtp_ring_rows > 0) {
                    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.k_cache,     src_cp->mtp_ring_k.data(),  src_cp->mtp_ring_k.size(),  cudaMemcpyHostToDevice, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.v_cache,     src_cp->mtp_ring_v.data(),  src_cp->mtp_ring_v.size(),  cudaMemcpyHostToDevice, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.idx_k_cache, src_cp->mtp_ring_ik.data(), src_cp->mtp_ring_ik.size(), cudaMemcpyHostToDevice, gl.stream));
                    if (midx_sc_b > 0 && !src_cp->mtp_ring_isc.empty()) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(dst_mc.idx_k_scale, src_cp->mtp_ring_isc.data(), src_cp->mtp_ring_isc.size(), cudaMemcpyHostToDevice, gl.stream));
                    }
                }
                cloned_mtp_pos = src_cp->mtp_pos;
            }
        }
    }

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    clone_guard.armed = false;

    const std::vector<int>& copied_toks = use_live ? src_at : src_cp->tokens;
    slot_pos_[(size_t)dst_slot] = prefix_len;
    slot_active_tokens_[(size_t)dst_slot] = copied_toks;
    impl_->prefix_kv_of(dst_slot).on_trunk_write(0, copied_toks.data(), prefix_len, impl_->checkpoints_of(dst_slot));
    if (dst_slot == 0) cur_pos_ = prefix_len;
    if (impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || dst_slot == impl_->mtp.owner_slot)) {
        impl_->mtp.set_pos_of(dst_slot, cloned_mtp_pos);
        if (cloned_mtp_pos >= 0 && impl_->mtp.cache_of(dst_slot).ring_window > 0) {
            impl_->prefix_kv_of(dst_slot).on_mtp_ring_invalidate(impl_->checkpoints_of(dst_slot));
        }
    }
    impl_->reset_suffix_slot(dst_slot);
    return true;
}

namespace {
struct NcSnapHeader {
    char     magic[8];          // "NCSNAP03"
    uint32_t version;           // 3
    uint32_t num_gdp_layers;
    uint32_t num_dsa_layers;
    uint32_t dim;
    uint32_t head_dim;
    uint32_t dsa_head_dim;
    uint32_t gdp_q_dim;
    uint32_t gdp_k_dim;
    uint32_t gdp_v_dim;
    uint32_t gdp_n_v_heads;
    uint32_t gdp_v_head_dim;
    uint32_t gdp_qk_head_dim;
    uint32_t kv_type;
    uint32_t idx_kv_type;
    int32_t  pos;
    int32_t  mtp_pos;
    uint32_t has_mtp_state;
    uint32_t n_active_tokens;
    uint64_t model_fingerprint;
    uint64_t payload_bytes;
    uint64_t payload_fnv64;     // 64-bit word-wise streaming integrity hash
};
static_assert(sizeof(NcSnapHeader) == 104, "NcSnapHeader binary layout mismatch");
static_assert(offsetof(NcSnapHeader, n_active_tokens) == 76, "NcSnapHeader::n_active_tokens offset mismatch");
static_assert(offsetof(NcSnapHeader, model_fingerprint) == 80, "NcSnapHeader::model_fingerprint offset mismatch");

// Chunk-boundary-invariant XXH64-style 64-bit streaming checksum (~10 GB/s, strict-aliasing safe).
// update(A); update(B); finish() is bit-identical to update(A || B); finish() for all chunk splits.
struct NcStreamHash64 {
    static constexpr uint64_t kP1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t kP2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t kP3 = 0x165667B19E3779F9ULL;
    static constexpr uint64_t kP4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t kP5 = 0x27D4EB2F165667C5ULL;
    static inline uint64_t rotl64(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }
    static inline uint64_t round64(uint64_t acc, uint64_t inp) noexcept {
        acc += inp * kP2;
        return rotl64(acc, 31) * kP1;
    }
    static inline uint64_t merge_round(uint64_t acc, uint64_t val) noexcept {
        acc ^= round64(0, val);
        return acc * kP1 + kP4;
    }

    uint64_t v1 = kP1 + kP2;
    uint64_t v2 = kP2;
    uint64_t v3 = 0;
    uint64_t v4 = 0ULL - kP1;
    uint64_t total = 0;
    uint8_t  buf[32] = {};
    size_t   buf_len = 0;

    void process_stripe(const uint8_t* p) noexcept {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + 0,  8);
        std::memcpy(&w1, p + 8,  8);
        std::memcpy(&w2, p + 16, 8);
        std::memcpy(&w3, p + 24, 8);
        v1 = round64(v1, w0);
        v2 = round64(v2, w1);
        v3 = round64(v3, w2);
        v4 = round64(v4, w3);
    }

    void update(const void* data, size_t n) noexcept {
        if (n == 0) return;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total += (uint64_t)n;
        if (buf_len > 0) {
            const size_t fill = std::min(32u - buf_len, n);
            std::memcpy(buf + buf_len, p, fill);
            buf_len += fill;
            p += fill;
            n -= fill;
            if (buf_len == 32u) {
                process_stripe(buf);
                buf_len = 0;
            }
        }
        while (n >= 32u) {
            process_stripe(p);
            p += 32u;
            n -= 32u;
        }
        if (n > 0) {
            std::memcpy(buf, p, n);
            buf_len = n;
        }
    }

    uint64_t finish() const noexcept {
        uint64_t h = 0;
        if (total >= 32u) {
            h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
            h = merge_round(h, v1);
            h = merge_round(h, v2);
            h = merge_round(h, v3);
            h = merge_round(h, v4);
        } else {
            h = kP5;
        }
        h += total;
        size_t i = 0;
        for (; i + 8u <= buf_len; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, buf + i, 8);
            h ^= round64(0, w);
            h = rotl64(h, 27) * kP1 + kP4;
        }
        for (; i < buf_len; ++i) {
            h ^= (uint64_t)buf[i] * kP5;
            h = rotl64(h, 11) * kP1;
        }
        h ^= h >> 33;
        h *= kP2;
        h ^= h >> 29;
        h *= kP3;
        h ^= h >> 32;
        return h;
    }
};
} // namespace

bool NcEngine::save_state_snapshot(int slot, const std::string& path, std::string& err) {
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "save_state_snapshot: invalid slot " + std::to_string(slot);
        return false;
    }
    const int pos = slot_pos(slot);
    if (pos <= 0) {
        err = "save_state_snapshot: slot " + std::to_string(slot) + " is empty (pos=0)";
        return false;
    }
    const auto& act_toks = slot_active_tokens_[(size_t)slot];
    if ((int)act_toks.size() != pos) {
        err = "save_state_snapshot: active token count mismatch (" +
              std::to_string(act_toks.size()) + " vs pos=" + std::to_string(pos) + ")";
        return false;
    }

    const std::string tmp_path = path + ".tmp";
    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "save_state_snapshot: cannot open '" + tmp_path + "' for writing";
        return false;
    }

    const auto& mdc_save = impl_->mtp.cache_of(slot);
    const int cur_mpos_save = impl_->mtp.pos_of(slot);
    const int mtp_cap_lim = (mdc_save.ring_window > 0) ? mdc_save.ring_window : mdc_save.max_tokens;
    const bool save_mtp = (impl_->mtp.loaded && cur_mpos_save > 0 && cur_mpos_save <= mtp_cap_lim);

    NcSnapHeader hdr{};
    std::memcpy(hdr.magic, "NCSNAP03", 8);
    hdr.version           = 3;
    hdr.num_gdp_layers    = (uint32_t)cfg_.num_gdp_layers;
    hdr.num_dsa_layers    = (uint32_t)cfg_.num_dsa_layers;
    hdr.dim               = (uint32_t)cfg_.dim;
    hdr.head_dim          = (uint32_t)cfg_.head_dim;
    hdr.dsa_head_dim      = (uint32_t)cfg_.dsa_head_dim;
    hdr.gdp_q_dim         = (uint32_t)cfg_.gdp_q_dim();
    hdr.gdp_k_dim         = (uint32_t)cfg_.gdp_k_dim();
    hdr.gdp_v_dim         = (uint32_t)cfg_.gdp_v_dim();
    hdr.gdp_n_v_heads     = (uint32_t)cfg_.gdp_n_v_heads;
    hdr.gdp_v_head_dim    = (uint32_t)cfg_.gdp_v_head_dim;
    hdr.gdp_qk_head_dim   = (uint32_t)cfg_.gdp_qk_head_dim;
    hdr.kv_type           = (uint32_t)opts_.kv_type;
    hdr.idx_kv_type       = (uint32_t)opts_.idx_kv_type;
    hdr.pos               = (int32_t)pos;
    hdr.mtp_pos           = save_mtp ? (int32_t)cur_mpos_save : 0;
    hdr.has_mtp_state     = save_mtp ? 1u : 0u;
    hdr.n_active_tokens   = (uint32_t)act_toks.size();
    hdr.model_fingerprint = impl_->model_fingerprint;
    hdr.payload_bytes     = 0;
    hdr.payload_fnv64     = 0;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!ofs) { ofs.close(); cleanup_tmp(); err = "save_state_snapshot: header write failed"; return false; }

    NcStreamHash64 shash;
    uint64_t written = 0;
    auto write_host = [&](const void* data, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        ofs.write(reinterpret_cast<const char*>(data), (std::streamsize)nbytes);
        if (!ofs) { err = "save_state_snapshot: file write failed"; return false; }
        shash.update(data, nbytes);
        written += (uint64_t)nbytes;
        return true;
    };

    {
        std::vector<int32_t> t32(act_toks.begin(), act_toks.end());
        if (!write_host(t32.data(), t32.size() * sizeof(int32_t))) { ofs.close(); cleanup_tmp(); return false; }
    }

    // Saved last hidden state (valid for all slots)
    std::vector<uint16_t> h_last((size_t)cfg_.dim, 0);
    {
        auto& gl = impl_->gpus.back();
        if (cudaSetDevice(gl.dev_id) != cudaSuccess ||
            cudaStreamSynchronize(gl.stream) != cudaSuccess ||
            cudaMemcpy(h_last.data(), impl_->saved_last_h_of(gl, slot, cfg_.dim), (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            ofs.close(); cleanup_tmp(); err = "save_state_snapshot: CUDA copy failed for saved_last_h"; return false;
        }
    }
    if (!write_host(h_last.data(), (size_t)cfg_.dim * 2)) { ofs.close(); cleanup_tmp(); return false; }

    constexpr size_t kChunkBytes = 16ULL << 20;
    std::vector<uint8_t> buf(kChunkBytes);
    auto write_dev_bytes = [&](int dev_id, cudaStream_t stream, const void* d_ptr, size_t nbytes) -> bool {
        if (cudaSetDevice(dev_id) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "save_state_snapshot: CUDA sync failed"; return false;
        }
        const uint8_t* p = static_cast<const uint8_t*>(d_ptr);
        size_t off = 0;
        while (off < nbytes) {
            const size_t take = std::min(kChunkBytes, nbytes - off);
            if (cudaMemcpy(buf.data(), p + off, take, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "save_state_snapshot: CUDA D2H failed"; return false;
            }
            if (!write_host(buf.data(), take)) return false;
            off += take;
        }
        return true;
    };

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& gs = impl_->gdp_state_of(slot, bw.spec.gdp_idx);
        if (!write_dev_bytes(g.dev_id, g.stream, gs.q_conv, q_bytes) ||
            !write_dev_bytes(g.dev_id, g.stream, gs.k_conv, k_bytes) ||
            !write_dev_bytes(g.dev_id, g.stream, gs.v_conv, v_bytes) ||
            !write_dev_bytes(g.dev_id, g.stream, gs.ssm,    s_bytes)) { ofs.close(); cleanup_tmp(); return false; }
    }

    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? (size_t)cfg_.dsa_head_dim
        : ((size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
    const size_t idx_sc_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? ((size_t)(cfg_.dsa_head_dim / 32) * sizeof(__half)) : 0u;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer == MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& dc = impl_->dsa_cache_of(slot, bw.spec.dsa_idx);
        if (dc.paged) {
            auto write_paged_field = [&](size_t f_off, size_t row_b) -> bool {
                if (row_b == 0) return true;
                const int n_pages = (pos + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS;
                for (int p = 0; p < n_pages; ++p) {
                    const int rows = std::min(NcDsaPageLayout::PAGE_TOKS, pos - p * NcDsaPageLayout::PAGE_TOKS);
                    const size_t nb = (size_t)rows * row_b;
                    if (dc.page_vram_bundle[(size_t)p] < 0) {
                        if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
                            err = "save_state_snapshot: CUDA sync failed"; return false;
                        }
                        if (!write_host(dc.h_page_host_ptrs[(size_t)p] + f_off, nb)) return false;
                    } else {
                        if (!write_dev_bytes(g.dev_id, g.stream, dc.h_page_ptrs[(size_t)p] + f_off, nb)) return false;
                    }
                }
                return true;
            };
            if (!write_paged_field(0,          kv_row_b) ||
                !write_paged_field(dc.off_v,   kv_row_b) ||
                !write_paged_field(dc.off_ik,  idx_row_b) ||
                !write_paged_field(dc.off_isc, idx_sc_row_b)) { ofs.close(); cleanup_tmp(); return false; }
        } else {
            if (!write_dev_bytes(g.dev_id, g.stream, dc.k_cache,     (size_t)pos * kv_row_b) ||
                !write_dev_bytes(g.dev_id, g.stream, dc.v_cache,     (size_t)pos * kv_row_b) ||
                !write_dev_bytes(g.dev_id, g.stream, dc.idx_k_cache, (size_t)pos * idx_row_b)) { ofs.close(); cleanup_tmp(); return false; }
            if (idx_sc_row_b > 0 && dc.idx_k_scale) {
                if (!write_dev_bytes(g.dev_id, g.stream, dc.idx_k_scale, (size_t)pos * idx_sc_row_b)) { ofs.close(); cleanup_tmp(); return false; }
            }
        }
    }

    if (save_mtp) {
        auto& gl = impl_->gpus.back();
        const int mp = cur_mpos_save;
        const auto& mdc = mdc_save;
        if (!write_dev_bytes(gl.dev_id, gl.stream, mdc.k_cache,     (size_t)mp * kv_row_b) ||
            !write_dev_bytes(gl.dev_id, gl.stream, mdc.v_cache,     (size_t)mp * kv_row_b) ||
            !write_dev_bytes(gl.dev_id, gl.stream, mdc.idx_k_cache, (size_t)mp * idx_row_b)) { ofs.close(); cleanup_tmp(); return false; }
        if (idx_sc_row_b > 0 && mdc.idx_k_scale) {
            if (!write_dev_bytes(gl.dev_id, gl.stream, mdc.idx_k_scale, (size_t)mp * idx_sc_row_b)) { ofs.close(); cleanup_tmp(); return false; }
        }
        const auto& pkv_owner = impl_->prefix_kv_of(slot);
        std::vector<int32_t> mt32((size_t)mp, -1);
        const size_t copy_n = std::min<size_t>((size_t)mp, pkv_owner.mtp_kv_tokens.size());
        for (size_t i = 0; i < copy_n; ++i) mt32[i] = (int32_t)pkv_owner.mtp_kv_tokens[i];
        if (!write_host(mt32.data(), (size_t)mp * sizeof(int32_t))) { ofs.close(); cleanup_tmp(); return false; }
    }

    // Patch final header with exact payload size and 64-bit streaming checksum before atomic replace.
    hdr.payload_bytes = written;
    hdr.payload_fnv64 = shash.finish();
    ofs.seekp(0, std::ios::beg);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.flush();
    if (!ofs) { ofs.close(); cleanup_tmp(); err = "save_state_snapshot: final header flush failed"; return false; }
    ofs.close();

#ifdef _WIN32
    const std::wstring w_tmp = std::filesystem::path(tmp_path).wstring();
    const std::wstring w_dst = std::filesystem::path(path).wstring();
    // MOVEFILE_REPLACE_EXISTING (0x1) | MOVEFILE_WRITE_THROUGH (0x8): atomic replace without deleting dst first.
    if (!MoveFileExW(w_tmp.c_str(), w_dst.c_str(), 0x1u | 0x8u)) {
        err = "save_state_snapshot: atomic MoveFileExW replace failed";
        cleanup_tmp();
        return false;
    }
#else
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        err = "save_state_snapshot: atomic rename failed: " + ec.message();
        cleanup_tmp();
        return false;
    }
#endif
    return true;
}

bool NcEngine::load_state_snapshot(int slot, const std::string& path, std::string& err) {
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "load_state_snapshot: invalid slot " + std::to_string(slot);
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "load_state_snapshot: cannot open '" + path + "'";
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff file_sz_off = ifs.tellg();
    if (file_sz_off < (std::streamoff)sizeof(NcSnapHeader)) {
        err = "load_state_snapshot: file too small for header in '" + path + "'";
        return false;
    }
    const uint64_t file_sz = (uint64_t)file_sz_off;
    ifs.seekg(0, std::ios::beg);

    NcSnapHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "NCSNAP03", 8) != 0 || hdr.version != 3) {
        err = "load_state_snapshot: invalid/unsupported header magic (expected NCSNAP03 v3) in '" + path + "'";
        return false;
    }
    if ((int)hdr.num_gdp_layers != cfg_.num_gdp_layers ||
        (int)hdr.num_dsa_layers != cfg_.num_dsa_layers ||
        (int)hdr.dim != cfg_.dim ||
        (int)hdr.head_dim != cfg_.head_dim ||
        (int)hdr.dsa_head_dim != cfg_.dsa_head_dim ||
        (int)hdr.gdp_q_dim != cfg_.gdp_q_dim() ||
        (int)hdr.gdp_k_dim != cfg_.gdp_k_dim() ||
        (int)hdr.gdp_v_dim != cfg_.gdp_v_dim() ||
        (int)hdr.gdp_n_v_heads != cfg_.gdp_n_v_heads ||
        (int)hdr.gdp_v_head_dim != cfg_.gdp_v_head_dim ||
        (int)hdr.gdp_qk_head_dim != cfg_.gdp_qk_head_dim) {
        err = "load_state_snapshot: model architecture mismatch";
        return false;
    }
    if (hdr.model_fingerprint != impl_->model_fingerprint) {
        err = "load_state_snapshot: model/weights fingerprint mismatch (snapshot from a different checkpoint or quant)";
        return false;
    }
    if (hdr.kv_type != (uint32_t)opts_.kv_type || hdr.idx_kv_type != (uint32_t)opts_.idx_kv_type) {
        err = "load_state_snapshot: KV/idx_kv format mismatch (snapshot kv=" +
              std::string(nc_kv_type_name((NcKvType)hdr.kv_type)) + ", idx_kv=" +
              std::string(nc_idx_kv_type_name((NcIdxKvType)hdr.idx_kv_type)) + ")";
        return false;
    }
    if (hdr.pos <= 0 || hdr.pos > opts_.max_ctx) {
        err = "load_state_snapshot: snapshot pos=" + std::to_string(hdr.pos) +
              " out of range [1, " + std::to_string(opts_.max_ctx) + "]";
        return false;
    }
    if (hdr.n_active_tokens != (uint32_t)hdr.pos) {
        err = "load_state_snapshot: active token count (" + std::to_string(hdr.n_active_tokens) +
              ") != pos (" + std::to_string(hdr.pos) + ")";
        return false;
    }
    if (hdr.has_mtp_state != 0u && hdr.has_mtp_state != 1u) {
        err = "load_state_snapshot: invalid has_mtp_state flag";
        return false;
    }
    if (hdr.has_mtp_state == 1u) {
        if (hdr.mtp_pos <= 0 || hdr.mtp_pos > hdr.pos || hdr.mtp_pos > opts_.max_ctx) {
            err = "load_state_snapshot: invalid mtp_pos=" + std::to_string(hdr.mtp_pos) +
                  " (pos=" + std::to_string(hdr.pos) + ")";
            return false;
        }
    } else if (hdr.mtp_pos != 0) {
        err = "load_state_snapshot: nonzero mtp_pos when has_mtp_state=0";
        return false;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? (size_t)cfg_.dsa_head_dim
        : ((size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
    const size_t idx_sc_row_b = (opts_.idx_kv_type == NcIdxKvType::Q8_0)
        ? ((size_t)(cfg_.dsa_head_dim / 32) * sizeof(__half)) : 0u;

    uint64_t expected_payload = (uint64_t)hdr.n_active_tokens * sizeof(int32_t)
                              + (uint64_t)cfg_.dim * 2u
                              + (uint64_t)cfg_.num_gdp_layers * (uint64_t)(q_bytes + k_bytes + v_bytes + s_bytes)
                              + (uint64_t)cfg_.num_dsa_layers * (uint64_t)hdr.pos * (uint64_t)(2u * kv_row_b + idx_row_b + idx_sc_row_b);
    if (hdr.has_mtp_state == 1u) {
        expected_payload += (uint64_t)hdr.mtp_pos * (uint64_t)(2u * kv_row_b + idx_row_b + idx_sc_row_b + sizeof(int32_t));
    }
    if (hdr.payload_bytes != expected_payload || file_sz != sizeof(NcSnapHeader) + expected_payload) {
        err = "load_state_snapshot: file size / payload length mismatch (expected " +
              std::to_string(sizeof(NcSnapHeader) + expected_payload) + " bytes, got " + std::to_string(file_sz) + ")";
        return false;
    }

    // Pre-verify full 64-bit streaming checksum BEFORE mutating any live GPU or slot state!
    constexpr size_t kChunkBytes = 16ULL << 20;
    std::vector<uint8_t> buf(kChunkBytes);
    {
        NcStreamHash64 shash;
        uint64_t rem = expected_payload;
        while (rem > 0) {
            const size_t take = (size_t)std::min<uint64_t>((uint64_t)kChunkBytes, rem);
            ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)take);
            if (!ifs) {
                err = "load_state_snapshot: truncated payload during checksum verification";
                return false;
            }
            shash.update(buf.data(), take);
            rem -= (uint64_t)take;
        }
        if (shash.finish() != hdr.payload_fnv64) {
            err = "load_state_snapshot: payload checksum mismatch (corrupted snapshot file)";
            return false;
        }
    }

    // Checksum verified! Rewind past header, map KV, and stream into GPU with destructive rollback on any error.
    ifs.clear();
    ifs.seekg((std::streamoff)sizeof(NcSnapHeader), std::ios::beg);
    if (!ifs) { err = "load_state_snapshot: seek failed"; return false; }
    const int need_kv = std::max(hdr.pos, (hdr.has_mtp_state == 1u) ? hdr.mtp_pos : 0);
    if (!impl_->ensure_kv_mapped(need_kv, cfg_, opts_, stats_, err)) return false;
    if (!impl_->arena_ensure_kv_pages(slot, hdr.pos, cfg_, err)) return false;

    auto fail_and_reset = [&](const std::string& msg) -> bool {
        err = msg;
        // Destructive invalidation: wipe physical KV tracker & checkpoints so partially overwritten KV can NEVER be reused!
        invalidate_slot(slot);
        return false;
    };

    std::vector<int> act_toks((size_t)hdr.pos);
    {
        std::vector<int32_t> t32((size_t)hdr.pos);
        ifs.read(reinterpret_cast<char*>(t32.data()), (std::streamsize)(t32.size() * sizeof(int32_t)));
        if (!ifs) return fail_and_reset("load_state_snapshot: failed reading active_tokens");
        for (size_t i = 0; i < t32.size(); ++i) act_toks[i] = (int)t32[i];
    }

    std::vector<uint16_t> h_last((size_t)cfg_.dim, 0);
    ifs.read(reinterpret_cast<char*>(h_last.data()), (std::streamsize)((size_t)cfg_.dim * 2));
    if (!ifs) return fail_and_reset("load_state_snapshot: failed reading saved_last_h");
    {
        auto& gl = impl_->gpus.back();
        if (cudaSetDevice(gl.dev_id) != cudaSuccess ||
            cudaMemcpy(impl_->saved_last_h_of(gl, slot, cfg_.dim), h_last.data(), (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail_and_reset("load_state_snapshot: CUDA H2D failed for saved_last_h");
        }
    }

    auto read_dev_bytes = [&](int dev_id, cudaStream_t stream, void* d_ptr, size_t nbytes) -> bool {
        if (cudaSetDevice(dev_id) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "load_state_snapshot: CUDA sync failed"; return false;
        }
        uint8_t* p = static_cast<uint8_t*>(d_ptr);
        size_t off = 0;
        while (off < nbytes) {
            const size_t take = std::min(kChunkBytes, nbytes - off);
            ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)take);
            if (!ifs) { err = "load_state_snapshot: unexpected read error"; return false; }
            if (cudaMemcpy(p + off, buf.data(), take, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "load_state_snapshot: CUDA H2D failed"; return false;
            }
            off += take;
        }
        return true;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        auto& gs = impl_->gdp_state_of(slot, bw.spec.gdp_idx);
        if (!read_dev_bytes(g.dev_id, g.stream, gs.q_conv, q_bytes) ||
            !read_dev_bytes(g.dev_id, g.stream, gs.k_conv, k_bytes) ||
            !read_dev_bytes(g.dev_id, g.stream, gs.v_conv, v_bytes) ||
            !read_dev_bytes(g.dev_id, g.stream, gs.ssm,    s_bytes)) {
            return fail_and_reset(err);
        }
    }

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer == MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        auto& dc = impl_->dsa_cache_of(slot, bw.spec.dsa_idx);
        if (dc.paged) {
            auto read_paged_field = [&](size_t f_off, size_t row_b) -> bool {
                if (row_b == 0) return true;
                const int n_pages = (hdr.pos + NcDsaPageLayout::PAGE_TOKS - 1) / NcDsaPageLayout::PAGE_TOKS;
                for (int p = 0; p < n_pages; ++p) {
                    const int rows = std::min(NcDsaPageLayout::PAGE_TOKS, hdr.pos - p * NcDsaPageLayout::PAGE_TOKS);
                    const size_t nb = (size_t)rows * row_b;
                    if (dc.page_vram_bundle[(size_t)p] < 0) {
                        if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
                            err = "load_state_snapshot: CUDA sync failed"; return false;
                        }
                        ifs.read(reinterpret_cast<char*>(dc.h_page_host_ptrs[(size_t)p] + f_off), (std::streamsize)nb);
                        if (!ifs) { err = "load_state_snapshot: unexpected read error"; return false; }
                    } else {
                        if (!read_dev_bytes(g.dev_id, g.stream, dc.h_page_ptrs[(size_t)p] + f_off, nb)) return false;
                    }
                }
                return true;
            };
            if (!read_paged_field(0,          kv_row_b) ||
                !read_paged_field(dc.off_v,   kv_row_b) ||
                !read_paged_field(dc.off_ik,  idx_row_b) ||
                !read_paged_field(dc.off_isc, idx_sc_row_b)) {
                return fail_and_reset(err);
            }
        } else {
            if (!read_dev_bytes(g.dev_id, g.stream, dc.k_cache,     (size_t)hdr.pos * kv_row_b) ||
                !read_dev_bytes(g.dev_id, g.stream, dc.v_cache,     (size_t)hdr.pos * kv_row_b) ||
                !read_dev_bytes(g.dev_id, g.stream, dc.idx_k_cache, (size_t)hdr.pos * idx_row_b)) {
                return fail_and_reset(err);
            }
            if (idx_sc_row_b > 0 && dc.idx_k_scale) {
                if (!read_dev_bytes(g.dev_id, g.stream, dc.idx_k_scale, (size_t)hdr.pos * idx_sc_row_b)) {
                    return fail_and_reset(err);
                }
            }
        }
    }

    // Load optional MTP KV payload BEFORE committing any host slot metadata!
    int loaded_mtp_pos = -1;
    std::vector<int> loaded_mtp_toks;
    if (impl_->mtp.loaded && hdr.has_mtp_state == 1u) {
        auto& gl = impl_->gpus.back();
        auto& mdc = impl_->mtp.cache_of(slot);
        const int mtp_cap_lim = (mdc.ring_window > 0) ? mdc.ring_window : mdc.max_tokens;
        if (hdr.mtp_pos <= mtp_cap_lim) {
            if (!read_dev_bytes(gl.dev_id, gl.stream, mdc.k_cache,     (size_t)hdr.mtp_pos * kv_row_b) ||
                !read_dev_bytes(gl.dev_id, gl.stream, mdc.v_cache,     (size_t)hdr.mtp_pos * kv_row_b) ||
                !read_dev_bytes(gl.dev_id, gl.stream, mdc.idx_k_cache, (size_t)hdr.mtp_pos * idx_row_b)) {
                return fail_and_reset(err);
            }
            if (idx_sc_row_b > 0 && mdc.idx_k_scale) {
                if (!read_dev_bytes(gl.dev_id, gl.stream, mdc.idx_k_scale, (size_t)hdr.mtp_pos * idx_sc_row_b)) {
                    return fail_and_reset(err);
                }
            }
            std::vector<int32_t> mt32((size_t)hdr.mtp_pos);
            ifs.read(reinterpret_cast<char*>(mt32.data()), (std::streamsize)((size_t)hdr.mtp_pos * sizeof(int32_t)));
            if (!ifs) return fail_and_reset("load_state_snapshot: failed reading mtp tokens");
            loaded_mtp_pos = hdr.mtp_pos;
            loaded_mtp_toks.assign(mt32.begin(), mt32.end());
        } else {
            // Bounded MTP KV window smaller than snapshot mtp_pos: restore trunk bit-exact and mark MTP desynced.
            const uint64_t skip_b = (uint64_t)hdr.mtp_pos * (uint64_t)(2u * kv_row_b + idx_row_b + idx_sc_row_b + sizeof(int32_t));
            ifs.seekg((std::streamoff)skip_b, std::ios::cur);
            loaded_mtp_pos = -1;
        }
    }

    // Final GPU sync before committing host state atomically
    for (auto& g : impl_->gpus) {
        if (cudaSetDevice(g.dev_id) != cudaSuccess || cudaStreamSynchronize(g.stream) != cudaSuccess) {
            return fail_and_reset("load_state_snapshot: final CUDA sync failed");
        }
    }

    slot_pos_[(size_t)slot] = hdr.pos;
    slot_active_tokens_[(size_t)slot] = std::move(act_toks);
    impl_->checkpoints_of(slot).clear();
    impl_->prefix_kv_of(slot).clear();
    impl_->prefix_kv_of(slot).on_trunk_write(0, slot_active_tokens_[(size_t)slot].data(), hdr.pos, impl_->checkpoints_of(slot));

    if (slot == 0) cur_pos_ = hdr.pos;
    impl_->reset_suffix_slot(slot);
    if (impl_->mtp.loaded) {
        if (loaded_mtp_pos >= 0) {
            if (!impl_->mtp.has_per_slot_cache()) {
                const int prev_owner = impl_->mtp.owner_slot;
                if (prev_owner >= 0 && prev_owner != slot && prev_owner < opts_.parallel_slots) {
                    impl_->prefix_kv_of(prev_owner).mtp_kv_tokens.clear();
                }
                impl_->mtp.owner_slot = slot;
            }
            impl_->mtp.set_pos_of(slot, loaded_mtp_pos);
            impl_->prefix_kv_of(slot).mtp_kv_tokens = std::move(loaded_mtp_toks);
        } else if (impl_->mtp.has_per_slot_cache() || impl_->mtp.owner_slot == slot) {
            impl_->mtp.set_pos_of(slot, -1);
        }
    }
    return true;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err, true, 0);
}

bool NcEngine::forward_tokens_slot(int slot, const int* token_ids, int T,
                                   bool need_full_logits,
                                   std::vector<float>* out_last_logits,
                                   int* out_greedy_id,
                                   std::string& err) {
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "invalid slot index " + std::to_string(slot);
        return false;
    }
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err, true, slot);
}

namespace {
bool sample_from_cands_host(std::vector<std::pair<float, int>>& cands,
                            const NcSamplingParams& sp, uint64_t rng_seed, int* out_id) {
    NcSamplingDist d;
    nc_sampling_dist_from_cands(cands, sp, d);
    std::mt19937_64 rgen(rng_seed);
    *out_id = nc_sample_dist(d, rgen);
    return true;
}

static inline bool nc_gpu_filter_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("STRATA_NC_GPU_FILTER");
        return !v || !v[0] || v[0] != '0';
    }();
    return on;
}

// Build an exact NcSamplingDist from a device logit row using GPU filtering when safe,
// falling back seamlessly to full-vocab D2H + partial_sort on overflow or under-filled top_k.
bool build_device_sampling_dist(GpuCtx& gl, const float* d_logits_row, int V,
                                const NcSamplingParams& sp, NcSamplingDist& out_d,
                                NcStats& stats, std::string& err,
                                std::vector<float>* fallback_buf = nullptr) {
    if (sp.temp <= 0.0f) {
        nc_argmax_f32(d_logits_row, V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        out_d.ids.assign(1, gl.h_argmax_id[0]);
        out_d.w.assign(1, 1.0);
        out_d.total = 1.0;
        out_d.greedy = true;
        return true;
    }

    constexpr int MAX_CAND = GpuCtx::CAND_MAX;
    const bool have_min_p = (sp.min_p > 0.0f && sp.min_p < 1.0f);
    // When min_p is off but top_k > 0 fits in MAX_CAND, probe with conservative eff_min_p = 1e-5:
    // if at least top_k tokens survive without overflowing MAX_CAND, the global top_k is guaranteed exact!
    const bool probe_topk = (!have_min_p && sp.top_k > 0 && sp.top_k <= MAX_CAND);
    const bool use_gpu_flt = nc_gpu_filter_enabled() && (have_min_p || probe_topk);
    std::vector<std::pair<float, int>> cands;
    bool got_cands = false;
    if (use_gpu_flt) {
        stats.sample_filter_calls++;
        const float eff_min_p = have_min_p ? sp.min_p : 1e-5f;
        nc_filter_logits_f32(d_logits_row, V, sp.temp, eff_min_p, gl.d_argmax_val,
                             gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
        // Single pinned batch copy + 1 sync (saves 1 full WDDM round-trip vs 2-sync count-then-copy!)
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)MAX_CAND * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id,  gl.d_cand_id,  (size_t)MAX_CAND * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        const int32_t cnt = gl.h_cand_cnt[0];
        const bool cnt_ok = have_min_p ? (cnt > 0 && cnt <= MAX_CAND)
                                       : (cnt >= sp.top_k && cnt <= MAX_CAND);
        if (cnt_ok) {
            stats.sample_filter_cands_sum += (uint64_t)cnt;
            cands.reserve((size_t)cnt);
            for (int i = 0; i < cnt; ++i) cands.push_back({gl.h_cand_val[i], gl.h_cand_id[i]});
            got_cands = true;
        } else {
            stats.sample_filter_overflows++;
        }
    }
    if (got_cands) {
        nc_sampling_dist_from_cands(cands, sp, out_d);
        return true;
    }

    stats.sample_full_vocab_fallbacks++;
    std::vector<float> local_buf;
    std::vector<float>& logits = fallback_buf ? *fallback_buf : local_buf;
    logits.resize((size_t)V);
    NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), d_logits_row, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    nc_sampling_dist(logits.data(), V, sp, out_d);
    return true;
}

bool sample_device_logits_row(GpuCtx& gl, const float* d_logits_row, int V,
                              const NcSamplingParams& sp, uint64_t rng_seed,
                              int* out_id, NcStats& stats, std::string& err) {
    if (sp.temp <= 0.0f) {
        nc_argmax_f32(d_logits_row, V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = gl.h_argmax_id[0];
        return true;
    }
    if (sp.top_p >= 1.0f && sp.top_k <= 0) {
        nc_sample_gumbel_f32(d_logits_row, V, sp.temp, sp.min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = gl.h_argmax_id[0];
        return true;
    }

    NcSamplingDist d;
    if (!build_device_sampling_dist(gl, d_logits_row, V, sp, d, stats, err)) return false;
    std::mt19937_64 rgen(rng_seed);
    *out_id = nc_sample_dist(d, rgen);
    return true;
}
} // namespace

bool NcEngine::forward_batch_slots(const int* slot_ids, const int* token_ids, int B,
                                   int* out_greedy_ids, std::string& err) {
    return forward_batch_slots_impl(slot_ids, token_ids, B, nullptr, nullptr, nullptr, out_greedy_ids, err);
}

bool NcEngine::forward_batch_slots_sample(const int* slot_ids, const int* token_ids, int B,
                                          const NcSamplingParams* params, const uint64_t* seeds,
                                          int* out_ids, std::string& err) {
    return forward_batch_slots_impl(slot_ids, token_ids, B, params, seeds, nullptr, out_ids, err);
}

bool NcEngine::forward_batch_slots_logits(const int* slot_ids, const int* token_ids, int B,
                                          std::vector<std::vector<float>>* out_logits,
                                          int* out_greedy_ids, std::string& err) {
    return forward_batch_slots_impl(slot_ids, token_ids, B, nullptr, nullptr, out_logits, out_greedy_ids, err);
}

bool NcEngine::forward_batch_slots_impl(const int* slot_ids, const int* token_ids, int B,
                                        const NcSamplingParams* params, const uint64_t* seeds,
                                        std::vector<std::vector<float>>* out_logits,
                                        int* out_ids, std::string& err) {
    if (B <= 0) return true;
    if (B > 6) {
        err = "forward_batch_slots: B=" + std::to_string(B) + " exceeds max 6";
        return false;
    }
    if (B == 1) {
        bool ok1 = false;
        if (out_logits) {
            out_logits->resize(1);
            ok1 = forward_tokens_slot(slot_ids[0], token_ids, 1, true, &(*out_logits)[0], out_ids, err);
        } else if (params && params[0].temp > 0.0f) {
            ok1 = forward_and_sample_slot(slot_ids[0], token_ids, 1,
                                          params[0].temp, params[0].top_p, params[0].min_p, params[0].top_k,
                                          seeds ? seeds[0] : 42ULL, out_ids, err);
        } else {
            ok1 = forward_tokens_slot(slot_ids[0], token_ids, 1, false, nullptr, out_ids, err);
        }
        if (!ok1) invalidate_slot(slot_ids[0]);
        return ok1;
    }
    int positions[6] = {};
    int max_need_pos = 0;
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        if (s < 0 || s >= opts_.parallel_slots) {
            err = "forward_batch_slots: invalid slot " + std::to_string(s);
            return false;
        }
        for (int j = 0; j < b; ++j) {
            if (slot_ids[j] == s) {
                err = "forward_batch_slots: duplicate slot " + std::to_string(s);
                return false;
            }
        }
        const int p = (s == 0) ? cur_pos_ : slot_pos_[(size_t)s];
        if (p + 1 > opts_.max_ctx) {
            err = "forward_batch_slots: context overflow on slot " + std::to_string(s);
            return false;
        }
        positions[b] = p;
        if (p + 1 > max_need_pos) max_need_pos = p + 1;
    }
    if (!impl_->ensure_kv_mapped(max_need_pos, cfg_, opts_, stats_, err)) return false;
    for (int b = 0; b < B; ++b) {
        if (!impl_->arena_ensure_kv_pages(slot_ids[b], positions[b] + 1, cfg_, err)) return false;
    }
    if (!impl_->gpus.empty() && impl_->gpus[0].arena_active) {
        impl_->arena_ensure_decode_refilled(cfg_);
        impl_->arena_step_refill(impl_->gpus[0], cfg_.num_experts, nc_arena_refill_step(), false);
    }

    // Failure-atomic RAII guard: any early CUDA/sync/copy failure after this point destructively
    // invalidates all B participating slots (wiping stale checkpoints & KV trackers) before returning.
    struct BatchFailGuard {
        NcEngine* eng;
        const int* slots;
        int B;
        bool armed = true;
        ~BatchFailGuard() {
            if (armed) {
                for (int i = 0; i < B; ++i) eng->invalidate_slot(slots[i]);
            }
        }
    } batch_guard{this, slot_ids, B, true};

    const auto pf_wall0 = impl_->prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();

    impl_->sync_emb_stage();
    impl_->stage_token_embeddings(token_ids, B, H, cfg_.vocab_size, impl_->h_emb_stage);
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage, (size_t)B * H * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, g0.stream));
    impl_->record_emb_stage(0);
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, B, H, R, g0.stream);

    struct PendingWideWrite {
        bool active = false;
        const __nv_bfloat16* update = nullptr;
        const __nv_bfloat16* extra  = nullptr;
        const float* write_param = nullptr;
        const float* ret_param   = nullptr;
    } pw;
    const bool pb = cfg_.is_gguf;
    const bool dec_q8 = impl_->is_gguf;
    const bool fuse_wr = nc_fuse_wideres_enabled();
    const int pcap = nc_decode_promo_cap(B >= 2);
    impl_->decode_promos_this_step = 0;
    impl_->step_promo_cap = pcap;
    impl_->promo_layer_seen = 0;
    impl_->promo_layer_cursor = (impl_->promo_layer_cursor + pcap) % std::max(1, cfg_.num_moe_layers);
    const int bp_mode = nc_batch_promote_mode();
    const int batch_promo_thresh = (opts_.promote_thresh > 0 && bp_mode > 0)
        ? ((bp_mode == 1) ? (opts_.promote_thresh * B) : opts_.promote_thresh) : 0;

    struct MbGuard {
        NcEngine::Impl* p;
        ~MbGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
    } mb_guard{impl_.get()};
    const bool use_mb = impl_->can_use_decode_mailbox(cfg_, opts_, B, false);
    const uint32_t mb_seq = use_mb ? impl_->arm_decode_mailbox(cfg_, B, batch_promo_thresh) : 0u;
    int mb_moe_idx = 0;

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

        auto flush_pending_write = [&]() {
            if (!pw.active) return;
            const int sp_ww = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
            nc_wide_write(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                          cfg_.wide_max_forget, B, H, R, g.stream, pb);
            impl_->prof.end_gpu(sp_ww, g.stream);
            pw.active = false;
        };
        auto flush_or_fuse_read = [&](const float* read_param, const __nv_bfloat16* norm_w,
                                      __nv_bfloat16* out_buf, uint8_t* out_q8) {
            const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
            if (pw.active) {
                nc_wide_write_read_rmsnorm(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                           cfg_.wide_max_forget, read_param, norm_w, out_buf,
                                           B, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                pw.active = false;
            } else {
                nc_wide_read_rmsnorm(g.d_streams, read_param, norm_w, out_buf,
                                     B, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
            }
            impl_->prof.end_gpu(sp_wr, g.stream);
        };

        if (gi > 0) {
            auto& gprev = impl_->gpus[(size_t)(gi - 1)];
            size_t sbytes = (size_t)B * R * H * sizeof(float);
            if (impl_->p2p_pair[(size_t)gi]) {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            } else {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            }
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int blk = b0; blk < b1; ++blk) {
            auto& bw = impl_->blocks[(size_t)blk];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            if (spec.ffn == FfnKind::MOE) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
                if (use_mb) {
                    impl_->queue_moe_router_mailbox(g, bw.moe, cfg_, g.d_shortcut, B, sc_q8, mb_moe_idx, mb_seq);
                } else {
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, B, sc_q8);
                }
            }

            uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
            flush_or_fuse_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, cfg_, g.d_normed, g.d_mixer_out, slot_ids, B, attn_q8);
            } else {
                impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, cfg_, g.d_normed, g.d_mixer_out, slot_ids, positions, B, attn_q8);
            }

            pw = {true, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
            if (!fuse_wr) flush_pending_write();

            if (spec.ffn == FfnKind::DENSE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                const int sp_df = impl_->prof.begin_gpu(Impl::ProfStage::DenseFfn, g.dev_id, g.stream);
                const bool fused_df = nc_fuse_ffn_enabled() && dec_q8 && ffn_q8 != nullptr &&
                                      g.d_act_q8_out != nullptr && nc_qtype_is_kquant(bw.dense.w2.qtype) &&
                                      nc_kquant_linear_relu2_q8(ffn_q8, bw.dense.w1, g.d_act_q8_out, B, cfg_.clamp_scale, g.stream);
                if (fused_df) {
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, B, g.d_fp8_deq, g.stream,
                              g.d_act_q8_out, g.d_act_q8_out, g.fp8_deq_elems);
                } else {
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, B, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)B * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, B, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                }
                impl_->prof.end_gpu(sp_df, g.stream);
                pw = {true, g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                if (!fuse_wr) flush_pending_write();
            } else if (spec.ffn == FfnKind::MOE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, B, ffn_q8);
                if (use_mb) {
                    impl_->queue_moe_routed_mailbox(g, bw.moe, cfg_, g.d_routed_out, B, mb_moe_idx++, mb_seq);
                } else {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, B,
                                                 opts_.shortcut_overlap, batch_promo_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, B, stats_, moe_plan);
                }
                pw = {true, g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                if (!fuse_wr) flush_pending_write();
            }
        }
        if (gi + 1 < n_gpus) flush_pending_write();
    }

    auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    uint8_t* head_q8 = (dec_q8 && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    {
        const int sp_ro = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, gl.dev_id, gl.stream);
        if (pw.active) {
            nc_wide_write_read_rmsnorm(gl.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                       cfg_.wide_max_forget, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                                       B, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
            pw.active = false;
        } else {
            nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                                 B, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
        }
        impl_->prof.end_gpu(sp_ro, gl.stream);
    }

    const int sp_lm = impl_->prof.begin_gpu(Impl::ProfStage::LmHead, gl.dev_id, gl.stream);
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, B, gl.d_fp8_deq, gl.stream, head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    bool need_filter[6] = {};
    bool need_full_cpu_sample[6] = {};
    bool any_gpu_id = false;
    bool any_filter = false;
    const bool gpu_flt_on = nc_gpu_filter_enabled();
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        const NcSamplingParams sp = params ? params[b] : NcSamplingParams{};
        if (out_logits == nullptr && sp.temp > 0.0f) { all_greedy = false; break; }
    }
    if (all_greedy) {
        nc_argmax_f32_batched(gl.d_logits, cfg_.vocab_size, B, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        any_gpu_id = true;
    } else {
        for (int b = 0; b < B; ++b) {
            const float* d_row = gl.d_logits + (size_t)b * cfg_.vocab_size;
            const NcSamplingParams sp = params ? params[b] : NcSamplingParams{};
            if (out_logits != nullptr || sp.temp <= 0.0f) {
                nc_argmax_f32(d_row, cfg_.vocab_size, gl.d_argmax_id + b, gl.d_argmax_val + b, gl.stream);
                any_gpu_id = true;
            } else if (sp.top_p >= 1.0f && sp.top_k <= 0) {
                nc_sample_gumbel_f32(d_row, cfg_.vocab_size, sp.temp, sp.min_p, seeds ? seeds[b] : (42ULL + (uint64_t)b),
                                     gl.d_argmax_id + b, gl.d_argmax_val + b, gl.stream);
                any_gpu_id = true;
            } else if (gpu_flt_on && sp.min_p > 0.0f && sp.min_p < 1.0f) {
                // Queue GPU candidate filter right in the main stream so ALL B filtered rows complete in ONE sync!
                stats_.sample_filter_calls++;
                nc_filter_logits_f32(d_row, cfg_.vocab_size, sp.temp, sp.min_p,
                                     gl.d_argmax_val + b, gl.d_cand_cnt + b,
                                     gl.d_cand_val + (size_t)b * GpuCtx::CAND_MAX,
                                     gl.d_cand_id + (size_t)b * GpuCtx::CAND_ID_STRIDE,
                                     GpuCtx::CAND_MAX, gl.stream);
                need_filter[b] = true;
                any_filter = true;
            } else {
                // Disabled min_p (<=0) or STRATA_NC_GPU_FILTER=0: exact full-vocab host sampling (zero silent truncation!).
                need_full_cpu_sample[b] = true;
            }
        }
    }
    impl_->prof.end_gpu(sp_lm, gl.stream);

    int32_t sampled_ids[6] = {};
    NcCopyRows8 save_map{};
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        impl_->prefix_kv_of(s).on_trunk_write(positions[b], token_ids + b, 1, impl_->checkpoints_of(s));
        save_map.src_row[b] = b;
        save_map.dst_row[b] = s;
        if (impl_->mtp.loaded && (impl_->mtp.has_per_slot_cache() || s == impl_->mtp.owner_slot)) {
            impl_->mtp.set_pos_of(s, -1); // mark slot's MTP KV desynced until claimed, reset, or restored
        }
    }
    // Save final normalized hidden states for all B slots in ONE compute launch (0 D2D SDMA queue switches!).
    nc_copy_rows_bf16(gl.d_final_h, gl.d_saved_last_h, save_map, B, H, gl.stream);
    if (out_logits) {
        out_logits->resize((size_t)B);
        for (int b = 0; b < B; ++b) {
            (*out_logits)[(size_t)b].resize((size_t)cfg_.vocab_size);
            NC_CUDA_CHECK(cudaMemcpyAsync((*out_logits)[(size_t)b].data(),
                                          gl.d_logits + (size_t)b * cfg_.vocab_size,
                                          (size_t)cfg_.vocab_size * sizeof(float),
                                          cudaMemcpyDeviceToHost, gl.stream));
        }
    }
    if (any_gpu_id) {
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    }
    if (any_filter) {
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)B * GpuCtx::CAND_MAX * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id,  gl.d_cand_id,  (size_t)B * GpuCtx::CAND_ID_STRIDE * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    }
    // Queue any exact full-vocab host sampling rows BEFORE the single stream sync!
    std::vector<float> full_rows[6];
    for (int b = 0; b < B; ++b) {
        if (need_full_cpu_sample[b]) {
            stats_.sample_full_vocab_fallbacks++;
            full_rows[b].resize((size_t)cfg_.vocab_size);
            NC_CUDA_CHECK(cudaMemcpyAsync(full_rows[b].data(), gl.d_logits + (size_t)b * cfg_.vocab_size,
                                          (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        }
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if (any_gpu_id) {
        for (int b = 0; b < B; ++b) sampled_ids[b] = gl.h_argmax_id[b];
    }
    if (use_mb && !impl_->finish_decode_mailbox_step(stats_, err)) return false;

    // Consolidate any rare GPU-filter overflow rows into a single extra sync (at most 1 sync even if multiple overflow).
    bool overflow_row[6] = {};
    bool any_overflow = false;
    for (int b = 0; b < B; ++b) {
        if (need_filter[b]) {
            const int32_t cnt = gl.h_cand_cnt[b];
            if (cnt <= 0 || cnt > GpuCtx::CAND_MAX) {
                stats_.sample_filter_overflows++;
                stats_.sample_full_vocab_fallbacks++;
                overflow_row[b] = true;
                any_overflow = true;
                full_rows[b].resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(full_rows[b].data(), gl.d_logits + (size_t)b * cfg_.vocab_size,
                                              (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
            }
        }
    }
    if (any_overflow) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }

    for (int b = 0; b < B; ++b) {
        if (need_filter[b] || need_full_cpu_sample[b]) {
            const NcSamplingParams sp = params[b];
            const uint64_t rseed = seeds ? seeds[b] : (42ULL + (uint64_t)b);
            std::vector<std::pair<float, int>> cands;
            if (need_filter[b] && !overflow_row[b]) {
                const int32_t cnt = gl.h_cand_cnt[b];
                stats_.sample_filter_cands_sum += (uint64_t)cnt;
                const float*   rval = gl.h_cand_val + (size_t)b * GpuCtx::CAND_MAX;
                const int32_t* rid  = gl.h_cand_id  + (size_t)b * GpuCtx::CAND_ID_STRIDE;
                cands.reserve((size_t)cnt);
                for (int i = 0; i < cnt; ++i) cands.push_back({rval[i], rid[i]});
            } else {
                const auto& logits = full_rows[b];
                float max_l = logits[0];
                for (int i = 1; i < cfg_.vocab_size; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
                const float cut = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? (max_l + sp.temp * std::log(sp.min_p)) : -1e30f;
                cands.reserve((sp.min_p > 0.0f && sp.min_p < 1.0f) ? 4096u : (size_t)cfg_.vocab_size);
                for (int i = 0; i < cfg_.vocab_size; ++i) {
                    if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
                }
            }
            int sid = 0;
            sample_from_cands_host(cands, sp, rseed, &sid);
            sampled_ids[b] = (int32_t)sid;
        }
    }

    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        slot_pos_[(size_t)s]++;
        if (s == 0) cur_pos_ = slot_pos_[0];
        slot_active_tokens_[(size_t)s].push_back(token_ids[b]);
        if (out_ids) out_ids[b] = (int)sampled_ids[b];
    }
    batch_guard.armed = false;

    if (impl_->prof.enabled) {
        impl_->prof.drain_gpu();
        impl_->prof.total_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_wall0).count();
        impl_->prof.n_calls += 1;
        impl_->prof.n_tokens += (uint64_t)B;
    }
    return true;
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    return forward_and_sample_slot(0, token_ids, T, temp, top_p, min_p, top_k, rng_seed, out_id, err);
}

bool NcEngine::forward_and_sample_slot(int slot, const int* token_ids, int T,
                                       float temp, float top_p, float min_p, int top_k,
                                       uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample_slot: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens_slot(slot, token_ids, T, false, nullptr, out_id, err);
    }
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "invalid slot index " + std::to_string(slot);
        return false;
    }
    struct MbSampleGuard {
        NcEngine::Impl* p;
        ~MbSampleGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
    } mb_sguard{impl_.get()};
    // Pass sync_on_no_out=false so GPU sampling queues directly behind lm_head in ONE single stream sync!
    if (!forward_input_impl(token_ids, nullptr, T, true, nullptr, nullptr, err, false, slot)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if (!sample_device_logits_row(gl, gl.d_logits, cfg_.vocab_size,
                                  NcSamplingParams{temp, top_p, min_p, top_k},
                                  rng_seed, out_id, stats_, err)) {
        return false;
    }
    if (impl_->mb_in_flight && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                            const int* cache_keys,
                                            bool need_full_logits,
                                            std::vector<float>* out_last_logits,
                                            int* out_greedy_id,
                                            std::string& err) {
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "forward_embeddings_bf16_slot: invalid slot " + std::to_string(slot);
        return false;
    }
    return forward_input_impl(cache_keys, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err, true, slot);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  bool sync_on_no_out,
                                  int active_slot) {
    if (T <= 0) return true;
    nc_kquant_clear_error();
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    int& pos_ref = (active_slot == 0) ? cur_pos_ : slot_pos_[(size_t)active_slot];
    if (pos_ref + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(pos_ref) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const auto pf_wall0 = impl_->prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;

    if (!impl_->arena_ensure_kv_pages(active_slot, pos_ref + T, cfg_, err)) return false;
    struct PrefillBorrowGuard {
        NcEngine::Impl* p = nullptr;
        const NcConfig* cfg = nullptr;
        bool active = false;
        ~PrefillBorrowGuard() { if (active && p) p->arena_release_prefill_scratch(*cfg); }
    } pf_borrow{impl_.get(), &cfg_, false};
    if (!impl_->gpus.empty() && impl_->gpus[0].arena_active) {
        if (T > 8) {
            if (!impl_->arena_borrow_prefill_scratch(cfg_, T, pos_ref + T, err)) return false;
            pf_borrow.active = true;
        } else {
            impl_->arena_ensure_decode_refilled(cfg_);
            impl_->arena_step_refill(impl_->gpus[0], cfg_.num_experts, nc_arena_refill_step(), false);
        }
    }

    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(pos_ref + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv_of(active_slot).on_trunk_write(
            pos_ref, token_ids ? (token_ids + done) : nullptr, chunk, impl_->checkpoints_of(active_slot));

        impl_->sync_emb_stage();
        const bool is_emb_input = (emb_bf16 != nullptr);
        if (is_emb_input) {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        const int sp_emb = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g0.dev_id, g0.stream);
        const int emb_piece = (opts_.dump_taps_dir.empty() && impl_->mix_chunk > 0 && chunk > impl_->mix_chunk)
                              ? impl_->mix_chunk : chunk;
        for (int eoff = 0; eoff < chunk; eoff += emb_piece) {
            const int etc = std::min(emb_piece, chunk - eoff);
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage + (size_t)eoff * H,
                                          (size_t)etc * H * 2, cudaMemcpyHostToDevice, g0.stream));
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams + (size_t)eoff * R * H, etc, H, R, g0.stream);
        }
        impl_->record_emb_stage(0);
        impl_->prof.end_gpu(sp_emb, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        struct PendingWideWrite {
            bool active = false;
            const __nv_bfloat16* update = nullptr;
            const __nv_bfloat16* extra  = nullptr;
            const float* write_param = nullptr;
            const float* ret_param   = nullptr;
        } pw;
        const bool pb = cfg_.is_gguf;
        const bool dec_q8 = (chunk <= 8 && impl_->is_gguf);
        if (!impl_->in_spec_step) {
            const int pcap = nc_decode_promo_cap(false);
            impl_->decode_promos_this_step = 0;
            impl_->step_promo_cap = pcap;
            impl_->promo_layer_seen = 0;
            if (chunk <= 8) {
                impl_->promo_layer_cursor = (impl_->promo_layer_cursor + pcap) % std::max(1, cfg_.num_moe_layers);
            }
        }
        const bool fuse_wr = nc_fuse_wideres_enabled();
        struct MbChunkGuard {
            NcEngine::Impl* p;
            ~MbChunkGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
        } mb_cguard{impl_.get()};
        const bool use_mb = impl_->can_use_decode_mailbox(cfg_, opts_, chunk, do_dump);
        const uint32_t mb_seq = use_mb ? impl_->arm_decode_mailbox(cfg_, chunk, opts_.promote_thresh) : 0u;
        int mb_moe_idx = 0;

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            auto flush_pending_write = [&]() {
                if (!pw.active) return;
                const int sp_ww = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                nc_wide_write(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                              cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                impl_->prof.end_gpu(sp_ww, g.stream);
                pw.active = false;
            };
            auto flush_or_fuse_read = [&](const float* read_param, const __nv_bfloat16* norm_w,
                                          __nv_bfloat16* out_buf, uint8_t* out_q8) {
                const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                if (pw.active) {
                    nc_wide_write_read_rmsnorm(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                               cfg_.wide_max_forget, read_param, norm_w, out_buf,
                                               chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                    pw.active = false;
                } else {
                    nc_wide_read_rmsnorm(g.d_streams, read_param, norm_w, out_buf,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                }
                impl_->prof.end_gpu(sp_wr, g.stream);
            };

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                if (spec.ffn == FfnKind::MOE) {
                    uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                     ? g.d_act_q8 : nullptr;
                    flush_or_fuse_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
                    if (use_mb) {
                        impl_->queue_moe_router_mailbox(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8, mb_moe_idx, mb_seq);
                    } else {
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }
                }

                const int sub = (impl_->mix_chunk > 0 && chunk > impl_->mix_chunk) ? impl_->mix_chunk : chunk;
                if (sub < chunk) {
                    if (pw.active) flush_pending_write();
                    for (int off = 0; off < chunk; off += sub) {
                        const int tc = std::min(sub, chunk - off);
                        float* st = g.d_streams + (size_t)off * R * H;
                        {
                            const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                            nc_wide_read_rmsnorm(st, bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                                                 tc, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                            impl_->prof.end_gpu(sp_wr, g.stream);
                        }
                        if (spec.mixer == MixerKind::GDP) {
                            impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_state_of(active_slot, spec.gdp_idx),
                                                 cfg_, g.d_normed, g.d_mixer_out, tc, nullptr);
                        } else {
                            impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_cache_of(active_slot, spec.dsa_idx),
                                                 cfg_, g.d_normed, g.d_mixer_out, pos_ref + off, tc, nullptr);
                        }

                        if (spec.ffn == FfnKind::DENSE) {
                            {
                                const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                                if (fuse_wr) {
                                    nc_wide_write_read_rmsnorm(st, g.d_mixer_out, nullptr,
                                                               bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                               cfg_.wide_max_forget, bw.ffn_conn.d_read_logit,
                                                               bw.ffn_norm, g.d_ffn_in, tc, H, R, cfg_.norm_eps,
                                                               g.stream, pb, nullptr);
                                } else {
                                    nc_wide_write(st, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit,
                                                  bw.attn_conn.d_ret_logit, cfg_.wide_max_forget, tc, H, R, g.stream, pb);
                                    nc_wide_read_rmsnorm(st, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                         tc, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                                }
                                impl_->prof.end_gpu(sp_wr, g.stream);
                            }
                            const int sp_df = impl_->prof.begin_gpu(Impl::ProfStage::DenseFfn, g.dev_id, g.stream);
                            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, tc, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)tc * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, nullptr, cfg_.hidden_dim);
                            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, tc, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                            impl_->prof.end_gpu(sp_df, g.stream);
                            const int sp_ww = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                            nc_wide_write(st, g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, tc, H, R, g.stream, pb);
                            impl_->prof.end_gpu(sp_ww, g.stream);
                        } else if (spec.ffn == FfnKind::MOE) {
                            {
                                const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                                if (fuse_wr) {
                                    nc_wide_write_read_rmsnorm(st, g.d_mixer_out, nullptr,
                                                               bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                               cfg_.wide_max_forget, bw.ffn_conn.d_read_logit,
                                                               bw.ffn_norm, g.d_ffn_in, tc, H, R, cfg_.norm_eps,
                                                               g.stream, pb, nullptr);
                                } else {
                                    nc_wide_write(st, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit,
                                                  bw.attn_conn.d_ret_logit, cfg_.wide_max_forget, tc, H, R, g.stream, pb);
                                    nc_wide_read_rmsnorm(st, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                         tc, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                                }
                                impl_->prof.end_gpu(sp_wr, g.stream);
                            }
                            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out + (size_t)off * H, tc, nullptr);
                        } else {
                            const int sp_ww = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
                            nc_wide_write(st, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, tc, H, R, g.stream, pb);
                            impl_->prof.end_gpu(sp_ww, g.stream);
                        }
                    }
                    if (spec.ffn == FfnKind::MOE) {
                        impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                     opts_.shortcut_overlap, opts_.promote_thresh,
                                                     stats_, moe_plan);
                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                        pw = {true, g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                        if (!fuse_wr) flush_pending_write();
                    }
                } else {
                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    flush_or_fuse_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_state_of(active_slot, spec.gdp_idx),
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_cache_of(active_slot, spec.dsa_idx),
                                             cfg_, g.d_normed, g.d_mixer_out, pos_ref, chunk, attn_q8);
                    }

                    pw = {true, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
                    if (!fuse_wr) flush_pending_write();

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                        const int sp_df = impl_->prof.begin_gpu(Impl::ProfStage::DenseFfn, g.dev_id, g.stream);
                        const bool fused_df = nc_fuse_ffn_enabled() && dec_q8 && ffn_q8 != nullptr &&
                                              g.d_act_q8_out != nullptr && nc_qtype_is_kquant(bw.dense.w2.qtype) &&
                                              nc_kquant_linear_relu2_q8(ffn_q8, bw.dense.w1, g.d_act_q8_out, chunk, cfg_.clamp_scale, g.stream);
                        if (fused_df) {
                            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream,
                                      g.d_act_q8_out, g.d_act_q8_out, g.fp8_deq_elems);
                        } else {
                            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                            uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        }
                        impl_->prof.end_gpu(sp_df, g.stream);
                        pw = {true, g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                        if (!fuse_wr) flush_pending_write();
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                        if (use_mb) {
                            impl_->queue_moe_routed_mailbox(g, bw.moe, cfg_, g.d_routed_out, chunk, mb_moe_idx++, mb_seq);
                        } else {
                            impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                         opts_.shortcut_overlap, opts_.promote_thresh,
                                                         stats_, moe_plan);
                            impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                        }
                        pw = {true, g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                        if (!fuse_wr) flush_pending_write();
                    }
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    flush_pending_write();
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
            if (gi + 1 < n_gpus) {
                flush_pending_write();
            }
        }

        const bool had_prev = (pos_ref > 0);
        pos_ref += chunk;
        if (active_slot == 0 && !slot_pos_.empty()) slot_pos_[0] = cur_pos_;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        // Keep MTP KV synchronized across BOTH text tokens and Pixtral vision embedding chunks!
        // When is_emb_input is true, run_mtp_batch copies emb_bf16 directly and tags MTP KV with
        // token_ids (synthetic positive cache keys >= 0x40000000 when provided, or nullptr if unkeyed).
        // Require impl_->mtp.pos >= 0 so invalidated MTP state (-1) NEVER triggers negative-index GPU writes!
        const int cur_mpos_pf = impl_->mtp.pos_of(active_slot);
        const int mtp_ring_w_pf = impl_->mtp.cache_of(active_slot).ring_window;
        const bool mtp_active = (impl_->mtp.loaded && cur_mpos_pf >= 0 &&
                                 (is_emb_input || token_ids != nullptr));
        const bool mtp_has_room = (mtp_ring_w_pf > 0) || (cur_mpos_pf < opts_.max_ctx);
        const bool will_run_mtp_any = (mtp_active && mtp_has_room && ((done > 0 || had_prev) || chunk > 1));
        uint8_t* head_q8 = (chunk <= 8 && is_last_chunk && !will_run_mtp_any && nc_qtype_is_kquant(gl.output_w.qtype))
                           ? gl.d_act_q8 : nullptr;
        {
            const int sp_ro = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, gl.dev_id, gl.stream);
            if (pw.active) {
                nc_wide_write_read_rmsnorm(gl.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                           cfg_.wide_max_forget, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                                           chunk, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
                pw.active = false;
            } else {
                nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                                     gl.d_final_norm_w, gl.d_final_h,
                                     chunk, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
            }
            impl_->prof.end_gpu(sp_ro, gl.stream);
        }

        // If MTP is loaded and synchronized (mtp_pos >= 0), populate MTP KV cache for (input[done], prev_last_h)
        // whenever continuing an existing sequence, then batch-populate the remaining chunk - 1 pairs.
        // With a bounded MTP ring window W, skip pairs strictly older than the last W tokens of this prefill call!
        if (mtp_active) {
            const int mtp_ring_w = mtp_ring_w_pf;
            const int future_mtp = T - (done + chunk);
            const bool room_now = (mtp_ring_w > 0) || (impl_->mtp.pos_of(active_slot) < opts_.max_ctx);
            if ((done > 0 || had_prev) && impl_->mtp.pos_of(active_slot) >= 0 && room_now) {
                if (mtp_ring_w > 0 && (chunk - 1) + future_mtp >= mtp_ring_w) {
                    impl_->mtp.set_pos_of(active_slot, impl_->mtp.pos_of(active_slot) + 1);
                    impl_->prefix_kv_of(active_slot).on_mtp_ring_invalidate(impl_->checkpoints_of(active_slot));
                } else {
                    impl_->run_mtp_step(gl, cfg_, token_ids ? token_ids[done] : -1,
                                        impl_->saved_last_h_of(gl, active_slot, H),
                                        nullptr, opts_.shortcut_overlap, 0, stats_, false,
                                        is_emb_input ? (emb_bf16 + (size_t)done * H) : nullptr,
                                        -1, active_slot);
                }
            }
            if (chunk > 1 && impl_->mtp.pos_of(active_slot) >= 0) {
                const int mpos_now = impl_->mtp.pos_of(active_slot);
                int mtp_batch = (mtp_ring_w > 0) ? (chunk - 1) : std::min(chunk - 1, opts_.max_ctx - mpos_now);
                int skip_o = 0;
                if (mtp_ring_w > 0 && mtp_batch + future_mtp > mtp_ring_w) {
                    skip_o = std::min(mtp_batch, mtp_batch + future_mtp - mtp_ring_w);
                    if (skip_o > 0) {
                        impl_->mtp.set_pos_of(active_slot, mpos_now + skip_o);
                        impl_->prefix_kv_of(active_slot).on_mtp_ring_invalidate(impl_->checkpoints_of(active_slot));
                    }
                }
                const int piece = (impl_->mix_chunk > 0) ? impl_->mix_chunk : mtp_batch;
                for (int o = skip_o; o < mtp_batch; o += piece) {
                    const int take = std::min(piece, mtp_batch - o);
                    impl_->run_mtp_batch(gl, cfg_, token_ids ? (token_ids + done + 1 + o) : nullptr,
                                         gl.d_final_h + (size_t)o * H,
                                         take, nullptr, opts_.shortcut_overlap, 0, stats_, false,
                                         is_emb_input ? (emb_bf16 + (size_t)(done + 1 + o) * H) : nullptr,
                                         -1, active_slot);
                }
            }
        }

        // Always save last trunk hidden state of this chunk for EVERY slot (enables dynamic Solo-MTP handoff!)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        NcCopyRows8 save1{};
        save1.src_row[0] = chunk - 1;
        save1.dst_row[0] = active_slot;
        nc_copy_rows_bf16(gl.d_final_h, gl.d_saved_last_h, save1, 1, H, gl.stream);

        done += chunk;
        auto& act_slot_toks = slot_active_tokens_[(size_t)active_slot];
        for (int ci = 0; ci < chunk; ++ci) {
            act_slot_toks.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                const int sp_lm = impl_->prof.begin_gpu(Impl::ProfStage::LmHead, gl.dev_id, gl.stream);
                const uint8_t* last_head_q8 = head_q8 ? (head_q8 + (size_t)(chunk - 1) * nc_act_img_col_bytes(H)) : nullptr;
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, last_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
                if (!need_full_logits && out_greedy_id) {
                    nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                }
                impl_->prof.end_gpu(sp_lm, gl.stream);
            }

            const auto fs0 = impl_->prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool did_sync = false;
            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                did_sync = true;
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                *out_greedy_id = gl.h_argmax_id[0];
                did_sync = true;
            } else if (sync_on_no_out) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                did_sync = true;
            }
            if (did_sync) {
                if (use_mb && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
            } else if (use_mb) {
                // Hand ownership of the in-flight single-submission mailbox to caller (step_mtp_impl / forward_and_sample_slot)
                mb_cguard.p = nullptr;
            }
            if (impl_->prof.enabled) {
                const auto fs1 = std::chrono::steady_clock::now();
                impl_->prof.cpu_final_sync_ms += std::chrono::duration<double, std::milli>(fs1 - fs0).count();
                if (sync_on_no_out || need_full_logits || out_greedy_id) impl_->prof.drain_gpu();
            }
        } else if (use_mb || impl_->prof.enabled) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            if (use_mb && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
            if (impl_->prof.enabled) impl_->prof.drain_gpu();
        }
    }
    if (impl_->prof.enabled) {
        const auto pf_wall1 = std::chrono::steady_clock::now();
        impl_->prof.total_wall_ms += std::chrono::duration<double, std::milli>(pf_wall1 - pf_wall0).count();
        impl_->prof.n_calls += 1;
        impl_->prof.n_tokens += (uint64_t)T;
    }
    {
        char kq_err[256] = {};
        if (nc_kquant_take_last_error(kq_err, sizeof(kq_err))) {
            err = kq_err;
            return false;
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               int max_drafts) {
    return step_mtp_impl(0, last_token, depth, nullptr, nullptr, out_tokens, err, max_drafts);
}

bool NcEngine::step_mtp_greedy_slot(int slot, int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                                    int max_drafts) {
    return step_mtp_impl(slot, last_token, depth, nullptr, nullptr, out_tokens, err, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    return step_mtp_impl(0, last_token, depth, &sp, &rng, out_tokens, err, max_drafts);
}

bool NcEngine::step_mtp_sample_slot(int slot, int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                                    std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    return step_mtp_impl(slot, last_token, depth, &sp, &rng, out_tokens, err, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int slot, int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    out_tokens.clear();
    if (slot < 0 || slot >= opts_.parallel_slots) {
        err = "step_mtp_impl: invalid slot " + std::to_string(slot);
        return false;
    }
    impl_->arena_ensure_decode_refilled(cfg_);
    const int pcap = nc_decode_promo_cap(false);
    impl_->decode_promos_this_step = 0;
    impl_->step_promo_cap = pcap;
    impl_->promo_layer_seen = 0;
    impl_->promo_layer_cursor = (impl_->promo_layer_cursor + pcap) % std::max(1, cfg_.num_moe_layers);
    struct SpecScopeGuard {
        bool& flag;
        explicit SpecScopeGuard(bool& f) : flag(f) { flag = true; }
        ~SpecScopeGuard() { flag = false; }
    } spec_guard(impl_->in_spec_step);
    const auto step_wall0 = std::chrono::steady_clock::now();
    const auto mtp_wall0 = impl_->prof.enabled ? step_wall0 : std::chrono::steady_clock::time_point{};
    const double mtp_prev_wall = impl_->prof.total_wall_ms;
    const uint64_t mtp_prev_calls = impl_->prof.n_calls;
    const uint64_t mtp_prev_toks = impl_->prof.n_tokens;
    nc_kquant_clear_error();
    int& pos_ref = (slot == 0) ? cur_pos_ : slot_pos_[(size_t)slot];
    // Enforce 1 <= Vlen <= min(gdp_hist_slots, 8, max_chunk, remaining_context) across both MTP and suffix lookup
    // so verify_in never splits across chunks and always fits GDP histories + d_act_q8/d_logits.
    const int hist_cap = (impl_->gdp_hist_slots > 1) ? (impl_->gdp_hist_slots - 1) : 0;
    int max_spec_drafts = std::min(std::min(7, hist_cap),
                                   std::min(std::max(0, opts_.max_chunk - 1),
                                            std::max(0, opts_.max_ctx - pos_ref - 1)));
    if (max_drafts >= 0) max_spec_drafts = std::min(max_spec_drafts, max_drafts);
    depth = std::min(std::max(0, depth), max_spec_drafts);
    const bool have_lookup = (impl_->suffix_of(slot) != nullptr && opts_.lookup_min_match > 0 && max_spec_drafts > 0);
    const bool mtp_owned_ready = (impl_->mtp.loaded && impl_->mtp.pos_of(slot) >= 0);
    const float conf_stop = nc_mtp_conf_stop();
    const float conf_cum  = nc_mtp_conf_cum_stop();
    const bool use_conf_early_stop = (conf_stop > 0.0f || conf_cum > 0.0f);
    int req_depth = depth;
    if (opts_.mtp_adaptive && mtp_owned_ready && depth > 1) {
        if (use_conf_early_stop) {
            // Confidence early-stop adapts draft count per token: keep full depth ceiling unless cooled down!
            if (impl_->mtp_eff_depth == 0) {
                if (++impl_->mtp_cooldown >= 16) {
                    impl_->mtp_cooldown = 0;
                    req_depth = depth;
                } else {
                    req_depth = 0;
                }
            } else {
                req_depth = depth;
            }
        } else if (nc_mtp_cost_adaptive_enabled()) {
            // Seed each depth 1..depth once so we have real measured wall-clock ms per depth, then maximize E[tok]/ms!
            int unmeasured = 0;
            for (int d = 1; d <= depth; ++d) {
                if (impl_->mtp_step_ms[d] <= 0.0) { unmeasured = d; break; }
            }
            if (unmeasured > 0) {
                req_depth = unmeasured;
            } else {
                req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
                if (req_depth == 0) {
                    if (++impl_->mtp_cooldown >= 16) {
                        impl_->mtp_cooldown = 0;
                        req_depth = 1;
                    }
                } else if (impl_->mtp_cost_steps > 0 && (impl_->mtp_cost_steps % 48u) == 0u) {
                    // Periodic single-step adjacent probe so step_ms & per-position acceptance track workload shifts.
                    const int probe = (req_depth < depth && ((impl_->mtp_cost_steps / 48u) & 1u) == 0u)
                                      ? (req_depth + 1) : std::max(1, req_depth - 1);
                    req_depth = probe;
                }
            }
        } else {
            req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
            if (req_depth == 0) {
                if (++impl_->mtp_cooldown >= 16) {
                    impl_->mtp_cooldown = 0;
                    req_depth = 1;
                }
            }
        }
    }
    if (max_spec_drafts <= 0 || ((!mtp_owned_ready || req_depth <= 0) && !have_lookup)) {
        int nxt = 0;
        if (sp) {
            if (!forward_and_sample_slot(slot, &last_token, 1, sp->temp, sp->top_p, sp->min_p, sp->top_k, (*rng)(), &nxt, err)) {
                return false;
            }
        } else if (!forward_tokens_slot(slot, &last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    __nv_bfloat16* slot_saved_h = impl_->saved_last_h_of(gl, slot, H);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = pos_ref;
    auto& mc_slot = m.cache_of(slot);
    const int saved_mtp_pos = mtp_owned_ready ? m.pos_of(slot) : -1;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    int spec_ov_cnt = 0;
    int spec_ov_log_pos[7] = {};
    if (have_lookup) {
        impl_->sync_suffix_and_append(slot, slot_active_tokens_[(size_t)slot], last_token, cfg_.vocab_size);
        bool try_lookup = true;
        if (mtp_owned_ready && nc_lookup_cost_gate_enabled() && impl_->lookup_cooldown > 0) {
            --impl_->lookup_cooldown;
            try_lookup = false;
        }
        if (try_lookup) {
            int max_l = std::clamp(opts_.lookup_max_t, 1, max_spec_drafts);
            if (mtp_owned_ready && nc_lookup_cost_gate_enabled() &&
                impl_->lookup_acc_ema < 0.55 && stats_.cpu_expert_misses > 0) {
                max_l = std::min(max_l, 3);
            }
            int32_t lbuf[7] = {};
            const int ln = impl_->suffix_of(slot)->propose(max_l, lbuf);
            const int min_accept_len = (mtp_owned_ready && nc_lookup_cost_gate_enabled())
                ? ((impl_->lookup_acc_ema >= 0.70) ? 2 : 3)
                : ((mtp_owned_ready && depth >= 2) ? 2 : 1);
            if (ln >= min_accept_len && ln <= max_spec_drafts && saved_pos + 1 + ln < opts_.max_ctx) {
                draft_ids.reserve((size_t)ln);
                for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
                used_lookup = true;
            }
        }
    }

    if (!used_lookup) {
        if (!mtp_owned_ready || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                if (!forward_and_sample_slot(slot, &last_token, 1, sp->temp, sp->top_p, sp->min_p, sp->top_k, (*rng)(), &nxt, err)) {
                    return false;
                }
            } else if (!forward_tokens_slot(slot, &last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int mtp_kv_need = (mc_slot.ring_window > 0) ? 0 : m.pos_of(slot);
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(saved_pos, mtp_kv_need) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = slot_saved_h;

        NcLinearWeight draft_w = gl.output_w;
        const int draft_vocab_cap = nc_draft_vocab();
        if (draft_vocab_cap >= 1024 && draft_w.N >= 65536 && draft_vocab_cap < draft_w.N) {
            draft_w.N = draft_vocab_cap;
        }
        const float draft_inv_temp = (sp && sp->temp > 0.0f) ? (1.0f / sp->temp) : 1.0f;
        float cum_p = 1.0f;
        for (int d = 0; d < req_depth; ++d) {
            const int cur_mp = m.pos_of(slot);
            if (mc_slot.ring_window <= 0 && cur_mp >= opts_.max_ctx) break;
            int ov_slot = -1;
            if (d > 0 && mc_slot.ring_window > 0 && cur_mp >= mc_slot.ring_window && spec_ov_cnt < 7) {
                ov_slot = spec_ov_cnt;
                spec_ov_log_pos[spec_ov_cnt++] = cur_mp;
            }
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0, nullptr, ov_slot, slot);
            cur_h = gl.d_final_h;
            const int sp_dlm = impl_->prof.begin_gpu(Impl::ProfStage::MtpDraft, gl.dev_id, gl.stream, true);
            const uint8_t* draft_lm_q8 = nc_qtype_is_kquant(draft_w.qtype) ? gl.d_act_q8 : nullptr;
            nc_linear_f32(gl.cublas, gl.d_final_h, draft_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, draft_lm_q8, gl.d_act_q8, gl.fp8_deq_elems);
            const bool want_conf = use_conf_early_stop && (d + 1 < req_depth);
            if (want_conf) {
                nc_argmax_conf_f32(gl.d_logits, draft_w.N, draft_inv_temp, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            } else {
                nc_argmax_f32(gl.d_logits, draft_w.N, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            }
            impl_->prof.end_gpu(sp_dlm, gl.stream);
            cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            if (want_conf) {
                cudaMemcpyAsync(gl.h_argmax_val, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
            }
            cudaStreamSynchronize(gl.stream);
            if (impl_->prof.enabled) impl_->prof.drain_gpu();
            const int pred = gl.h_argmax_id[0];
            draft_ids.push_back(pred);
            cur_tok = pred;
            if (want_conf) {
                const float p_max = gl.h_argmax_val[0];
                cum_p *= p_max;
                if ((conf_stop > 0.0f && p_max < conf_stop) || (conf_cum > 0.0f && cum_p < conf_cum)) {
                    break;
                }
            }
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && mtp_owned_ready) {
        cudaMemcpyAsync(gl.d_mtp_x, slot_saved_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr & sync_on_no_out=false to skip redundant lm_head & verify stream sync!
    struct MbMtpGuard {
        NcEngine::Impl* p;
        ~MbMtpGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
    } mb_mguard{impl_.get()};
    bool ok = forward_input_impl(verify_in.data(), nullptr, Vlen, false, nullptr, nullptr, err, false, slot);
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=8 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int sp_vlm = impl_->prof.begin_gpu(Impl::ProfStage::LmHead, gl.dev_id, gl.stream);
    const uint8_t* vlm_q8 = (Vlen <= 8 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, vlm_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        nc_argmax_f32_batched(gl.d_logits, cfg_.vocab_size, Vlen, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        impl_->prof.end_gpu(sp_vlm, gl.stream);
        std::vector<int> target_ids((size_t)Vlen);
        cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
        cudaStreamSynchronize(gl.stream);
        for (int vi = 0; vi < Vlen; ++vi) target_ids[(size_t)vi] = gl.h_argmax_id[vi];
        if (impl_->mb_in_flight && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
        if (impl_->prof.enabled) impl_->prof.drain_gpu();

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        impl_->prof.end_gpu(sp_vlm, gl.stream);
        // Phase 10A batched GPU-filtered speculative sampling: filter ALL Vlen<=8 verify rows in ONE single
        // GPU batch + ONE pinned D2H copy + ONE cudaStreamSynchronize (eliminates up to Vlen-1 WDDM syncs/step!).
        const int V = cfg_.vocab_size;
        constexpr int MAX_CAND = GpuCtx::CAND_MAX;
        const bool have_min_p = (sp->min_p > 0.0f && sp->min_p < 1.0f);
        const bool probe_topk = (!have_min_p && sp->top_k > 0 && sp->top_k <= MAX_CAND);
        const bool batch_gpu_flt = (sp->temp > 0.0f) && nc_gpu_filter_enabled() &&
                                   (have_min_p || probe_topk) && (Vlen <= GpuCtx::CAND_BATCH_CAP);
        if (batch_gpu_flt) {
            const float eff_min_p = have_min_p ? sp->min_p : 1e-5f;
            for (int r = 0; r < Vlen; ++r) {
                stats_.sample_filter_calls++;
                nc_filter_logits_f32(gl.d_logits + (size_t)r * V, V, sp->temp, eff_min_p,
                                     gl.d_argmax_val + r,
                                     gl.d_cand_cnt + r,
                                     gl.d_cand_val + (size_t)r * MAX_CAND,
                                     gl.d_cand_id  + (size_t)r * GpuCtx::CAND_ID_STRIDE,
                                     MAX_CAND, gl.stream);
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)Vlen * MAX_CAND * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id,  gl.d_cand_id,  (size_t)Vlen * GpuCtx::CAND_ID_STRIDE * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }
        std::string dist_err;
        auto target_dist = [&](int i, NcSamplingDist& d_out) -> bool {
            if (batch_gpu_flt && i >= 0 && i < Vlen) {
                const int32_t cnt = gl.h_cand_cnt[i];
                const bool cnt_ok = have_min_p ? (cnt > 0 && cnt <= MAX_CAND)
                                               : (cnt >= sp->top_k && cnt <= MAX_CAND);
                if (cnt_ok) {
                    stats_.sample_filter_cands_sum += (uint64_t)cnt;
                    std::vector<std::pair<float, int>> cands;
                    cands.reserve((size_t)cnt);
                    const float*   rval = gl.h_cand_val + (size_t)i * MAX_CAND;
                    const int32_t* rid  = gl.h_cand_id  + (size_t)i * GpuCtx::CAND_ID_STRIDE;
                    for (int k = 0; k < cnt; ++k) cands.push_back({rval[k], rid[k]});
                    nc_sampling_dist_from_cands(cands, *sp, d_out);
                    return true;
                }
                stats_.sample_filter_overflows++;
                stats_.sample_full_vocab_fallbacks++;
                impl_->h_spec_logits.resize((size_t)V);
                if (cudaMemcpyAsync(impl_->h_spec_logits.data(), gl.d_logits + (size_t)i * V,
                                    (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream) != cudaSuccess ||
                    cudaStreamSynchronize(gl.stream) != cudaSuccess) {
                    dist_err = "CUDA full-vocab fallback copy failed";
                    return false;
                }
                nc_sampling_dist(impl_->h_spec_logits.data(), V, *sp, d_out);
                return true;
            }
            return build_device_sampling_dist(gl, gl.d_logits + (size_t)i * V, V, *sp, d_out,
                                              stats_, dist_err, &impl_->h_spec_logits);
        };
        accepted = nc_spec_verify_drafts_dist(draft_ids, target_dist, *rng, out_tokens);
        if (impl_->mb_in_flight && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
        if (impl_->prof.enabled) impl_->prof.drain_gpu();
        if (accepted < 0) {
            err = "MTP speculative sampling failed: " + dist_err;
            return false;
        }
    }

    if (used_lookup) {
        if (auto* sd = impl_->suffix_of(slot)) sd->observe((int)draft_ids.size(), accepted);
        if (!draft_ids.empty()) {
            const double lacc = (double)accepted / (double)draft_ids.size();
            impl_->lookup_acc_ema = 0.85 * impl_->lookup_acc_ema + 0.15 * lacc;
            if (impl_->mtp.loaded && nc_lookup_cost_gate_enabled() && impl_->lookup_acc_ema < 0.35) {
                impl_->lookup_cooldown = 8;
            }
        }
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
    }

    // Commit any accepted speculative MTP draft rows from bounded-ring overflow area [W..W+5] into ring [0..W-1]
    if (!used_lookup && spec_ov_cnt > 0 && mtp_owned_ready && mc_slot.ring_window > 0 && saved_mtp_pos >= 0) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const int final_kept_mtp_pos = (accepted < (int)draft_ids.size())
                                       ? (saved_mtp_pos + accepted + 1)
                                       : (saved_mtp_pos + accepted);
        for (int oi = 0; oi < spec_ov_cnt; ++oi) {
            if (spec_ov_log_pos[oi] < final_kept_mtp_pos) {
                nc_dsa_kv_copy_row(mc_slot.k_cache, mc_slot.v_cache, mc_slot.idx_k_cache, mc_slot.idx_k_scale,
                                   spec_ov_log_pos[oi] % mc_slot.ring_window,
                                   mc_slot.ring_window + oi,
                                   cfg_.head_dim, cfg_.dsa_head_dim, gl.stream,
                                   mc_slot.kv_type, mc_slot.idx_kv_type);
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (1 batched kernel launch per GPU!)
    const bool mtp_ring_mode = (mc_slot.ring_window > 0);
    if (accepted < (int)draft_ids.size()) {
        const int sp_rb = impl_->prof.begin_gpu(Impl::ProfStage::MtpRollback, gl.dev_id, gl.stream, true);
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (auto& g : impl_->gpus) {
            if (g.n_gdp_rb_entries <= 0 || (size_t)slot >= g.d_gdp_rb_entries_slot.size() ||
                g.d_gdp_rb_entries_slot[(size_t)slot] == nullptr) continue;
            cudaSetDevice(g.dev_id);
            nc_gdp_rollback_batched(g.d_gdp_rb_entries_slot[(size_t)slot], g.n_gdp_rb_entries, accepted,
                                    q_sz, k_sz, v_sz, s_sz, g.stream);
        }
        impl_->prof.end_gpu(sp_rb, gl.stream);
        pos_ref = saved_pos + accepted + 1;
        if (slot == 0 && !slot_pos_.empty()) slot_pos_[0] = cur_pos_;
        slot_active_tokens_[(size_t)slot].resize((size_t)pos_ref);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (mtp_owned_ready && m.pos_of(slot) >= 0) {
            if (used_lookup) {
                if (mtp_ring_mode || m.pos_of(slot) < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_, false, nullptr, -1, slot);
                }
                if (accepted > 0 && (mtp_ring_mode || m.pos_of(slot) < opts_.max_ctx)) {
                    const int catchup = mtp_ring_mode ? accepted : std::min(accepted, opts_.max_ctx - m.pos_of(slot));
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_, false, nullptr, -1, slot);
                }
            } else if (saved_mtp_pos >= 0) {
                m.set_pos_of(slot, saved_mtp_pos + accepted + 1);
            }
        }
        NcCopyRows8 sc1{};
        sc1.src_row[0] = accepted;
        sc1.dst_row[0] = slot;
        nc_copy_rows_bf16(gl.d_final_h, gl.d_saved_last_h, sc1, 1, H, gl.stream);
    } else if (mtp_owned_ready && m.pos_of(slot) >= 0) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (mtp_ring_mode || m.pos_of(slot) < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_, false, nullptr, -1, slot);
            }
            if (accepted > 0 && (mtp_ring_mode || m.pos_of(slot) < opts_.max_ctx)) {
                const int catchup = mtp_ring_mode ? accepted : std::min(accepted, opts_.max_ctx - m.pos_of(slot));
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_, false, nullptr, -1, slot);
            }
        } else if (saved_mtp_pos >= 0) {
            m.set_pos_of(slot, saved_mtp_pos + accepted);
            if ((mtp_ring_mode || m.pos_of(slot) < opts_.max_ctx) && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    nullptr, false, 0, stats_, false, nullptr, -1, slot);
            }
        }
    }
    // Phase 10A: update adaptive MTP depth controller AFTER ring commit, rollback, and catch-up
    // so step_ms reflects the full speculative step work (including bonus MTP catch-up).
    if (!used_lookup && opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
        if (nc_mtp_cost_adaptive_enabled()) {
            const int D = (int)draft_ids.size();
            const double step_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - step_wall0).count();
            if (D >= 1 && D <= 7 && step_ms > 0.05 && step_ms < 5000.0) {
                impl_->mtp_step_ms[D] = (impl_->mtp_step_ms[D] <= 0.0)
                                        ? step_ms
                                        : (0.85 * impl_->mtp_step_ms[D] + 0.15 * step_ms);
            }
            const int reached = std::min(accepted, D - 1);
            for (int k = 0; k <= reached && k < 7; ++k) {
                const double hit = (k < accepted) ? 1.0 : 0.0;
                impl_->mtp_pos_acc[k] = 0.85 * impl_->mtp_pos_acc[k] + 0.15 * hit;
            }
            impl_->mtp_cost_steps++;
            const double base_ms = (impl_->mtp_step_ms[1] > 0.0) ? impl_->mtp_step_ms[1] : step_ms;
            int best_d = 1;
            double best_tps = 0.0;
            double surv = 1.0;
            double exp_tok = 1.0;
            for (int d = 1; d <= depth && d <= 7; ++d) {
                surv *= impl_->mtp_pos_acc[d - 1];
                exp_tok += surv;
                const double est_ms = (impl_->mtp_step_ms[d] > 0.0)
                                      ? impl_->mtp_step_ms[d]
                                      : (base_ms * (1.0 + 0.28 * (double)(d - 1)));
                const double tps = exp_tok / std::max(0.1, est_ms);
                if (tps > best_tps) { best_tps = tps; best_d = d; }
            }
            if (impl_->mtp_pos_acc[0] < 0.15 && stats_.cpu_expert_misses > 0) {
                impl_->mtp_eff_depth = 0;
            } else {
                impl_->mtp_eff_depth = best_d;
            }
        } else {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }
    if (impl_->prof.enabled) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        impl_->prof.drain_gpu();
        const auto mtp_wall1 = std::chrono::steady_clock::now();
        impl_->prof.total_wall_ms = mtp_prev_wall + std::chrono::duration<double, std::milli>(mtp_wall1 - mtp_wall0).count();
        impl_->prof.n_calls = mtp_prev_calls + 1;
        impl_->prof.n_tokens = mtp_prev_toks + (uint64_t)out_tokens.size();
    }
    {
        char kq_err[256] = {};
        if (nc_kquant_take_last_error(kq_err, sizeof(kq_err))) {
            err = kq_err;
            return false;
        }
    }
    return true;
}

bool NcEngine::batch_spec_enabled() const {
    if (!impl_ || opts_.parallel_slots <= 1) return false;
    const int mode = nc_batch_spec_mode();
    if (mode <= 0) return false;
    const bool have_mtp = impl_->mtp.loaded && impl_->mtp.has_per_slot_cache() && opts_.mtp_depth > 0 &&
                          !impl_->mtp.moe.is_kquant && impl_->mtp.moe.d_expert_to_slot != nullptr &&
                          impl_->mtp.moe.vram_slots >= cfg_.num_experts_per_tok;
    const bool have_lkp = (opts_.lookup_min_match > 0 && !impl_->slot_suffix_drafters.empty());
    return (mode == 3) ? have_lkp : (have_mtp || have_lkp);
}

bool NcEngine::step_batch_spec_slots(const int* slot_ids, const int* last_tokens, int B, int depth,
                                     std::vector<int>* out_tokens_per_slot, std::string& err) {
    return step_batch_spec_impl(slot_ids, last_tokens, B, depth, nullptr, nullptr, out_tokens_per_slot, err);
}

bool NcEngine::step_batch_spec_slots_sample(const int* slot_ids, const int* last_tokens, int B, int depth,
                                            const NcSamplingParams* params, std::mt19937_64** rngs,
                                            std::vector<int>* out_tokens_per_slot, std::string& err) {
    return step_batch_spec_impl(slot_ids, last_tokens, B, depth, params, rngs, out_tokens_per_slot, err);
}

bool NcEngine::forward_batch_verify_impl(const int* slot_ids, const int* positions, const int* verify_tokens,
                                         int B, int V, std::string& err) {
    const int T_tot = B * V;
    if (B <= 0 || V <= 0 || B > 6 || T_tot > 8) {
        err = "forward_batch_verify_impl: invalid B=" + std::to_string(B) + " V=" + std::to_string(V);
        return false;
    }
    if (T_tot > impl_->gdp_hist_slots) {
        err = "forward_batch_verify_impl: T_tot=" + std::to_string(T_tot) +
              " exceeds gdp_hist_slots=" + std::to_string(impl_->gdp_hist_slots);
        return false;
    }
    int max_need_pos = 0;
    for (int b = 0; b < B; ++b) {
        if (positions[b] + V > opts_.max_ctx) {
            err = "forward_batch_verify_impl: context overflow on slot " + std::to_string(slot_ids[b]);
            return false;
        }
        if (positions[b] + V > max_need_pos) max_need_pos = positions[b] + V;
    }
    if (!impl_->ensure_kv_mapped(max_need_pos, cfg_, opts_, stats_, err)) return false;
    for (int b = 0; b < B; ++b) {
        if (!impl_->arena_ensure_kv_pages(slot_ids[b], positions[b] + V, cfg_, err)) return false;
    }
    if (!impl_->gpus.empty() && impl_->gpus[0].arena_active) {
        impl_->arena_ensure_decode_refilled(cfg_);
        impl_->arena_step_refill(impl_->gpus[0], cfg_.num_experts, nc_arena_refill_step(), false);
    }

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();

    impl_->sync_emb_stage();
    impl_->stage_token_embeddings(verify_tokens, T_tot, H, cfg_.vocab_size, impl_->h_emb_stage);
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage, (size_t)T_tot * H * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, g0.stream));
    impl_->record_emb_stage(0);
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, T_tot, H, R, g0.stream);

    struct PendingWideWrite {
        bool active = false;
        const __nv_bfloat16* update = nullptr;
        const __nv_bfloat16* extra  = nullptr;
        const float* write_param = nullptr;
        const float* ret_param   = nullptr;
    } pw;
    const bool pb = cfg_.is_gguf;
    const bool dec_q8 = impl_->is_gguf;
    const bool fuse_wr = nc_fuse_wideres_enabled();
    const int pcap = nc_decode_promo_cap(B >= 2);
    impl_->decode_promos_this_step = 0;
    impl_->step_promo_cap = pcap;
    impl_->promo_layer_seen = 0;
    impl_->promo_layer_cursor = (impl_->promo_layer_cursor + pcap) % std::max(1, cfg_.num_moe_layers);
    const int bp_mode = nc_batch_promote_mode();
    const int batch_promo_thresh = (opts_.promote_thresh > 0 && bp_mode > 0)
        ? ((bp_mode == 1) ? (opts_.promote_thresh * T_tot) : opts_.promote_thresh) : 0;

    struct MbGuard {
        NcEngine::Impl* p;
        ~MbGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
    } mb_guard{impl_.get()};
    const bool use_mb = impl_->can_use_decode_mailbox(cfg_, opts_, T_tot, false);
    const uint32_t mb_seq = use_mb ? impl_->arm_decode_mailbox(cfg_, T_tot, batch_promo_thresh) : 0u;
    int mb_moe_idx = 0;

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

        auto flush_pending_write = [&]() {
            if (!pw.active) return;
            const int sp_ww = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
            nc_wide_write(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                          cfg_.wide_max_forget, T_tot, H, R, g.stream, pb);
            impl_->prof.end_gpu(sp_ww, g.stream);
            pw.active = false;
        };
        auto flush_or_fuse_read = [&](const float* read_param, const __nv_bfloat16* norm_w,
                                      __nv_bfloat16* out_buf, uint8_t* out_q8) {
            const int sp_wr = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, g.dev_id, g.stream);
            if (pw.active) {
                nc_wide_write_read_rmsnorm(g.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                           cfg_.wide_max_forget, read_param, norm_w, out_buf,
                                           T_tot, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                pw.active = false;
            } else {
                nc_wide_read_rmsnorm(g.d_streams, read_param, norm_w, out_buf,
                                     T_tot, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
            }
            impl_->prof.end_gpu(sp_wr, g.stream);
        };

        if (gi > 0) {
            auto& gprev = impl_->gpus[(size_t)(gi - 1)];
            size_t sbytes = (size_t)T_tot * R * H * sizeof(float);
            if (impl_->p2p_pair[(size_t)gi]) {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            } else {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            }
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int blk = b0; blk < b1; ++blk) {
            auto& bw = impl_->blocks[(size_t)blk];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            if (spec.ffn == FfnKind::MOE) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
                if (use_mb) {
                    impl_->queue_moe_router_mailbox(g, bw.moe, cfg_, g.d_shortcut, T_tot, sc_q8, mb_moe_idx, mb_seq);
                } else {
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T_tot, sc_q8);
                }
            }

            uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
            flush_or_fuse_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, cfg_, g.d_normed, g.d_mixer_out,
                                           slot_ids, B, attn_q8, V, /*record_hist=*/true);
            } else {
                impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, cfg_, g.d_normed, g.d_mixer_out,
                                           slot_ids, positions, B, attn_q8, V);
            }

            pw = {true, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
            if (!fuse_wr) flush_pending_write();

            if (spec.ffn == FfnKind::DENSE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                const int sp_df = impl_->prof.begin_gpu(Impl::ProfStage::DenseFfn, g.dev_id, g.stream);
                const bool fused_df = nc_fuse_ffn_enabled() && dec_q8 && ffn_q8 != nullptr &&
                                      g.d_act_q8_out != nullptr && nc_qtype_is_kquant(bw.dense.w2.qtype) &&
                                      nc_kquant_linear_relu2_q8(ffn_q8, bw.dense.w1, g.d_act_q8_out, T_tot, cfg_.clamp_scale, g.stream);
                if (fused_df) {
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_tot, g.d_fp8_deq, g.stream,
                              g.d_act_q8_out, g.d_act_q8_out, g.fp8_deq_elems);
                } else {
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_tot, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_tot * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_tot, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                }
                impl_->prof.end_gpu(sp_df, g.stream);
                pw = {true, g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                if (!fuse_wr) flush_pending_write();
            } else if (spec.ffn == FfnKind::MOE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                flush_or_fuse_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, T_tot, ffn_q8);
                if (use_mb) {
                    impl_->queue_moe_routed_mailbox(g, bw.moe, cfg_, g.d_routed_out, T_tot, mb_moe_idx++, mb_seq);
                } else {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T_tot,
                                                 opts_.shortcut_overlap, batch_promo_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T_tot, stats_, moe_plan);
                }
                pw = {true, g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
                if (!fuse_wr) flush_pending_write();
            }
        }
        if (gi + 1 < n_gpus) flush_pending_write();
    }

    auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    uint8_t* head_q8 = (dec_q8 && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    {
        const int sp_ro = impl_->prof.begin_gpu(Impl::ProfStage::WideRes, gl.dev_id, gl.stream);
        if (pw.active) {
            nc_wide_write_read_rmsnorm(gl.d_streams, pw.update, pw.extra, pw.write_param, pw.ret_param,
                                       cfg_.wide_max_forget, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                                       T_tot, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
            pw.active = false;
        } else {
            nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit, gl.d_final_norm_w, gl.d_final_h,
                                 T_tot, H, R, cfg_.norm_eps, gl.stream, pb, head_q8);
        }
        impl_->prof.end_gpu(sp_ro, gl.stream);
    }

    const int sp_lm = impl_->prof.begin_gpu(Impl::ProfStage::LmHead, gl.dev_id, gl.stream);
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, T_tot, gl.d_fp8_deq, gl.stream, head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    impl_->prof.end_gpu(sp_lm, gl.stream);

    // Hand ownership of in-flight decode mailbox to step_batch_spec_impl so verification shares 1 single stream sync!
    if (use_mb) mb_guard.p = nullptr;
    return true;
}

bool NcEngine::step_batch_spec_impl(const int* slot_ids, const int* last_tokens, int B, int depth,
                                    const NcSamplingParams* params, std::mt19937_64** rngs,
                                    std::vector<int>* out_tokens_per_slot, std::string& err) {
    if (B <= 0) return true;
    for (int b = 0; b < B; ++b) out_tokens_per_slot[b].clear();
    if (B == 1) {
        return step_mtp_impl(slot_ids[0], last_tokens[0], depth,
                             params ? &params[0] : nullptr,
                             (rngs && rngs[0]) ? rngs[0] : nullptr,
                             out_tokens_per_slot[0], err);
    }

    auto fallback_plain_batch = [&](bool keep_mtp_synced) -> bool {
        int saved_mpos[6] = {};
        if (keep_mtp_synced && impl_->mtp.loaded && impl_->mtp.has_per_slot_cache() && B <= 6) {
            auto& gl = impl_->gpus.back();
            const int H = cfg_.dim;
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            NcCopyRows8 gm{};
            for (int b = 0; b < B; ++b) {
                gm.src_row[b] = slot_ids[b];
                gm.dst_row[b] = b;
            }
            nc_copy_rows_bf16(gl.d_saved_last_h, gl.d_shared_out, gm, B, H, gl.stream);
            impl_->run_mtp_kv_only_batch_slots(gl, cfg_, slot_ids, last_tokens, gl.d_shared_out, B);
            for (int b = 0; b < B; ++b) saved_mpos[b] = impl_->mtp.pos_of(slot_ids[b]);
        }
        int out_ids[6] = {};
        uint64_t seeds[6] = {};
        for (int b = 0; b < B; ++b) {
            seeds[b] = (rngs && rngs[b]) ? (*rngs[b])() : (42ULL + (uint64_t)b);
        }
        bool ok = params
            ? forward_batch_slots_sample(slot_ids, last_tokens, B, params, seeds, out_ids, err)
            : forward_batch_slots(slot_ids, last_tokens, B, out_ids, err);
        if (!ok) return false;
        if (keep_mtp_synced && impl_->mtp.loaded && impl_->mtp.has_per_slot_cache()) {
            for (int b = 0; b < B; ++b) impl_->mtp.set_pos_of(slot_ids[b], saved_mpos[b]);
        }
        for (int b = 0; b < B; ++b) out_tokens_per_slot[b].push_back(out_ids[b]);
        return true;
    };

    const int mode = nc_batch_spec_mode();
    if (B > 4 || mode <= 0) {
        return fallback_plain_batch(false);
    }

    int positions[4] = {};
    int min_rem_ctx = INT_MAX;
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        if (s < 0 || s >= opts_.parallel_slots) {
            err = "step_batch_spec_impl: invalid slot " + std::to_string(s);
            return false;
        }
        for (int j = 0; j < b; ++j) {
            if (slot_ids[j] == s) {
                err = "step_batch_spec_impl: duplicate slot " + std::to_string(s);
                return false;
            }
        }
        const int p = (s == 0) ? cur_pos_ : slot_pos_[(size_t)s];
        if (p + 1 > opts_.max_ctx) {
            err = "step_batch_spec_impl: context overflow on slot " + std::to_string(s);
            return false;
        }
        positions[b] = p;
        min_rem_ctx = std::min(min_rem_ctx, std::max(0, opts_.max_ctx - p - 1));
    }

    const int hist_v_cap = impl_->gdp_hist_slots / B;
    const int t_v_cap    = std::min(8, opts_.max_chunk) / B;
    const int req_d      = (mode == 3) ? std::max(depth, opts_.lookup_max_t) : std::max(0, depth);
    int max_d = std::min({req_d, hist_v_cap - 1, t_v_cap - 1, min_rem_ctx});
    if (mode == 1 || mode == 2) {
        // Measured on RX 7900 XTX + 64 GB/s DDR5: d=1 strictly outperforms d=2 at B=2..4
        max_d = std::min(max_d, 1);
    } else if (mode == 4) {
        max_d = std::min(max_d, (B == 2) ? 2 : 1);
    } else if (mode == 5) {
        max_d = std::min(max_d, (B == 2) ? 3 : 1);
    }

    auto& m = impl_->mtp;
    bool all_mtp_ready = m.loaded && m.has_per_slot_cache() && opts_.mtp_depth > 0 &&
                         !m.moe.is_kquant && m.moe.d_expert_to_slot != nullptr &&
                         m.moe.vram_slots >= cfg_.num_experts_per_tok;
    for (int b = 0; b < B && all_mtp_ready; ++b) {
        const int s = slot_ids[b];
        const int mp = m.pos_of(s);
        const auto& mc = m.cache_of(s);
        if (mp < 0 || (mc.ring_window <= 0 && mp + max_d >= opts_.max_ctx)) {
            all_mtp_ready = false;
        }
    }

    // Sync per-slot suffix drafters and check for zero-cost Lookup proposals
    bool all_lookup_ready = (opts_.lookup_min_match > 0 && max_d > 0);
    int lookup_len[4] = {};
    int32_t lookup_buf[4][7] = {};
    int min_lookup_len = INT_MAX;
    if (opts_.lookup_min_match > 0) {
        const int max_l = std::clamp(opts_.lookup_max_t, 1, std::max(1, max_d));
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            auto* sd = impl_->suffix_of(s);
            if (!sd) { all_lookup_ready = false; continue; }
            impl_->sync_suffix_and_append(s, slot_active_tokens_[(size_t)s], last_tokens[b], cfg_.vocab_size);
            if (max_d > 0) {
                lookup_len[b] = sd->propose(max_l, lookup_buf[b]);
                if (lookup_len[b] <= 0) all_lookup_ready = false;
                else min_lookup_len = std::min(min_lookup_len, lookup_len[b]);
            }
        }
    } else {
        all_lookup_ready = false;
    }

    const bool use_lookup_only = all_lookup_ready &&
        (mode == 3 || !all_mtp_ready || min_lookup_len >= 2);
    if (max_d <= 0) {
        return fallback_plain_batch(mode != 3 && all_mtp_ready);
    }
    if (mode == 3 && !use_lookup_only) {
        return fallback_plain_batch(false);
    }
    if (mode == 1 && !use_lookup_only && impl_->batch_spec_cooldown[B] > 0) {
        impl_->batch_spec_cooldown[B]--;
        return fallback_plain_batch(false);
    }
    if (!use_lookup_only && !all_mtp_ready) {
        if (mode == 1 && m.loaded && m.has_per_slot_cache() && opts_.mtp_depth > 0 &&
            !m.moe.is_kquant && m.moe.d_expert_to_slot != nullptr &&
            m.moe.vram_slots >= cfg_.num_experts_per_tok) {
            // Cooldown ended: re-enable local NoPE 4K MTP ring on any desynced slot for the probe step
            for (int b = 0; b < B; ++b) {
                if (m.pos_of(slot_ids[b]) < 0) claim_mtp_for_slot(slot_ids[b]);
            }
            all_mtp_ready = true;
        } else {
            return fallback_plain_batch(false);
        }
    }

    const auto step_wall0 = impl_->prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const double prev_prof_wall = impl_->prof.total_wall_ms;
    const uint64_t prev_prof_calls = impl_->prof.n_calls;
    const uint64_t prev_prof_toks = impl_->prof.n_tokens;
    nc_kquant_clear_error();

    struct SpecScopeGuard {
        bool& flag;
        explicit SpecScopeGuard(bool& f) : flag(f) { flag = true; }
        ~SpecScopeGuard() { flag = false; }
    } spec_guard(impl_->in_spec_step);

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    int d = 0;
    int draft_ids[4][4] = {};
    int saved_mtp_pos[4] = {-1, -1, -1, -1};
    int spec_ov_cnt[4] = {};
    int spec_ov_log_pos[4][7] = {};

    if (use_lookup_only) {
        d = std::min(max_d, min_lookup_len);
        for (int b = 0; b < B; ++b) {
            if (all_mtp_ready) saved_mtp_pos[b] = m.pos_of(slot_ids[b]);
            for (int j = 0; j < d; ++j) draft_ids[b][j] = (int)lookup_buf[b][j];
        }
    } else {
        d = max_d;
        int max_mtp_need = 0;
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            saved_mtp_pos[b] = m.pos_of(s);
            const auto& mc = m.cache_of(s);
            if (mc.ring_window <= 0) {
                max_mtp_need = std::max(max_mtp_need, saved_mtp_pos[b] + d + 1);
            }
        }
        if (max_mtp_need > 0) {
            if (!impl_->ensure_kv_mapped(std::min(opts_.max_ctx, max_mtp_need), cfg_, opts_, stats_, err)) return false;
        }
        // Gather pre-step saved_last_h for all B slots into gl.d_shared_out (read at start of draft step 0, alias-free)
        NcCopyRows8 gmap{};
        for (int b = 0; b < B; ++b) {
            gmap.src_row[b] = slot_ids[b];
            gmap.dst_row[b] = b;
        }
        nc_copy_rows_bf16(gl.d_saved_last_h, gl.d_shared_out, gmap, B, H, gl.stream);
        int cur_toks[4] = {};
        for (int b = 0; b < B; ++b) cur_toks[b] = last_tokens[b];
        const __nv_bfloat16* cur_h = gl.d_shared_out;
        for (int ds = 0; ds < d; ++ds) {
            const int ov_slot = (ds > 0) ? (ds - 1) : -1;
            if (ds > 0) {
                for (int b = 0; b < B; ++b) {
                    const int s = slot_ids[b];
                    const auto& mc = m.cache_of(s);
                    const int cur_mp = m.pos_of(s);
                    if (mc.ring_window > 0 && cur_mp >= mc.ring_window && spec_ov_cnt[b] < 7) {
                        spec_ov_log_pos[b][spec_ov_cnt[b]++] = cur_mp;
                    }
                }
            }
            int step_drafts[4] = {};
            if (!impl_->run_mtp_batch_slots_draft(gl, cfg_, slot_ids, cur_toks, cur_h, B,
                                                  gl.d_final_h, ov_slot, step_drafts, stats_, ds > 0)) {
                // Restore MTP positions before falling back
                for (int b = 0; b < B; ++b) m.set_pos_of(slot_ids[b], saved_mtp_pos[b]);
                return fallback_plain_batch(all_mtp_ready);
            }
            for (int b = 0; b < B; ++b) {
                draft_ids[b][ds] = step_drafts[b];
                cur_toks[b]      = step_drafts[b];
            }
            cur_h = gl.d_final_h;
        }
    }

    const int V = 1 + d;
    const int T_tot = B * V;
    int verify_tokens[8] = {};
    for (int b = 0; b < B; ++b) {
        verify_tokens[b * V] = last_tokens[b];
        for (int ds = 0; ds < d; ++ds) verify_tokens[b * V + 1 + ds] = draft_ids[b][ds];
    }

    struct BatchSpecFailGuard {
        NcEngine* eng;
        const int* slots;
        int B;
        bool armed = true;
        ~BatchSpecFailGuard() {
            if (armed) {
                for (int i = 0; i < B; ++i) eng->invalidate_slot(slots[i]);
            }
        }
    } fail_guard{this, slot_ids, B, true};
    struct MbBatchSpecGuard {
        NcEngine::Impl* p;
        ~MbBatchSpecGuard() { if (p && p->mb_in_flight) p->abort_decode_mailbox(); }
    } mb_sguard{impl_.get()};

    if (!forward_batch_verify_impl(slot_ids, positions, verify_tokens, B, V, err)) {
        return false;
    }

    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    bool all_greedy = (params == nullptr);
    if (!all_greedy) {
        all_greedy = true;
        for (int b = 0; b < B; ++b) {
            if (params[b].temp > 0.0f) { all_greedy = false; break; }
        }
    }

    int acc[4] = {};
    if (all_greedy) {
        nc_argmax_f32_batched(gl.d_logits, cfg_.vocab_size, T_tot, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, (size_t)T_tot * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (impl_->mb_in_flight && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
        if (impl_->prof.enabled) impl_->prof.drain_gpu();

        for (int b = 0; b < B; ++b) {
            int a = 0;
            for (int ds = 0; ds < d; ++ds) {
                const int tid = gl.h_argmax_id[b * V + ds];
                if (tid == draft_ids[b][ds]) {
                    out_tokens_per_slot[b].push_back(draft_ids[b][ds]);
                    a++;
                } else {
                    out_tokens_per_slot[b].push_back(tid);
                    break;
                }
            }
            if (a == d) {
                out_tokens_per_slot[b].push_back(gl.h_argmax_id[b * V + d]);
            }
            acc[b] = a;
        }
    } else {
        const int Voc = cfg_.vocab_size;
        constexpr int MAX_CAND = GpuCtx::CAND_MAX;
        const bool gpu_flt_on = nc_gpu_filter_enabled();
        bool slot_greedy[4] = {};
        bool slot_gpu_flt[4] = {};
        bool slot_have_minp[4] = {};
        bool any_gpu_id = false;
        bool any_flt = false;
        for (int b = 0; b < B; ++b) {
            const NcSamplingParams& sp = params[b];
            if (sp.temp <= 0.0f) {
                slot_greedy[b] = true;
                any_gpu_id = true;
                for (int r = 0; r < V; ++r) {
                    const int row = b * V + r;
                    nc_argmax_f32(gl.d_logits + (size_t)row * Voc, Voc,
                                  gl.d_argmax_id + row, gl.d_argmax_val + row, gl.stream);
                }
            } else {
                const bool have_min_p = (sp.min_p > 0.0f && sp.min_p < 1.0f);
                const bool probe_topk = (!have_min_p && sp.top_k > 0 && sp.top_k <= MAX_CAND);
                slot_have_minp[b] = have_min_p;
                if (gpu_flt_on && (have_min_p || probe_topk) && T_tot <= GpuCtx::CAND_BATCH_CAP) {
                    slot_gpu_flt[b] = true;
                    any_flt = true;
                    const float eff_min_p = have_min_p ? sp.min_p : 1e-5f;
                    for (int r = 0; r < V; ++r) {
                        const int row = b * V + r;
                        stats_.sample_filter_calls++;
                        nc_filter_logits_f32(gl.d_logits + (size_t)row * Voc, Voc, sp.temp, eff_min_p,
                                             gl.d_argmax_val + row,
                                             gl.d_cand_cnt + row,
                                             gl.d_cand_val + (size_t)row * MAX_CAND,
                                             gl.d_cand_id  + (size_t)row * GpuCtx::CAND_ID_STRIDE,
                                             MAX_CAND, gl.stream);
                    }
                }
            }
        }
        if (any_gpu_id) {
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_argmax_id, gl.d_argmax_id, (size_t)T_tot * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        }
        if (any_flt) {
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt, gl.d_cand_cnt, (size_t)T_tot * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_val, gl.d_cand_val, (size_t)T_tot * MAX_CAND * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_id,  gl.d_cand_id,  (size_t)T_tot * GpuCtx::CAND_ID_STRIDE * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        }
        if (any_gpu_id || any_flt) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }

        std::string dist_err;
        for (int b = 0; b < B; ++b) {
            if (slot_greedy[b]) {
                int a = 0;
                for (int ds = 0; ds < d; ++ds) {
                    const int tid = gl.h_argmax_id[b * V + ds];
                    if (tid == draft_ids[b][ds]) {
                        out_tokens_per_slot[b].push_back(draft_ids[b][ds]);
                        a++;
                    } else {
                        out_tokens_per_slot[b].push_back(tid);
                        break;
                    }
                }
                if (a == d) out_tokens_per_slot[b].push_back(gl.h_argmax_id[b * V + d]);
                acc[b] = a;
            } else {
                const NcSamplingParams& sp = params[b];
                std::mt19937_64 local_rng(42ULL + (uint64_t)b);
                std::mt19937_64& slot_rng = (rngs && rngs[b]) ? *rngs[b] : local_rng;
                std::vector<int> slot_drafts(draft_ids[b], draft_ids[b] + d);
                auto target_dist = [&](int i, NcSamplingDist& d_out) -> bool {
                    const int row = b * V + i;
                    if (slot_gpu_flt[b] && row >= 0 && row < T_tot) {
                        const int32_t cnt = gl.h_cand_cnt[row];
                        const bool cnt_ok = slot_have_minp[b] ? (cnt > 0 && cnt <= MAX_CAND)
                                                              : (cnt >= sp.top_k && cnt <= MAX_CAND);
                        if (cnt_ok) {
                            stats_.sample_filter_cands_sum += (uint64_t)cnt;
                            std::vector<std::pair<float, int>> cands;
                            cands.reserve((size_t)cnt);
                            const float*   rval = gl.h_cand_val + (size_t)row * MAX_CAND;
                            const int32_t* rid  = gl.h_cand_id  + (size_t)row * GpuCtx::CAND_ID_STRIDE;
                            for (int k = 0; k < cnt; ++k) cands.push_back({rval[k], rid[k]});
                            nc_sampling_dist_from_cands(cands, sp, d_out);
                            return true;
                        }
                        stats_.sample_filter_overflows++;
                        stats_.sample_full_vocab_fallbacks++;
                        impl_->h_spec_logits.resize((size_t)Voc);
                        if (cudaMemcpyAsync(impl_->h_spec_logits.data(), gl.d_logits + (size_t)row * Voc,
                                            (size_t)Voc * sizeof(float), cudaMemcpyDeviceToHost, gl.stream) != cudaSuccess ||
                            cudaStreamSynchronize(gl.stream) != cudaSuccess) {
                            dist_err = "CUDA full-vocab fallback copy failed";
                            return false;
                        }
                        nc_sampling_dist(impl_->h_spec_logits.data(), Voc, sp, d_out);
                        return true;
                    }
                    return build_device_sampling_dist(gl, gl.d_logits + (size_t)row * Voc, Voc, sp, d_out,
                                                      stats_, dist_err, &impl_->h_spec_logits);
                };
                const int a = nc_spec_verify_drafts_dist(slot_drafts, target_dist, slot_rng, out_tokens_per_slot[b]);
                if (a < 0) {
                    if (impl_->mb_in_flight) impl_->abort_decode_mailbox();
                    err = "Batched speculative sampling failed: " + dist_err;
                    return false;
                }
                acc[b] = a;
            }
        }
        if (impl_->mb_in_flight && !impl_->finish_decode_mailbox_step(stats_, err)) return false;
        if (impl_->prof.enabled) impl_->prof.drain_gpu();
    }

    int sum_acc = 0;
    for (int b = 0; b < B; ++b) sum_acc += acc[b];
    if (use_lookup_only) {
        for (int b = 0; b < B; ++b) {
            if (auto* sd = impl_->suffix_of(slot_ids[b])) sd->observe(d, acc[b]);
        }
        stats_.lookup_drafted  += (uint64_t)(B * d);
        stats_.lookup_accepted += (uint64_t)sum_acc;
        stats_.lookup_steps    += (uint64_t)B;
    } else {
        stats_.mtp_drafted  += (uint64_t)(B * d);
        stats_.mtp_accepted += (uint64_t)sum_acc;
        stats_.mtp_steps    += (uint64_t)B;
        const double mean_acc = (double)sum_acc / (double)(B * d);
        impl_->batch_spec_acc_ema[B] = 0.80 * impl_->batch_spec_acc_ema[B] + 0.20 * mean_acc;
        // Hardware-measured DDR5 break-even for T=2B batched spec: >=0.58 at B=2, >=0.62 at B=3..4.
        // When below break-even (CPU misses present), cool down for 24 zero-overhead non-spec steps before re-probing.
        const double break_even = (B == 2) ? 0.58 : 0.62;
        if (mode == 1 && impl_->batch_spec_acc_ema[B] < break_even && stats_.cpu_expert_misses > 0) {
            impl_->batch_spec_cooldown[B] = 24;
        }
    }

    // 1) Commit accepted MTP ring overflow rows (when d > 1 wrapped past ring_window)
    if (!use_lookup_only && all_mtp_ready) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            auto& mc = m.cache_of(s);
            if (spec_ov_cnt[b] <= 0 || mc.ring_window <= 0 || saved_mtp_pos[b] < 0) continue;
            const int final_kept_mp = (acc[b] < d) ? (saved_mtp_pos[b] + acc[b] + 1) : (saved_mtp_pos[b] + acc[b]);
            for (int oi = 0; oi < spec_ov_cnt[b]; ++oi) {
                if (spec_ov_log_pos[b][oi] < final_kept_mp) {
                    nc_dsa_kv_copy_row(mc.k_cache, mc.v_cache, mc.idx_k_cache, mc.idx_k_scale,
                                       spec_ov_log_pos[b][oi] % mc.ring_window,
                                       mc.ring_window + oi,
                                       cfg_.head_dim, cfg_.dsa_head_dim, gl.stream,
                                       mc.kv_type, mc.idx_kv_type);
                }
            }
        }
    }

    // 2) Zero-replay on-device GDP rollback for every slot with acc[b] < d (from its disjoint [b*V + acc[b]] slice!)
    {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        bool any_rb = false;
        for (int b = 0; b < B; ++b) if (acc[b] < d) { any_rb = true; break; }
        if (any_rb) {
            const int sp_rb = impl_->prof.begin_gpu(Impl::ProfStage::MtpRollback, gl.dev_id, gl.stream, true);
            for (int b = 0; b < B; ++b) {
                if (acc[b] >= d) continue;
                const int s = slot_ids[b];
                const int hist_idx = b * V + acc[b];
                for (auto& g : impl_->gpus) {
                    if (g.n_gdp_rb_entries <= 0 || (size_t)s >= g.d_gdp_rb_entries_slot.size() ||
                        g.d_gdp_rb_entries_slot[(size_t)s] == nullptr) continue;
                    cudaSetDevice(g.dev_id);
                    nc_gdp_rollback_batched(g.d_gdp_rb_entries_slot[(size_t)s], g.n_gdp_rb_entries, hist_idx,
                                            q_sz, k_sz, v_sz, s_sz, g.stream);
                }
            }
            impl_->prof.end_gpu(sp_rb, gl.stream);
        }
    }

    // 3) Update logical positions, active tokens, and prefix KV trackers (marking rejected physical KV slots -1)
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const int kept = acc[b] + 1;
        int kv_tags[8] = {};
        for (int j = 0; j < kept; ++j) kv_tags[j] = verify_tokens[b * V + j];
        for (int j = kept; j < V; ++j) kv_tags[j] = -1;
        impl_->prefix_kv_of(s).on_trunk_write(positions[b], kv_tags, V, impl_->checkpoints_of(s));
        slot_pos_[(size_t)s] = positions[b] + kept;
        if (s == 0) cur_pos_ = slot_pos_[0];
        auto& act = slot_active_tokens_[(size_t)s];
        for (int j = 0; j < kept; ++j) act.push_back(verify_tokens[b * V + j]);
    }

    // 4) Single-pass batched KV-only MTP catchup (BEFORE overwriting gl.d_saved_last_h!)
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if (all_mtp_ready) {
        if (!use_lookup_only) {
            int cu_slots[4] = {};
            int cu_toks[4] = {};
            NcCopyRows8 cu_map{};
            int cu_cnt = 0;
            for (int b = 0; b < B; ++b) {
                const int s = slot_ids[b];
                if (acc[b] < d) {
                    m.set_pos_of(s, saved_mtp_pos[b] + acc[b] + 1);
                } else {
                    m.set_pos_of(s, saved_mtp_pos[b] + acc[b]);
                    const auto& mc = m.cache_of(s);
                    if (mc.ring_window > 0 || m.pos_of(s) < opts_.max_ctx) {
                        cu_slots[cu_cnt]         = s;
                        cu_toks[cu_cnt]          = draft_ids[b][d - 1];
                        cu_map.src_row[cu_cnt]   = b * V + (acc[b] - 1);
                        cu_map.dst_row[cu_cnt]   = cu_cnt;
                        cu_cnt++;
                    }
                }
            }
            if (cu_cnt > 0) {
                nc_copy_rows_bf16(gl.d_final_h, gl.d_shared_out, cu_map, cu_cnt, H, gl.stream);
                impl_->run_mtp_kv_only_batch_slots(gl, cfg_, cu_slots, cu_toks, gl.d_shared_out, cu_cnt);
            }
        } else {
            // Lookup path: catchup step 0 from pre-step d_saved_last_h, then accepted draft rows j=0..max_acc-1 from d_final_h
            int cu_slots[4] = {};
            int cu_toks[4] = {};
            NcCopyRows8 cu_map{};
            int cu_cnt = 0;
            int max_acc = 0;
            for (int b = 0; b < B; ++b) {
                const int s = slot_ids[b];
                if (acc[b] > max_acc) max_acc = acc[b];
                const auto& mc = m.cache_of(s);
                if (mc.ring_window > 0 || m.pos_of(s) < opts_.max_ctx) {
                    cu_slots[cu_cnt]       = s;
                    cu_toks[cu_cnt]        = last_tokens[b];
                    cu_map.src_row[cu_cnt] = s;
                    cu_map.dst_row[cu_cnt] = cu_cnt;
                    cu_cnt++;
                }
            }
            if (cu_cnt > 0) {
                nc_copy_rows_bf16(gl.d_saved_last_h, gl.d_shared_out, cu_map, cu_cnt, H, gl.stream);
                impl_->run_mtp_kv_only_batch_slots(gl, cfg_, cu_slots, cu_toks, gl.d_shared_out, cu_cnt);
            }
            for (int j = 0; j < max_acc; ++j) {
                cu_cnt = 0;
                for (int b = 0; b < B; ++b) {
                    if (acc[b] <= j) continue;
                    const int s = slot_ids[b];
                    const auto& mc = m.cache_of(s);
                    if (mc.ring_window > 0 || m.pos_of(s) < opts_.max_ctx) {
                        cu_slots[cu_cnt]       = s;
                        cu_toks[cu_cnt]        = draft_ids[b][j];
                        cu_map.src_row[cu_cnt] = b * V + j;
                        cu_map.dst_row[cu_cnt] = cu_cnt;
                        cu_cnt++;
                    }
                }
                if (cu_cnt > 0) {
                    nc_copy_rows_bf16(gl.d_final_h, gl.d_shared_out, cu_map, cu_cnt, H, gl.stream);
                    impl_->run_mtp_kv_only_batch_slots(gl, cfg_, cu_slots, cu_toks, gl.d_shared_out, cu_cnt);
                }
            }
        }
    }

    // 5) Scatter final accepted trunk hidden state per slot into gl.d_saved_last_h (1 compute-queue launch!)
    {
        NcCopyRows8 sc_map{};
        for (int b = 0; b < B; ++b) {
            sc_map.src_row[b] = b * V + acc[b];
            sc_map.dst_row[b] = slot_ids[b];
        }
        nc_copy_rows_bf16(gl.d_final_h, gl.d_saved_last_h, sc_map, B, H, gl.stream);
    }

    fail_guard.armed = false;

    if (impl_->prof.enabled) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        impl_->prof.drain_gpu();
        const uint64_t total_out = (uint64_t)(B + sum_acc);
        impl_->prof.total_wall_ms = prev_prof_wall +
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_wall0).count();
        impl_->prof.n_calls  = prev_prof_calls + 1;
        impl_->prof.n_tokens = prev_prof_toks + total_out;
    }
    {
        char kq_err[256] = {};
        if (nc_kquant_take_last_error(kq_err, sizeof(kq_err))) {
            err = kq_err;
            return false;
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
