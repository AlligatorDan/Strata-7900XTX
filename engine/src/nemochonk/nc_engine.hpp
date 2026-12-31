// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    int parallel_slots = 1;             // --parallel N: concurrent sequence slots 1..6 (default: 1)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16; // --idx-kv: DSA indexer K cache format (bf16 | q8_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool freeze_eprof = false;          // --freeze-eprof: read-only .eprof (never overwrite on unload)
    bool profile_stages = false;        // --profile-stages: low-perturbation GPU+CPU stage telemetry
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t sample_filter_calls = 0;
    uint64_t sample_filter_overflows = 0;
    uint64_t sample_full_vocab_fallbacks = 0;
    uint64_t sample_filter_cands_sum = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        sample_filter_calls = sample_filter_overflows = sample_full_vocab_fallbacks = sample_filter_cands_sum = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU (legacy total non-expert block+output+cache)
    std::vector<double> kv_state_gib;  // per GPU (legacy scratch + extra slots)
    std::vector<double> weights_gib;   // per GPU: raw GPU dense + MoE-dense + MTP-dense weights
    std::vector<double> dsa_kv_gib;    // per GPU: main DSA K/V + idx_k caches across all slots
    std::vector<double> mtp_kv_gib;    // per GPU: MTP blk DSA KV cache
    std::vector<double> gdp_state_gib; // per GPU: GDP conv/SSM states + rollback history
    std::vector<double> scratch_gib;   // per GPU: shared activation/dequant/staging/indexer scratch
    std::vector<double> bf16_cache_gib;// per GPU: dense BF16 prefill cache
    std::vector<double> runtime_overhead_gib; // per GPU: rocBLAS/cuBLAS/HIP allocator overhead
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int mtp_kv_cap = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
    bool vram_arena_active = false;
    double vram_arena_gib = 0.0;
};

struct NcPrefillSplitParams {
    double t_pcie_us           = 135.0; // Host copy + PCIe H2D + 3.5us repack cost per cold expert (us)
    double t_cpu_read_us       = 60.0;  // DDR5 weight read cost per cold expert on CPU pool (colmajor W2, us)
    double t_cpu_tok_us        = 1.85;  // CPU compute cost per routed token in AVX-512 VNNI + colmajor W2 (us)
    double t_gpu_tok_us        = 0.32;  // GPU WMMA compute cost per routed token (us)
    double t_gpu_base_per_tok  = 0.85;  // Overlapped GPU shared FFN headstart per chunk token (us/tok)
    int    min_gpu_toks        = 10;    // Never PCIe-stage a cold expert with fewer than min_gpu_toks tokens
};

// Partition cold MoE experts between CPU pool (lightest token counts) and PCIe-staged GPU WMMA
// (heaviest token counts) to minimize predicted parallel makespan max(T_cpu, gpu_headstart_us + T_pcie_gpu).
// Returns the number of experts assigned to PCIe-staged GPU (out_is_gpu[i] == true).
inline int nc_plan_cold_expert_split(const std::vector<int>& counts,
                                     const NcPrefillSplitParams& p,
                                     std::vector<uint8_t>& out_is_gpu,
                                     double gpu_headstart_us = 0.0) {
    const size_t M = counts.size();
    out_is_gpu.assign(M, 0u);
    if (M == 0) return 0;

    std::vector<size_t> order(M);
    for (size_t i = 0; i < M; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (counts[a] != counts[b]) ? (counts[a] < counts[b]) : (a < b);
    });

    std::vector<double> cpu_pref(M + 1, 0.0);
    for (size_t i = 0; i < M; ++i) {
        const double c = (double)std::max(0, counts[order[i]]);
        cpu_pref[i + 1] = cpu_pref[i] + p.t_cpu_read_us + c * p.t_cpu_tok_us;
    }
    std::vector<double> gpu_suff(M + 1, 0.0);
    for (size_t i = M; i-- > 0; ) {
        const double c = (double)std::max(0, counts[order[i]]);
        gpu_suff[i] = gpu_suff[i + 1] + p.t_pcie_us + c * p.t_gpu_tok_us;
    }

    // Smallest k such that every expert in [k..M) meets min_gpu_toks
    size_t min_k = 0;
    while (min_k < M && counts[order[min_k]] < p.min_gpu_toks) ++min_k;

    const double base_gpu = std::max(0.0, gpu_headstart_us);
    size_t best_k = M; // default: all CPU
    double best_makespan = std::max(cpu_pref[M], base_gpu);
    for (size_t k = min_k; k <= M; ++k) {
        const double mk = std::max(cpu_pref[k], base_gpu + gpu_suff[k]);
        if (mk < best_makespan) {
            best_makespan = mk;
            best_k = k;
        }
    }
    int n_gpu = 0;
    for (size_t i = best_k; i < M; ++i) {
        out_is_gpu[order[i]] = 1u;
        ++n_gpu;
    }
    return n_gpu;
}


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename T, typename = void>
    struct HasMtpRingSnap : std::false_type {};
    template <typename T>
    struct HasMtpRingSnap<T, std::void_t<decltype(std::declval<const T&>().mtp_ring_rows)>> : std::true_type {};

    template <typename Checkpoint>
    static bool cp_has_mtp_ring_snap(const Checkpoint& cp) noexcept {
        if constexpr (HasMtpRingSnap<Checkpoint>::value) {
            return cp.mtp_ring_rows > 0;
        } else {
            return false;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (cp_has_mtp_ring_snap(c)) return false; // self-contained bounded MTP KV ring snapshot
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    // Invalidate live MTP-KV-backed checkpoints when a bounded MTP KV ring wraps or skips
    // older prefill tokens (self-contained MTP ring snapshots and trunk KV checkpoints remain 100% valid!).
    template <typename CheckpointVec>
    void on_mtp_ring_invalidate(CheckpointVec& checkpoints) {
        mtp_kv_tokens.clear();
        for (auto& c : checkpoints) {
            if (cp_has_mtp_ring_snap(c)) continue;
            c.mtp_pos = -1;
            c.mtp_tokens.clear();
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0) return false;
            if (cp_has_mtp_ring_snap(cp)) return true; // self-contained bounded MTP KV ring snapshot
            if ((int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

// Parse `--serve` GEN `hold=N:ID` (N > 0, ID >= 0). Invalid values leave outputs untouched and return false.
inline bool nc_parse_serve_hold(const std::string& v, int& hold_n, int& hold_id) {
    const size_t colon = v.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= v.size()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        long long val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
            if (val > 2147483647LL) return false;
        }
        out = (int)val;
        return true;
    };
    int hn = -1, hid = -1;
    if (!parse_nonneg(v.substr(0, colon), hn) || !parse_nonneg(v.substr(colon + 1), hid)) return false;
    if (hn <= 0 || hid < 0) return false;
    hold_n = hn;
    hold_id = hid;
    return true;
}

// Maximum speculative drafts (for both MTP and suffix lookup) one verify step may propose without overshooting `cap`
// (`slot_cap(max_new, hold)`). `gen_cnt` tokens have already been emitted, with the last one not yet forwarded; if `k`
// drafts are accepted, the step commits `1 + k` tokens and emits `k` drafts plus 1 bonus token (`gen_cnt + k + 1` total).
// Bounding `k <= cap - gen_cnt - 1` guarantees the engine stops at `gen_cnt == cap` with `cur_pos == prompt + cap - 1`.
inline int nc_serve_max_drafts(int gen_cnt, int64_t cap, int max_drafts_cap = 5) {
    const int64_t rem = cap - (int64_t)gen_cnt;
    if (rem <= 1) return 0;
    return (int)std::min<int64_t>((int64_t)std::max(0, max_drafts_cap), rem - 1);
}
class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0).
    // Note: reset_slot preserves physical KV tracker & checkpoints for prefix reuse;
    // call invalidate_slot() after any failed physical-state mutation to prevent stale checkpoint reuse!
    void reset_state();
    void reset_slot(int slot);
    void invalidate_slot(int slot);
    int  slot_pos(int slot) const;
    int  num_slots() const { return opts_.parallel_slots; }

    // Snapshot current KV+GDP state at slot_pos(slot) into that slot's prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();
    bool save_prefix_checkpoint_slot(int slot);

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);
    int reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err);

    // Find another slot (or its saved checkpoints) matching the longest prefix of token_ids[0..prompt_len-1).
    // Returns matched length (>0) and sets out_src_slot, or 0 and out_src_slot=-1 if none.
    int find_best_slot_prefix_match(const int* token_ids, int prompt_len, int exclude_slot, int& out_src_slot) const;

    // Find the best FREE slot (slot_busy[s] == false) matching the longest reusable prefix of token_ids[0..prompt_len-1).
    // Sets *out_exact_live = true if the best match equals the slot's current live pos (non-destructive continuation),
    // or false if it is a shorter prefix checkpoint (so callers can clone into an empty slot without clobbering an idle chat).
    int find_best_free_slot_prefix_match(const int* token_ids, int prompt_len, const bool* slot_busy,
                                         int& out_slot, bool* out_exact_live = nullptr) const;

    // True iff MTP head is loaded.
    bool mtp_loaded() const;
    // Slot index that currently owns the MTP KV cache (0..num_slots()-1), or -1 if MTP is not loaded.
    int  mtp_owner_slot() const;
    // True iff MTP head is loaded, owned by `slot`, and synchronized (mtp.pos >= 0).
    bool mtp_valid_for_slot(int slot) const;
    // True iff MTP head is loaded, owned by slot 0, and synchronized (mtp.pos >= 0).
    bool mtp_valid_for_slot0() const;
    // Zero-cost dynamic Solo-MTP handoff to `slot`: if `slot` already owns synchronized MTP, keeps
    // its warm KV ring; otherwise transfers ownership to `slot` with a clean local NoPE ring (pos=0).
    bool claim_mtp_for_slot(int slot);

    // Defer Logical VRAM Arena H2D expert refill across consecutive solo prefill slices (n_dec == 0).
    // Always restores dec_scratch immediately between calls (zero KV-page overlap); call
    // release_prefill_scratch_now() (or run any decode step) to burst-refill evicted slots once.
    void set_defer_prefill_release(bool defer);
    void release_prefill_scratch_now();

    // Clone live or checkpointed GDP+DSA prefix [0..prefix_len) from src_slot into dst_slot via GPU D2D copy.
    bool clone_slot_prefix(int dst_slot, int src_slot, int prefix_len, std::string& err);

    // Binary KV+GDP state snapshot save/restore (for instant 512K session resumption across runs).
    bool save_state_snapshot(int slot, const std::string& path, std::string& err);
    bool load_state_snapshot(int slot, const std::string& path, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Prefill or solo decode on a specific sequence slot in [0, num_slots()).
    bool forward_tokens_slot(int slot, const int* token_ids, int T,
                             bool need_full_logits,
                             std::vector<float>* out_last_logits,
                             int* out_greedy_id,
                             std::string& err);

    // Multi-slot batched decode step across B concurrent active slots (1 <= B <= 6).
    // Shares all dense linears, wide-residual ops, MoE weights/groups, and lm_head in one batched pass.
    bool forward_batch_slots(const int* slot_ids, const int* token_ids, int B,
                             int* out_greedy_ids, std::string& err);

    // Multi-slot batched decode with per-slot sampling parameters (temp/top_p/min_p/top_k + per-slot RNG seed).
    bool forward_batch_slots_sample(const int* slot_ids, const int* token_ids, int B,
                                    const NcSamplingParams* params, const uint64_t* seeds,
                                    int* out_ids, std::string& err);

    // Multi-slot batched decode returning full FP32 logits per slot (for parity tests and custom samplers).
    bool forward_batch_slots_logits(const int* slot_ids, const int* token_ids, int B,
                                    std::vector<std::vector<float>>* out_logits,
                                    int* out_greedy_ids, std::string& err);

    // Phase 12C: Multi-slot batched speculative decoding (per-slot Suffix Lookup + batched GPU-only MTP)
    // across B=2..4 concurrent active slots (T_tot = B*(1+d) <= 8 inside the single-submission decode mailbox).
    bool batch_spec_enabled() const;
    bool step_batch_spec_slots(const int* slot_ids, const int* last_tokens, int B, int depth,
                               std::vector<int>* out_tokens_per_slot, std::string& err);
    bool step_batch_spec_slots_sample(const int* slot_ids, const int* last_tokens, int B, int depth,
                                      const NcSamplingParams* params, std::mt19937_64** rngs,
                                      std::vector<int>* out_tokens_per_slot, std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);
    bool forward_and_sample_slot(int slot, const int* token_ids, int T,
                                 float temp, float top_p, float min_p, int top_k,
                                 uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    // Optional cache_keys (length T, strictly disjoint from [0, vocab_size), e.g. >= 0x40000000)
    // tag the written KV positions so multi-turn multimodal requests reuse cached image prefixes.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);
    bool forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                      const int* cache_keys,
                                      bool need_full_logits,
                                      std::vector<float>* out_last_logits,
                                      int* out_greedy_id,
                                      std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                         int max_drafts = -1);
    bool step_mtp_greedy_slot(int slot, int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                              int max_drafts = -1);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err, int max_drafts = -1);
    bool step_mtp_sample_slot(int slot, int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                              std::vector<int>& out_tokens, std::string& err, int max_drafts = -1);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    void reset_stage_profile();
    void print_stage_profile(const char* label) const;
    void pin_host_thread() const noexcept;
    void set_suffix_shadow_codec(void* ctx,
                                 bool (*piece)(void*, int32_t, const char**, size_t*),
                                 bool (*decode)(void*, const int32_t*, size_t, std::string&),
                                 bool (*encode)(void*, const char*, size_t, std::vector<int32_t>&));
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_mtp_impl(int slot, int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err, int max_drafts = -1);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err,
                            bool sync_on_no_out = true,
                            int active_slot = 0);
    bool forward_batch_slots_impl(const int* slot_ids, const int* token_ids, int B,
                                  const NcSamplingParams* params, const uint64_t* seeds,
                                  std::vector<std::vector<float>>* out_logits,
                                  int* out_ids, std::string& err);
    bool forward_batch_verify_impl(const int* slot_ids, const int* positions, const int* verify_tokens,
                                   int B, int V, std::string& err);
    bool step_batch_spec_impl(const int* slot_ids, const int* last_tokens, int B, int depth,
                              const NcSamplingParams* params, std::mt19937_64** rngs,
                              std::vector<int>* out_tokens_per_slot, std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> slot_pos_;
    std::vector<std::vector<int>> slot_active_tokens_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
