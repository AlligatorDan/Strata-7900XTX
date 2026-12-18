// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/mtp.hpp"
#include "strata/core/mtp_geometry_error.hpp"
#include "strata/core/mtp_head_rule.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <vector>
#include "strata/platform/cpu_relax.hpp"

// --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load: with the Strata quant layer (STRATA_OWN_CPU_QUANT) or, as
// before, with ggml-base
#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#define STRATA_MTP_Q4 1
#elif defined(STRATA_NATIVE_EXPERTS)
#include "ggml.h"
#define STRATA_MTP_Q4 1
#endif

#ifdef STRATA_MTP_Q4
namespace {
#if defined(STRATA_OWN_CPU_QUANT)
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    return strata::quant::dequant_row((strata::quant::Type) type, src, dst, n);
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { strata::quant::quantize_q4_0_ref(x, dst, n); }
#else
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    const auto* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) return false;
    t->to_float(src, dst, n);
    return true;
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { ggml_quantize_chunk(GGML_TYPE_Q4_0, x, dst, 0, 1, n, nullptr); }
#endif
}  // namespace
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace strata::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_bind_state(strata::core::QsaState& st);
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
// STRATA_MTP_Q8_SM60=1 (opt-in, with STRATA_Q8_SM60=1): the drafter's own Q8_0 matrices (the draft head's subset,
// the projections) run on the Pascal GEMV too (the drafts differ in rounding only: the Pascal kernel sums in another
// order; the replies do not depend on the drafts)
bool mtp_q8_sm60() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_Q8_SM60");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out, uint64_t max_bytes = 0) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
    if (max_bytes > 0 && (uint64_t) n > max_bytes) n = (long long) max_bytes;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

const char* mtp_ggml_type_name(int t) {
    switch (t) {
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 40: return "NVFP4";
        case 42: return "Q2_0";
        default: return "GGML";
    }
}

bool file_size_bytes(const std::string& path, uint64_t& out_bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0) return false;
    out_bytes = (uint64_t) n;
    return true;
}

}  // namespace

// kDrafterMib (base_mib) is calibrated for Flash-Next (512 S2 Q2_0 experts = 675 MiB + ~325 MiB dense/KV).
constexpr uint64_t kFlashNextS2Bytes = 512ull * 3ull * (2560ull * 640ull * 18ull / 64ull);

int64_t MtpDrafter::reserve_mib(const std::string& rt_dir, int64_t base_mib) {
    if (rt_dir.empty()) return base_mib;
    uint64_t exp_bytes = 0;
    if (!file_size_bytes(rt_dir + "/experts.bin", exp_bytes)) return base_mib;
    if (exp_bytes <= kFlashNextS2Bytes) return base_mib;
    const uint64_t extra_mib = ((exp_bytes - kFlashNextS2Bytes) + (1ull << 20) - 1ull) >> 20;
    return base_mib + (int64_t) extra_mib;
}

namespace { void flush_mtp_profile_and_timing(); }  // defined below with g_mp / g_dt

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    flush_mtp_profile_and_timing();
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (wide_.mem) cudaFree(wide_.mem);
    if (pf_dev_) cudaFree(pf_dev_);
    if (dense4_) cudaFree(dense4_);
    if (owns_weights_) {
        for (const void* k : hc_wmma_keys_) strata::kernels::fused_gr_wmma_pack_unregister(k);
        for (void* p : hc_wmma_allocs_) cudaFree(p);
        if (hc_q8_buf_) cudaFree(hc_q8_buf_);
        for (const void* k : q8_pack_keys_) strata::kernels::native_q8_0_packed_unregister(k);
        for (void* p : q8_pack_allocs_) cudaFree(p);
    }
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (int cp = 0; cp < 2; ++cp)
        for (int s = 0; s < kTreeShapes; ++s)
            for (auto& e : tree_exec_[cp][s]) if (e) cudaGraphExecDestroy(e);
    if (tree_R_) cudaFree(tree_R_);
    if (tree_attn_scratch_) cudaFree(tree_attn_scratch_);
    if (tree_tok_) cudaFree(tree_tok_);
    if (tree_cscratch_) cudaFree(tree_cscratch_);
    if (h_tree_tok_) cudaFreeHost(h_tree_tok_);
    if (h_tree_prob_) cudaFreeHost(h_tree_prob_);
    for (auto& kv : bm_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    bm_graphs_.clear();
    bm_used_.clear();
    if (bm_arena_) cudaFree(bm_arena_);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) cudaFreeHost(h_cparams_);
    if (h_chist_) cudaFreeHost(h_chist_);
    if (h_q_) cudaFreeHost(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense_) {
        for (const auto& t : tensors_)   // the STRATA_MTP_Q8_SM60 registrations first (a no-op for the rest)
            if (t.kind == "q8_0") strata::kernels::native_q8_0_sm60_release(dense_ + t.off);
        cudaFree(dense_);
    }
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (experts_host_) cudaFreeHost(experts_host_);   // the prompt room's host snapshot (the device copy never left)
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) {
        strata::kernels::native_q6_k_unpack(dhead_);
        strata::kernels::native_q8_0_sm60_release(dhead_);
        cudaFree(dhead_);
    }
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    if (d_qsa_sel_) cudaFree(d_qsa_sel_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_force_, h_floor_, h_qsa_floor_,
                     h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_out_, h_bm_prob_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const uint8_t* MtpDrafter::hc_q8(const char* name) const {
    if (hc_q8_buf_ == nullptr) return nullptr;
    for (const auto& e : hc_q8_off_) if (e.first == name) return hc_q8_buf_ + e.second;
    return nullptr;
}

namespace {
bool mtp_hc_q8_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_HC_Q8");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
bool mtp_q8_pack_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_Q8_PACK");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
bool mtp_sh9_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_SH9");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
bool mtp_pipe_minp_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_PIPE_MINP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
uint16_t mtp_f32_to_fp16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
}
void mtp_bf16_to_q8_0(const uint16_t* src, uint8_t* dst, uint64_t n) {
    const uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; ++b) {
        float v[32], amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const uint32_t u = (uint32_t) src[b * 32 + j] << 16;
            std::memcpy(&v[j], &u, 4);
            amax = std::max(amax, std::fabs(v[j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = dst + b * 34;
        const uint16_t hb = mtp_f32_to_fp16(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
    }
}
}  // namespace

bool MtpDrafter::make_hc_q8(const std::vector<uint8_t>& blob, std::string& err) {
    static const char* kNames[] = {
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",
    };
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const char* name : kNames) {
        for (const auto& t : tensors_) {
            if (t.name == name && t.kind == "bf16" && t.cols % 32 == 0) {
                plan.push_back({&t, total});
                total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 34 + 255) & ~255ull;
            }
        }
    }
    if (plan.empty()) return true;
    std::vector<uint8_t> host((size_t) total, 0);
    for (const auto& [t, off] : plan) {
        mtp_bf16_to_q8_0(reinterpret_cast<const uint16_t*>(blob.data() + t->off), host.data() + off,
                         (uint64_t) t->rows * (uint64_t) t->cols);
        hc_q8_off_.push_back({t->name, off});
    }
    if (cudaMalloc((void**) &hc_q8_buf_, (size_t) total) != cudaSuccess ||
        cudaMemcpy(hc_q8_buf_, host.data(), (size_t) total, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "mtp: STRATA_MTP_HC_Q8 upload failed";
        return false;
    }
    vram_ += total;
    uint64_t wmma_bytes = 0;
    if (strata::kernels::fused_gr_wmma_pack_enabled()) {
        for (const auto& [t, off] : plan) {
            if (t->cols % 32 != 0 || t->rows % 16 != 0) continue;
            const size_t wb = strata::kernels::fused_gr_wmma_pack_bytes((int) t->cols, (int) t->rows);
            std::vector<uint8_t> wh(wb);
            strata::kernels::fused_gr_wmma_pack_host(host.data() + off, wh.data(), (int) t->cols, (int) t->rows);
            void* wp = nullptr;
            if (cudaMalloc(&wp, wb) != cudaSuccess || cudaMemcpy(wp, wh.data(), wb, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (wp) cudaFree(wp);
                err = "mtp: STRATA_MTP_HC_Q8 WMMA pack upload failed";
                return false;
            }
            strata::kernels::fused_gr_wmma_pack_register(hc_q8_buf_ + off, wp, (int) t->cols, (int) t->rows);
            hc_wmma_keys_.push_back(hc_q8_buf_ + off);
            hc_wmma_allocs_.push_back(wp);
            wmma_bytes += wb;
        }
        vram_ += wmma_bytes;
    }
    std::fprintf(stderr, "strata mtp: STRATA_MTP_HC_Q8=1 quantized %zu HC matrices (%.1f MiB Q8_0 + %.1f MiB WMMA)\n",
                 plan.size(), (double) total / 1048576.0, (double) wmma_bytes / 1048576.0);
    return true;
}

bool MtpDrafter::make_q8_pack(const std::vector<uint8_t>& blob, std::string& err) {
    uint64_t packed_bytes = 0;
    size_t packed_count = 0;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0 || t.rows <= 0) continue;
        if (!strata::kernels::native_q8_0_packed_eligible((int) t.cols, (int) t.rows)) continue;
        const size_t bytes = (size_t) ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 34);
        std::vector<uint8_t> ph(bytes);
        strata::kernels::native_q8_0_pack_host(blob.data() + t.off, ph.data(), (int) t.cols, (int) t.rows);
        void* dp = nullptr;
        if (cudaMalloc(&dp, bytes) != cudaSuccess || cudaMemcpy(dp, ph.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (dp) cudaFree(dp);
            err = "mtp: STRATA_MTP_Q8_PACK upload failed for " + t.name;
            return false;
        }
        strata::kernels::native_q8_0_packed_register(dense_ + t.off, dp, (int) t.cols, (int) t.rows);
        q8_pack_keys_.push_back(dense_ + t.off);
        q8_pack_allocs_.push_back(dp);
        packed_bytes += bytes;
        ++packed_count;
    }
    vram_ += packed_bytes;
    if (packed_count > 0)
        std::fprintf(stderr, "strata mtp: STRATA_MTP_Q8_PACK=1 packed %zu Q8_0 matrices (+%.1f MiB)\n",
                     packed_count, (double) packed_bytes / 1048576.0);
    return true;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

// --mtp-q4: every Q8_0 tensor of dense.bin as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const std::vector<uint8_t>& blob, std::string& err) {
#ifdef STRATA_MTP_Q4
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0) continue;
        plan.push_back({&t, total});
        total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 18 + 255) & ~255ull;
    }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    for (const auto& [t, off] : plan) {
        row.resize((size_t) t->cols);
        const uint64_t in_row = (uint64_t) (t->cols / 32) * 34, out_row = (uint64_t) (t->cols / 32) * 18;
        for (int64_t r = 0; r < t->rows; ++r) {
            if (!mtp_to_float(GGML_Q8_0, blob.data() + t->off + (uint64_t) r * in_row, row.data(), t->cols)) { err = "mtp: --mtp-q4 cannot read a Q8_0 projection"; return false; }
            mtp_quant_q4_0(row.data(), host.data() + off + (uint64_t) r * out_row, t->cols);
        }
        q4_off_.push_back({t->name, off});
    }
    if (cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) { err = "mtp: the Q4_0 projections do not fit"; return false; }
    cudaMemcpy(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice);
    vram_ += total;
    std::fprintf(stderr, "strata mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", plan.size(), (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)
bool MtpDrafter::make_q4_head(std::string& err) {
#ifdef STRATA_MTP_Q4
    const int64_t N = g_->n_embd;
    if (N % 32 != 0) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
    const size_t in_row = head_->row_bytes(), out_row = (size_t) (N / 32) * 18;
    std::vector<uint8_t> src((size_t) n_dvocab_ * in_row), dst((size_t) n_dvocab_ * out_row);
    if (cudaMemcpy(src.data(), dhead_, src.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "mtp: reading the draft head"; return false; }
    std::vector<float> row((size_t) N);
    for (int64_t r = 0; r < n_dvocab_; ++r) {
        if (!mtp_to_float(head_->type(), src.data() + (size_t) r * in_row, row.data(), N)) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
        mtp_quant_q4_0(row.data(), dst.data() + (size_t) r * out_row, N);
    }
    // the Q4_0 rows replace the subset in place (the buffer holds the wider of the two rows: bind, mtp_draft_head_row_cap)
    if (cudaMemcpy(dhead_, dst.data(), dst.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: writing the draft head"; return false; }
    dhead_type_ = GGML_Q4_0;
    std::fprintf(stderr, "strata mtp: --mtp-q4: draft head over %lld tokens as Q4_0 (%.1f MiB read per step, was %.1f)\n",
                 (long long) n_dvocab_, (double) dst.size() / 1048576.0, (double) src.size() / 1048576.0);
    return true;
#else
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) window; (void) shared;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    if (!strata::metal_engine::mtp_load(rt_dir, max_t, err)) return false;
    strata::metal_engine::mtp_bind_state(st_);   // the parked conversation's draft K/V is the window's own buffers
    return true;
#endif
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    // (the draft layer's kernels support up to kVerifyMaxT linear windows on wide builds)
    if (max_t < 1 || max_t > strata::kernels::kVerifyMaxT) { err = "mtp: max_t out of range"; return false; }
    if (shared != nullptr) {
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        experts_ = shared->experts_;
        hc_q8_buf_ = shared->hc_q8_buf_;
        hc_q8_off_ = shared->hc_q8_off_;
        native_experts_ = shared->native_experts_;
        expert_layout_ = shared->expert_layout_;
        expert_blob_bytes_ = shared->expert_blob_bytes_;
        tensors_ = shared->tensors_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // ---- the index and the dense weights
    if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        uint64_t dense_trim = 0;
        if (strata::core::halo_q4_active()) {
            // MtpDrafter reads token_embd.weight and output.weight from the main model's WeightTable/NativeHead,
            // never from dense.bin: skip any unused tail copies to save ~1,037 MiB of VRAM/MALL and load time.
            uint64_t used_end = 0;
            bool has_unused_tail = false;
            for (const auto& t : tensors_) {
                if (t.name != "token_embd.weight" && t.name != "output.weight")
                    used_end = std::max<uint64_t>(used_end, t.off + t.bytes);
            }
            if (used_end > 0) {
                for (const auto& t : tensors_) {
                    if ((t.name == "token_embd.weight" || t.name == "output.weight") && t.off >= used_end)
                        has_unused_tail = true;
                }
                if (has_unused_tail) {
                    dense_trim = used_end;
                    tensors_.erase(std::remove_if(tensors_.begin(), tensors_.end(),
                                                  [used_end](const Tensor& t) {
                                                      return (t.name == "token_embd.weight" || t.name == "output.weight") &&
                                                             t.off >= used_end;
                                                  }),
                                   tensors_.end());
                }
            }
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob, dense_trim)) { err = "mtp: cannot read dense.bin"; return false; }
        const cudaError_t alloc = cudaMalloc((void**) &dense_, blob.size());
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        cudaMemcpy(dense_, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        vram_ += blob.size();
        if (q4_ && !make_q4_dense(blob, err)) return false;
        if (mtp_hc_q8_env() && !make_hc_q8(blob, err)) return false;
        if (!q4_ && mtp_q8_pack_env() && !make_q8_pack(blob, err)) return false;
    }
    // ---- the 512 routed experts, one blob each (legacy S2 Q2_0 unless rt_dir/experts.txt declares native GGUF)
    if (shared == nullptr) {
        native_experts_ = false;
        expert_layout_ = strata::kernels::NativeExpertLayout{};
        expert_blob_bytes_ = strata::kernels::cpu::BLOB;
        if (std::ifstream em(rt_dir + "/experts.txt"); em) {
            std::string fmt;
            int gu_type = -1, d_type = -1;
            int64_t f_ne = 0, f_embd = 0, f_ff = 0;
            uint64_t f_blob = 0;
            std::string line;
            while (std::getline(em, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream is(line);
                std::string k;
                is >> k;
                if (k == "format") is >> fmt;
                else if (k == "gu_type") is >> gu_type;
                else if (k == "d_type") is >> d_type;
                else if (k == "n_expert") is >> f_ne;
                else if (k == "n_embd") is >> f_embd;
                else if (k == "n_ff") is >> f_ff;
                else if (k == "blob_bytes") is >> f_blob;
            }
            if (fmt == "native") {
                if ((f_ne > 0 && f_ne != g.n_expert) || (f_embd > 0 && f_embd != g.n_embd) || (f_ff > 0 && f_ff != g.n_ff)) {
                    err = "mtp: experts.txt geometry does not match the model (sidecar " +
                          mtp_geometry_text(f_ne, f_embd, f_ff) + "; model " +
                          mtp_geometry_text(g.n_expert, g.n_embd, g.n_ff) + ")";
                    return false;
                }
                if (!strata::kernels::native_expert_supported(gu_type, d_type, g.n_embd, g.n_ff)) {
                    err = "mtp: unsupported native expert format (gu_type=" + std::to_string(gu_type) +
                          ", d_type=" + std::to_string(d_type) + ")";
                    return false;
                }
                expert_layout_ = strata::kernels::native_expert_layout(gu_type, d_type, g.n_embd, g.n_ff);
                if (f_blob > 0 && f_blob != expert_layout_.bytes) {
                    err = "mtp: experts.txt blob_bytes (" + std::to_string(f_blob) + ") does not match layout (" +
                          std::to_string(expert_layout_.bytes) + ")";
                    return false;
                }
                native_experts_ = true;
                expert_blob_bytes_ = expert_layout_.bytes;
            } else if (!fmt.empty() && fmt != "s2") {
                err = "mtp: unknown experts.txt format: " + fmt;
                return false;
            }
        }
        const uint64_t bytes = (uint64_t) g.n_expert * expert_blob_bytes_;
        uint64_t actual_bytes = 0;
        if (!file_size_bytes(rt_dir + "/experts.bin", actual_bytes)) { err = "mtp: cannot open experts.bin"; return false; }
        if (actual_bytes != bytes) {
            err = "mtp: experts.bin size mismatch (got " + std::to_string(actual_bytes) + " B, expected " +
                  std::to_string(bytes) + " B" + (native_experts_ ? "" : "; missing experts.txt?") + ")";
            return false;
        }
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        strata::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        vram_ += bytes;
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }
    // STRATA_MTP_Q8_SM60=1: the projections on the Pascal GEMV (--batch's shared drafters read the same pointers), as
    // packed copies like the main model's: the prompt path's draft_kv reads four of them in the GGUF layout (MMQ);
    // --mtp-q4 reads its Q4_0 copies instead
    if (shared == nullptr && dense4_ == nullptr && mtp_q8_sm60()) {
        int packed = 0;
        uint64_t packed_bytes = 0;
        for (const char* n : required)
            for (const auto& t : tensors_)
                if (t.name == n && t.kind == "q8_0" &&
                    strata::kernels::native_q8_0_sm60_pack_quiet(dense_ + t.off, (int) t.cols, (int) t.rows,
                                                                 ("MTP " + t.name).c_str())) {
                    ++packed;
                    packed_bytes += t.bytes;   // a copy is the same 34 bytes per 32 values
                }
        vram_ += packed_bytes;
        if (packed > 0)
            std::fprintf(stderr, "strata mtp: %d of %zu projections on the Pascal Q8_0 GEMV (STRATA_MTP_Q8_SM60=1, %.1f "
                                 "MiB more VRAM)\n", packed, sizeof(required) / sizeof(required[0]),
                         (double) packed_bytes / 1048576.0);
    }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    if (const char* mw = std::getenv("STRATA_MTP_WINDOW"); mw != nullptr && mw[0] != '\0') {
        window = std::atoll(mw);
        std::fprintf(stderr, "strata mtp: STRATA_MTP_WINDOW=%lld\n", (long long) window);
    }
    if (strata::core::halo_q4_fast() && window <= 0 && max_cells > 4096) window = 4096;
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : 0;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    // The MTP drafter has no QSA indexer (`with_indexer = false`), so skip allocating the full `idx_pooled` table
    // even in non-ring (resident, ring = -1 fallback, or STRATA_KV_RING_OFF) layouts.
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring, false);
    if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring, false) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring, false);
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring, false) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_state_zero(st_, g, nullptr);
    cudaDeviceSynchronize();
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    if (floor_on_ && !mapped(64, (void**) &h_floor_, (void**) &m_floor_)) { err = "mtp: the window floor does not fit"; return false; }
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(T * (uint64_t) cap_);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(native_experts_ ? (uint64_t) strata::kernels::native_q8_1_bytes((int) N, (int) T)
                                                  : T * (N / 32) * 34);
        hit_xs_ = native_experts_ ? nullptr : b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(
            native_experts_ ? (uint64_t) strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)
                            : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        sh_g_ = b.take<float>(T);
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        top_scratch_ = b.take<uint8_t>(strata::kernels::row_top_prob_scratch_bytes((int) T));
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
    cudaMemset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    {
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
        cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    }
    // --pipeline-windows 2 (the forcing graphs): the chain shares its card with stage 1's windows and the next launch
    // on stage 0 waits for it, so its stream gets the highest priority there (STRATA_MTP_PRIORITY=0: the default)
    bool prio = false;
#if !defined(STRATA_USE_HIP)
    int prio_hi = 0;
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // (HIP, Metal: the default priority)
    static const bool hi_prio = [] { const char* v = std::getenv("STRATA_MTP_PRIORITY"); return v == nullptr || std::atoi(v) != 0; }();
    int prio_lo = 0;
#ifdef STRATA_Q4_OPT
    const bool want_hi_prio = (force_on_ || strata::core::q4_opt_enabled()) && hi_prio;
#else
    const bool want_hi_prio = force_on_ && hi_prio;
#endif
    if (want_hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
        prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    cudaGetLastError();
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 elsewhere opt-in, =0 off): the draft stream at the
    // highest priority.  ROCm hands out hardware queues per priority (GPU_MAX_HW_QUEUES per level), so the drafter gets a
    // queue of its own: its round no longer waits behind the commit graph that the verifier's stream launched just before
    // it (the commit is only needed by the next window, and now runs beside the draft).  R9700, UD-Q4_K_XL: draft wall
    // 5.8 -> 3.5 ms a window (notes-latency.md).
    {
        static strata::core::PerDeviceFlag<> gfx12_dev;   // per card (#4431): the drafter of each stage asks for its own card
        const char* prio_env = std::getenv("STRATA_MTP_HIP_PRIO");
        int prio_dev = 0;
        if (cudaGetDevice(&prio_dev) != cudaSuccess) (void) cudaGetLastError();
        const bool hip_prio = (prio_env != nullptr && *prio_env != 0)
            ? std::atoi(prio_env) != 0
            : (strata::core::halo_q4_active() || gfx12_dev.get(prio_dev, [](int d) {
                  cudaDeviceProp prop{};
                  return cudaGetDeviceProperties(&prop, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
              }));
        int lo = 0, hi = 0;
        if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(STRATA_USE_HIP)
    bool side_ok = prio && cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    if (!side_ok) {
        (void) cudaGetLastError();
        side_ok = cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) == cudaSuccess;
    }
    if (!side_ok ||
        cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: streams";
        return false;
    }
#else
    // HIP keeps the shared expert on cs_, so nothing uses this branch stream, and #1240 stopped creating it and its two
    // events (an R9700 lost prompt speed with them after the first request).  On gfx103x the stream's existence alone
    // makes prompts read faster: RX 6800, Windows, STRATA_HIP_PROMPT_F16=1, a 7.9K-token prompt at 798-808 tok/s
    // with it and 584-596 without, all of it in the prompt path's "wait copy" phase (3,081 -> 75 ms); the two events
    // change nothing.  So gfx103x creates the stream and no other HIP card does.  STRATA_MTP_SIDE_STREAM=1 / =0 forces
    // either.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        bool on = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                  std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
        if (const char* v = std::getenv("STRATA_MTP_SIDE_STREAM"); v != nullptr && *v != 0) on = std::atoi(v) != 0;
        if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
    }
#endif
    {
        static const bool sparse_kv_env = [] {
            const char* v = std::getenv("STRATA_MTP_SPARSE_KV");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (sparse_kv_env) {
            void *hqf = nullptr, *mqf = nullptr;
            if (cudaMalloc((void**) &d_qsa_sel_, 2064 * sizeof(int32_t)) == cudaSuccess &&
                mapped(2 * sizeof(int32_t), &hqf, &mqf)) {
                h_qsa_floor_ = (int32_t*) hqf;
                m_qsa_floor_ = (int32_t*) mqf;
                h_qsa_floor_[0] = 0;
                h_qsa_floor_[1] = 0;   // 0 = no handed-off QSA selection -> dense fallback
                (void) cudaMemset(d_qsa_sel_, 0, 2064 * sizeof(int32_t));
                mtp_sparse_kv_on_ = true;
                if (const char* e = std::getenv("STRATA_MTP_SPARSE_K"); e && e[0])
                    mtp_sparse_k_ = std::clamp(std::atoi(e), 32, 1024);
                if (const char* e = std::getenv("STRATA_MTP_LOCAL_WIN"); e && e[0])
                    mtp_local_win_ = std::clamp(std::atoi(e), 64, 2048);
                // Guard against overflowing ident_ row capacity (cap_) when STRATA_MTP_WINDOW is small.
                if (cap_ > 0 && mtp_sparse_k_ + mtp_local_win_ > (int) cap_) {
                    mtp_local_win_ = std::min(mtp_local_win_, std::max(64, (int) cap_ / 2));
                    mtp_sparse_k_ = std::max(0, std::min(mtp_sparse_k_, (int) cap_ - mtp_local_win_));
                }
                std::fprintf(stderr, "strata mtp: QSA-sparse attention active (STRATA_MTP_SPARSE_KV=1: sparse<=%d + local=%d cells, cap=%lld)\n",
                             mtp_sparse_k_, mtp_local_win_, (long long) cap_);
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "strata mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) vram_ / 1048576.0);
    } else {
        const double exp_bytes_d = (double) g.n_expert * (double) expert_blob_bytes_;
        const std::string fmt_desc = native_experts_
            ? std::string("native ") + mtp_ggml_type_name(expert_layout_.gu_type) + "/" + mtp_ggml_type_name(expert_layout_.d_type)
            : std::string("Q2_0 S2");
        std::fprintf(stderr, "strata mtp: draft layer loaded (%s), %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     fmt_desc.c_str(), (double) vram_ / 1048576.0, exp_bytes_d / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? (exp_bytes_d + (double) tensors_.back().off) / 1048576.0 / files_s : 0.0);
    }
    return true;
}

namespace {
// STRATA_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}
}  // namespace

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// STRATA_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (cudaMemcpy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dhead_ != nullptr ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

// ---- the prompt room (see the header): the 512 experts leave the device while a prompt is read, and come back
uint64_t MtpDrafter::experts_bytes() const {
    if (!owns_weights_ || g_ == nullptr || experts_ == nullptr) return 0;   // a shared drafter's experts are the owner's
    return (uint64_t) g_->n_expert * expert_blob_bytes_;
}

bool MtpDrafter::experts_lend(std::string& err) {
    const uint64_t bytes = experts_bytes();
    if (bytes == 0) { err = "mtp: the 512 experts are not this drafter's to lend"; return false; }
    if (experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    if (chain_live_) { err = "mtp: a chain is in flight"; return false; }
    if (experts_host_ == nullptr) {
        // taken once and kept: the room opens and closes around every long prompt, and a second read of experts.bin
        // (675 MiB) per prompt is what this avoids
        if (cudaMallocHost(&experts_host_, (size_t) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: the 512 experts have no room in pinned host memory (they stay the decode's)";
            return false;
        }
        experts_host_bytes_ = bytes;
    }
    // The block stays in VRAM, where it is: the prompt path's room slots ARE these bytes (set_ring_room_base), so
    // this snapshot is what they are worth again once the prompt has read over them.
    if (cudaMemcpy(experts_host_, experts_, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: copying the 512 experts to host memory failed (they stay the decode's)";
        return false;
    }
    experts_lent_ = true;
    return true;
}

bool MtpDrafter::experts_reclaim(std::string& err) {
    if (!experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    // IN PLACE: the address is the one the round and step graphs were captured with, so there is nothing to drop
    if (cudaMemcpy(experts_, experts_host_, (size_t) experts_host_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: copying the 512 experts back failed";
        return false;
    }
    experts_lent_ = false;
    return true;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    uint64_t bytes = head_logits_ ? 0 : (uint64_t) max_t_ * (uint64_t) n_vocab * sizeof(float);
    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env()) {
        if (FILE* f = std::fopen(vocab_file().c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fclose(f);
            if (size >= 4 && size % 4 == 0) bytes += (uint64_t) (size / 4) * head_row_bytes + (uint64_t) size;
        }
    }
    // coupled draft sampling (STRATA_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    return bytes;
}

bool MtpDrafter::draft_head_view(const NativeHead* head, const std::string& vocab_path, DraftHeadView& out) const {
    if (head == nullptr || head != head_ || dhead_ == nullptr || dvocab_ == nullptr || !owns_draft_head_ || !dhead_plain_) return false;
    if (dhead_type_ != head->type() || vocab_path != vocab_file()) return false;
    if (head->device() >= 0 && head->device() != device_) return false;
    if (dvocab_host_.size() != (size_t) n_dvocab_) return false;
    out.rows = dhead_;
    out.vocab_dev = dvocab_;
    out.vocab_host = &dvocab_host_;
    out.n = n_dvocab_;
    out.type = dhead_type_;
    return true;
}

bool MtpDrafter::setup_coupled(std::string& err) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "strata mtp: STRATA_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (cudaMalloc((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != cudaSuccess ||
        cudaMalloc((void**) &cring_, ring) != cudaSuccess || cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    if (spec_prob_env() &&
        !mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
        err = "mtp: the draft distributions' buffer does not fit";
        return false;
    }
    cudaMemset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    if (dhead_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
        cudaMemcpy(sub.data(), dvocab_, sub.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < sub.size(); ++i)
            if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
        if (cudaMalloc((void**) &dinv_, inv.size() * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        cudaMemcpy(dinv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        vram_ += inv.size() * sizeof(int32_t);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mtp: coupled setup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    coupled_ok_ = true;
    if (spec_prob_env())
        std::fprintf(stderr, "strata mtp: probabilistic draft acceptance on (STRATA_SPEC_PROB): sampled requests draft by "
                             "sampling the draft head's distribution over %lld tokens; %s\n", (long long) nv,
                     spec_gate_pick()
                         ? "pick gate: masked mu offers, min(1, p/mu) acceptance and (p-mu)+ rejection/NULL residuals"
                         : "top gate (compatibility): q offers, min(1, p/q) acceptance and (p-q)+ rejection residuals");
    else
        std::fprintf(stderr, "strata mtp: coupled draft sampling on (STRATA_SPEC_COUPLED): sampled requests draft with the "
                             "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f && sp.temperature >= spec_min_temp();
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "strata mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"arabic", 49318, "English, code and the Arabic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "strata mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its strata-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "strata mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (head_logits_ == nullptr &&
        cudaMalloc((void**) &head_logits_, (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    if (shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        owns_draft_head_ = false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr && shared == nullptr && !full_head_env()) {
        std::vector<uint8_t> raw;
        bool have_vocab = read_file(vocab_file(), raw) && raw.size() >= 4 && raw.size() % 4 == 0;
        const bool force_mtp_sub = std::getenv("STRATA_RDNA23_MTP_SUB") != nullptr &&
                                   std::getenv("STRATA_RDNA23_MTP_SUB")[0] == '1';
        if (!have_vocab && n_vocab_ >= 200000 &&
            strata::core::rdna23_active_for(device_) && (!strata::core::rdna23_exact() || force_mtp_sub) &&
            std::getenv("STRATA_RDNA23_NO_MTP_SUB") == nullptr) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (1600ull << 20)) {
                const int64_t prefix_n = strata::core::rdna23_device_card(device_) == strata::core::Rdna23Card::Rx7900Xt
                    ? int64_t(49152) : int64_t(32768);
                const int64_t tail_start = std::min<int64_t>(248000, n_vocab_);
                const int64_t p_end = std::min<int64_t>(prefix_n, tail_start);
                const int64_t n_tok = p_end + (n_vocab_ - tail_start);
                const int64_t row_bytes = (int64_t) head->row_bytes();
                const int64_t head_cap = strata::core::mtp_draft_head_row_cap(row_bytes, g_->n_embd, q4_head_);
                const uint64_t need_bytes = (uint64_t) n_tok * ((uint64_t) head_cap + 4ull);
                if (n_tok > 0 && free_b > need_bytes + (1536ull << 20)) {
                    std::vector<int32_t> v_ids;
                    v_ids.reserve((size_t) n_tok);
                    for (int32_t i = 0; i < (int32_t) p_end; ++i) v_ids.push_back(i);
                    for (int32_t i = (int32_t) tail_start; i < (int32_t) n_vocab_; ++i) v_ids.push_back(i);
                    raw.resize(v_ids.size() * sizeof(int32_t));
                    std::memcpy(raw.data(), v_ids.data(), raw.size());
                    have_vocab = true;
                    std::fprintf(stderr, "strata mtp: STRATA_RDNA23=1 BPE prefix draft head (%lld tokens, %.1f MiB)\n",
                                 (long long) n_tok, (double) need_bytes / 1048576.0);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        if (have_vocab) {
            n_dvocab_ = (int64_t) (raw.size() / 4);
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            // #5841: --mtp-q4 head/all rewrites the subset as Q4_0 rows in place; a head in IQ4_XS has the narrower row, so the buffer takes the wider one
            const int64_t head_cap = strata::core::mtp_draft_head_row_cap(row_bytes, g_->n_embd, q4_head_);
            if (cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess ||
                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * head_cap)) != cudaSuccess) {
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            dvocab_host_.resize((size_t) n_dvocab_);
            std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
            const int head_dev = head->device();
            if (head->cpu_split_active()) {
                if (!head->gather_rows(dvocab_host_.data(), n_dvocab_, device_, dhead_, err)) return false;
            } else if (head_dev >= 0 && head_dev != device_) {
                // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                // gathered where the head is and the subset copied over once
                void* tmp = nullptr;
                int32_t* dv = nullptr;
                bool ok_x = true;
                {
                    const OnDevice on_head(head_dev);
                    ok_x = cudaMalloc((void**) &tmp, (size_t) (n_dvocab_ * row_bytes)) == cudaSuccess &&
                           cudaMalloc((void**) &dv, raw.size()) == cudaSuccess &&
                           cudaMemcpy(dv, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    if (ok_x) {
                        strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dv, n_dvocab_,
                                                     (uint8_t*) tmp, nullptr);
                        ok_x = cudaDeviceSynchronize() == cudaSuccess;
                    }
                }
                ok_x = ok_x && cudaMemcpy(dhead_, tmp, (size_t) (n_dvocab_ * row_bytes), cudaMemcpyDeviceToDevice) == cudaSuccess;
                {
                    const OnDevice on_head(head_dev);
                    if (tmp) cudaFree(tmp);
                    if (dv) cudaFree(dv);
                }
                if (!ok_x) { err = "mtp: the draft head's rows could not be copied from the head's card"; return false; }
            } else {
                strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, nullptr);
            }
            cudaDeviceSynchronize();
            vram_ += (uint64_t) (n_dvocab_ * head_cap) + raw.size();
            std::fprintf(stderr, "strata mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * row_bytes) / 1048576.0);
            dhead_type_ = head->type();
            dhead_plain_ = !q4_head_;
            if (q4_head_ && !make_q4_head(err)) return false;
            if (dhead_type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) {   // STRATA_Q6_PACKED=1
                dhead_plain_ = false;
                strata::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                  "MTP draft head");
            }
            // STRATA_MTP_Q8_SM60=1: the subset on the Pascal GEMV like the main head, but packed in place - nothing but
            // record_rest's native_mmvq reads it (the prompt path never does), and a copy would cost its size again
            if (dhead_type_ == GGML_Q8_0 && owns_draft_head_ && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34 &&
                strata::kernels::native_q8_0_sm60_pack_in_place(dhead_, (int) g_->n_embd, (int) n_dvocab_,
                                                                "MTP draft head"))
{
                dhead_plain_ = false;
                std::fprintf(stderr, "strata mtp: the draft head on the Pascal Q8_0 GEMV (STRATA_MTP_Q8_SM60=1)\n");
            }
        }
    }
    if (q4_head_ && dhead_ == nullptr) {
        // (#4333: a warning, not a refusal - the setup config of some machines passes --mtp-q4 all, and a pack without a subset
        // used to start; drafting then runs over the full head, as it always did)
        std::fprintf(stderr, "strata mtp: --mtp-q4 head/all has no effect: it requantizes the draft head's subset, and none is installed "
                             "(rt/draft_vocab.bin or --mtp-draft-vocab FILE is absent or empty, or STRATA_MTP_FULL_HEAD=1 excludes it); "
                             "drafting runs over the full head. Install a subset (tools/draft_vocab.py) to use it\n");
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err)) return false;
    return true;
}

// STRATA_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with STRATA_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() {
        const char* e = std::getenv("STRATA_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || d != nullptr) return;
        if (cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8);
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) strata::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost);
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "strata mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// STRATA_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on HIP; counts on CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
    if (std::getenv("STRATA_VERIFY_NODES") == nullptr || graph == nullptr) return;
#if defined(STRATA_GPU_METAL)
    (void) what;    // Metal has no graph nodes to list
#else
#if defined(STRATA_USE_HIP)
    using NodeT = hipGraphNode_t;
    using NodeTypeT = hipGraphNodeType;
#define MTP_GET_NODES hipGraphGetNodes
#define MTP_NODE_TYPE hipGraphNodeGetType
#else
    using NodeT = cudaGraphNode_t;
    using NodeTypeT = cudaGraphNodeType;
#define MTP_GET_NODES cudaGraphGetNodes
#define MTP_NODE_TYPE cudaGraphNodeGetType
#endif
    size_t nn = 0;
    MTP_GET_NODES(graph, nullptr, &nn);
    std::vector<NodeT> nodes(nn);
    MTP_GET_NODES(graph, nodes.data(), &nn);
    std::vector<std::pair<std::string, int>> kinds;
    for (NodeT nd : nodes) {
        NodeTypeT ty;
        MTP_NODE_TYPE(nd, &ty);
        std::string name = "type" + std::to_string((int) ty);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
#elif defined(STRATA_USE_HIP)
        if (ty == hipGraphNodeTypeKernel) name = "kernel";
#else
        if (ty == cudaGraphNodeTypeKernel) name = "kernel";
#endif
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
#undef MTP_GET_NODES
#undef MTP_NODE_TYPE
    std::fprintf(stderr, "strata mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#endif
}

bool mtp_qfuse_hc_on() {
    static const int env = [] {
        // only STRATA_QFUSE_HC (not STRATA_QFUSE, which the gfx1151 table sets): the draft layer's q8_1 images from the hyper-connection
        // read were run on gfx1201 only (#3264), so every other target keeps the separate quantize unless asked
        if (const char* v = std::getenv("STRATA_QFUSE_HC")) return std::atoi(v) != 0 ? 1 : 0;
        return -1;
    }();
    if (env >= 0) return env != 0;
#if defined(STRATA_USE_HIP)
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                       strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool mtp_fuse_head_gr_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_MTP_FUSE_HEAD_GR")) return std::atoi(v) != 0;
        if (const char* v = std::getenv("STRATA_FUSE_HEAD_GR")) return std::atoi(v) != 0;
#if defined(STRATA_USE_HIP)
        if (strata::core::halo_q4_active()) return true;   // the Strix Halo switch (both forms): on by default there; the fused_gr_supported() test stays at the call sites
#endif
#ifdef STRATA_Q4_OPT
        return strata::core::q4_opt_enabled();
#else
        return false;
#endif
    }();
    return on;
}

bool mtp_head_mix_multi_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1); the gfx12 table sets it
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active();
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}
}  // namespace

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    if (!record_front(T, full ? step_row0 : -1 - step_row0, cs, err)) return false;
    return !full || record_rest(step_row0, cs, err);
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        g_mp.stamp(1, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        g_mp.stamp(2, cs);
        // ---- the attention hyper-connection
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = false;
        {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        if (!(T >= 2 && wt_k_proj == wt_v_proj &&
              native_mmvq_pair(wt_k_proj, wp_k_proj, wp_v_proj, xq_, kcur_, vcur_, (int) N, (int) (NKV * HD), T, cs))) {
            native_mmvq(wt_k_proj, wp_k_proj, xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
            native_mmvq(wt_v_proj, wp_v_proj, xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        }
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). STRATA_NO_BATCH_KV_STEP=1 appends per token.
        static const bool no_batch_kv = [] {
            const char* v = std::getenv("STRATA_NO_BATCH_KV_STEP");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope fused (bit-identical to the pair, rope_parity
        // check 6; STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes). K rows of one token
        // are consecutive in `pos`, tokens are NH apart, so a one-token window is the fusable case.
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, pos + t * NH, cs);
            }
        }
        if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with STRATA_KV_ROT=1
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else if (!no_batch_kv)
            kv_append_steps(st_.k_pool, st_.v_pool, st_.page_table, step, 4, kcur_, vcur_, (int) (NKV * HD), T, s, cs,
                            &st_.host);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, cs, &st_.host);
            }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

void MtpDrafter::norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs) {
    using namespace strata::kernels;
    const QsaShapes s = shapes_of(*g_);
    native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;   // this is the 512 experts' only reader
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);   // #783 PR-f
    try {
        // ---- dense attention over every cell
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        // all T tokens' q rows at once (the rows of token t sit at pos[t * NH ..], so row r reads pos[r])
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (mtp_sparse_kv_on_ && d_qsa_sel_ != nullptr && m_qsa_floor_ != nullptr)
            mtp_qsa_sparse_ids(const_cast<int32_t*>(step), T, d_qsa_sel_, 2064, mtp_sparse_k_, mtp_local_win_, ident_, cap_, m_qsa_floor_, cs);
        else if (floor_on_ && m_floor_ != nullptr)   // KVA: the window (or every cell) from the first real draft cell on
            window_ids_floor(const_cast<int32_t*>(step), T, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
        else if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        // STRATA_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ident_, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)))
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = (native_experts_ ? hit_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the 512 resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // the routed experts read hit_xq_
        if (q8_mlp && T == 1) nsw.x_q8_1 = native_experts_ ? hit_xq_ : xq_;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && strata::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr);
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        // the shared expert only reads mixed_ / xq_ and writes shared_: a branch beside the router and the routed
        // experts, joined before the combine (CUDA; HIP keeps one stream: STRATA_MTP_SHARED_BRANCH=0 does too)
        static const bool branch_on = [] {
#if defined(STRATA_USE_HIP)
            return false;
#else
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        const bool use_sh9 = mtp_sh9_env() && native_experts_ && !q4_ &&
                             N == 2048 && g.n_ff == 512 &&
                             nsw.gate_type == GGML_Q8_0 && nsw.up_type == GGML_Q8_0 && nsw.down_type == GGML_Q8_0 &&
                             native_moe_combine_enabled() &&
                             native_expert_sh9_enabled() &&
                             native_expert_sh9_supported(expert_layout_.gu_type, expert_layout_.d_type, N, g.n_ff);
        cudaStream_t sh_cs = cs;
        if (branch_on && !use_sh9) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on && !use_sh9) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        bool sh9_gated = false;
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-10 over all rows - each row bitwise the single-token call) and combines in one
        if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        }
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite 256 x 8 router, one launch for the window (T >= 1)
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            if (use_sh9) {
                sh9_gated = bf16_gemv_fp32_mmvf_multi_aux(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert,
                                                          N, g.n_expert, T, bf16("mlp.shared_expert_gate.weight"),
                                                          sh_g_, 1, cs);
            }
            if (!sh9_gated)
                bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            static const int mtp_moe_k = [] {
                const char* v = std::getenv("STRATA_MTP_MOE_K");
                const int k = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
                if (k > 0 && k < 8)
                    std::fprintf(stderr, "strata mtp: STRATA_MTP_MOE_K=%d (drafter-only top-%d MoE pruning, 0%% target impact)\n", k, k);
                return (k > 0 && k < 8) ? k : 0;
            }();
            if (mtp_moe_k > 0 && mtp_moe_k < (int) K)
                native_router_topk_logits_pruned(logits_, ids_, w_, T, mtp_moe_k, cs);
            else
                native_router_topk_logits(logits_, ids_, w_, T, cs);
        }
#endif
        else {
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_enabled() && g.n_expert == 512 && K == 10) native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        }
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }
        g_mp.stamp(9, cs);
        bool sh9_ran = false;
        if (native_experts_) {
            static const int mtp_moe_k_cap = [] {
                const char* v = std::getenv("STRATA_MTP_MOE_K");
                const int k = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
                return (k > 0 && k < 8) ? k : 0;
            }();
            const int64_t cap_g = (mtp_moe_k_cap > 0 && mtp_moe_k_cap < (int) K)
                                      ? (int64_t) T * mtp_moe_k_cap
                                      : (int64_t) T * K;
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            if (!q8_mlp) native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            if (use_sh9 && sh9_gated) {
                sh9_ran = native_expert_grouped_sh9(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                                    cap_g, (int64_t) T * K, hit_xq_, hit_scratch_, parts_,
                                                    nsw.gate_data, nsw.up_data, nsw.down_data, xq_, shared_, T, cs);
            }
            if (!sh9_ran) {
                native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                      cap_g, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
            }
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (sh9_ran) {
            // shared expert fused into native_expert_grouped_sh9
        } else if (branch_on && !use_sh9) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: STRATA_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (sh9_ran) {
            native_moe_combine_multi_hits_gated(parts_, w_, shared_, sh_g_, y_, N, K, T, cs);
            if (!fuse_head_gr && no_multi_gr)
                for (int t = 0; t < T; ++t)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        } else {
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        }
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        bool q8_head = false;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            // the window's rows in one read (STRATA_HEAD_MIX_MULTI=0 keeps gr_read per row): bitwise the same sums
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        if (!sub && head_->cpu_split_active()) {
            head_->run_cpu_split(xq_, head_logits_, T, cs);
        } else {
            native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                        (int) nv, T, cs);
        }
        g_mp.stamp(14, cs);
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr)   // STRATA_SPEC_PROB: a draw from q with its own stream, and q's list for the verifier
                spec_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            else
                coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            return true;
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_HIP_GFX906)
        static const bool fuse_pick_env = [] {
#if defined(STRATA_USE_HIP)
            const char* v = std::getenv("STRATA_MTP_FUSE_PICK_HIP");
            return v != nullptr && std::atoi(v) != 0;
#else
            const char* v = std::getenv("STRATA_MTP_FUSE_PICK");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
#if defined(STRATA_USE_HIP)
        if (T == 1 && select_j_ >= 0 && fuse_pick_env && arg_scratch_ != nullptr) {
#else
        if (T == 1 && select_j_ >= 0 && strata::core::q4_opt_enabled() && fuse_pick_env && arg_scratch_ != nullptr) {
#endif
            mtp_greedy_select_prob(head_logits_, (int) nv, sub ? dvocab_ : nullptr,
                                   R_, HC * N, row_ + 1, Rin_, out_ids_, probs_,
                                   tok_, m_out_, select_j_, m_prob_, arg_scratch_, cs);
            fused_select_done_ = true;
            g_mp.stamp(15, cs);
        } else
#endif
        {
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    cudaGraphExec_t got = nullptr;   // (a failed instantiate leaves nothing in the member)
    const cudaError_t ie = ce != cudaSuccess ? ce : cudaGraphInstantiate(&got, graph, 0);
    if (ie != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ie);   // the status that failed
        return false;
    }
    exec = got;
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp); only a warm-up,
    // so a failure (no VRAM left) is cleared and the first launch uploads it
    if (cudaGraphUpload(exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) (void) cudaGetLastError();
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.init();   // (its allocation before the capture)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1; the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head;
    // the draft round's seven inputs in one launch (STRATA_MTP_MULTI_COPY=0 keeps the separate copies)
    const MappedCopy in[7] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, 2 * T * NH},
                              {row_, m_row_, 2}, {Rin_, window_R_, T * HCN}, {step_ + ra * 4, m_step_ + ra * 4, 4},
                              {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
    copy_from_mapped_multi(in, 7, cs_);
    ok = record_front(T, 0, cs_, err);
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        select_j_ = coupled ? -1 : 0;
        fused_select_done_ = false;
        ok = record_rest(ra, cs_, err);
        coupled_rec_ = false;
        select_j_ = -1;
    }
    if (ok && !fused_select_done_) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
    fused_select_done_ = false;
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    g_mp.init();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                              {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
    copy_from_mapped_multi(in, 2, cs_);
    coupled_rec_ = coupled;
    coupled_j_ = j;
    select_j_ = coupled ? -1 : j;
    fused_select_done_ = false;
    g_mp.base = j < kMpGraphs ? j : -1;
    bool ok = record_forward(1, row, cs_, err);
    coupled_rec_ = false;
    select_j_ = -1;
    if (ok && !fused_select_done_) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
    fused_select_done_ = false;
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    cudaStreamSynchronize(cs_);
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    const OnDevice on_device(device_);
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) cudaFree(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (cudaMalloc((void**) &pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (STRATA_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// STRATA_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP's default
static bool prefill_per_group_sync() {
    static const bool v = [] {
        if (const char* e = std::getenv("STRATA_MTP_PREFILL_SYNC")) return std::atoi(e) != 0;
#if defined(STRATA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
    const OnDevice on_device(device_);
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (n <= 0) return true;
    // the records' pinned upload slots too (#1996's ring grows a slot at its first larger upload: a pinned free and
    // allocation, which take the driver's lock)
    if (!pf_ring_.reserve((size_t) (n * per_row) * sizeof(int32_t)))
        std::fprintf(stderr, "strata mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    if (pf_cap_ >= n * per_row) return true;
    if (pf_dev_) cudaFree(pf_dev_);
    pf_dev_ = nullptr;
    pf_cap_ = 0;
    if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap_ = n * per_row;
    return true;
}

// STRATA_MTP_PREFILL_WIDE=<rows> (opt-in; 32..512, a multiple of 8): the prompt pass's K/V for whole groups of that many
// rows.  The same layer front as record_front(T, row0 < 0) - the same norms, hyper-connection read (in slices of 8), rope and K/V
// append - but the four Q8_0 projections (fc_embedding, fc_hidden, k_proj, v_proj) run on the int8 tile kernels (native_i8_dense_down:
// the activations staged once a tile and reused by its weight rows) instead of native_mmvq, whose multi-column kernel reads every
// column's activations again for every output row (8 columns a pass: 9 x the weight bytes; measured: 2.0 us a row against 0.39 at
// 256 rows).  Same quantization grid (Q8_0 weights, 32-value activation blocks at +-127), the activation scale in FP32 instead of
// FP16 and one float step per 32 values instead of per 8: the K/V differ from the narrow pass at rounding level (measured: rel. rms
// 2.1e-4 per projection), so drafts can differ; the target tokens do not depend on the drafts.  No graph: a group is ~25 launches.
// Rows it does not take (before the first whole group it needs: none; the tail short of a group) are left to the narrow pass:
// *done = the rows from the front this call covered (skipped ones included).  Declines (returns true, *done = 0) for --mtp-q4, a
// shape the tile kernels do not cover, or when its buffers do not fit.
bool MtpDrafter::prefill_wide(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t first_needed, int64_t* done,
                              std::string& err) {
    using namespace strata::kernels;
    *done = 0;
    static const int want = [] {
#if defined(STRATA_GPU_METAL)
        return 0;   // no int8 tile kernels in the Metal build (metal/src/engine/stubs_i8.cpp)
#else
        const char* v = std::getenv("STRATA_MTP_PREFILL_WIDE");
        int w = v != nullptr ? std::atoi(v) : 0;
        if (w <= 0) return 0;
        w = std::max(32, std::min(512, w)) / 8 * 8;
        return w;
#endif
    }();
    if (want <= 0 || wide_.off) return true;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, KVN = NKV * HD;
    const QsaShapes s = shapes_of(g);
    int wt[4];
    const void* wp[4] = {wq("fc_embedding.weight", wt[0]), wq("fc_hidden.weight", wt[1]), wq("self_attn.k_proj.weight", wt[2]),
                         wq("self_attn.v_proj.weight", wt[3])};
    const int W = want;
    if (wide_.w == 0) {
        const bool shape_ok = N % 128 == 0 && KVN % 128 == 0 && wt[0] == GGML_Q8_0 && wt[1] == GGML_Q8_0 && wt[2] == GGML_Q8_0 &&
                              wt[3] == GGML_Q8_0 && wp[0] && wp[1] && wp[2] && wp[3];
        const uint64_t Wu = (uint64_t) W, fl = Wu * N * 4 + Wu * HC * N * 3 + Wu * (uint64_t) g.hc_lr + Wu * HC * 2 + Wu * KVN * 2;
        const uint64_t ints = Wu + Wu * 4 + Wu * NH + 2 + 2 + 2 + Wu * HC + 4;
        const uint64_t imgb = Wu * HC * (uint64_t) (N / 32) * 36 + 256;
        const uint64_t total = fl * 4 + ints * 4 + 64 + imgb + 4096;
        if (!shape_ok || cudaMalloc((void**) &wide_.mem, (size_t) total) != cudaSuccess) {
            (void) cudaGetLastError();
            wide_.mem = nullptr;
            wide_.off = true;
            std::fprintf(stderr, "strata mtp: STRATA_MTP_PREFILL_WIDE=%d not taken (%s); the prompt pass stays on the narrow groups\n", W,
                         shape_ok ? "its buffers do not fit" : "the projections are not Q8_0 at a covered shape");
            return true;
        }
        uint8_t* q = wide_.mem;
        auto take = [&](uint64_t bytes) { uint8_t* r = q; q += (bytes + 63) & ~63ull; return r; };
        wide_.gp = (unsigned long long*) take(4 * 8);
        wide_.emb = (float*) take(Wu * N * 4); wide_.en = (float*) take(Wu * N * 4); wide_.e2 = (float*) take(Wu * N * 4);
        wide_.mixed = (float*) take(Wu * N * 4);
        wide_.hn = (float*) take(Wu * HC * N * 4); wide_.h2 = (float*) take(Wu * HC * N * 4); wide_.R = (float*) take(Wu * HC * N * 4);
        wide_.lo = (float*) take(Wu * (uint64_t) g.hc_lr * 4); wide_.rs = (float*) take(Wu * HC * 4); wide_.inj = (float*) take(Wu * HC * 4);
        wide_.kc = (float*) take(Wu * KVN * 4); wide_.vc = (float*) take(Wu * KVN * 4);
        wide_.tok = (int32_t*) take(Wu * 4); wide_.step = (int32_t*) take(Wu * 16); wide_.pos = (int32_t*) take(Wu * NH * 4);
        wide_.gs_t = (int32_t*) take(8); wide_.gs_th = (int32_t*) take(8); wide_.ng = (int32_t*) take(8); wide_.to = (int32_t*) take(16);
        wide_.ed = (int32_t*) take(Wu * HC * 4);
        wide_.img = take(imgb);
        const unsigned long long gp[4] = {(unsigned long long) (uintptr_t) wp[0], (unsigned long long) (uintptr_t) wp[1],
                                          (unsigned long long) (uintptr_t) wp[2], (unsigned long long) (uintptr_t) wp[3]};
        const int32_t gs_t[2] = {0, W}, gs_th[2] = {0, (int32_t) (W * HC)}, one = 1;
        std::vector<int32_t> ed((size_t) (W * HC));
        for (size_t i = 0; i < ed.size(); ++i) ed[i] = (int32_t) i;
        if (cudaMemcpy(wide_.gp, gp, sizeof gp, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.gs_t, gs_t, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.gs_th, gs_th, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.ng, &one, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.ed, ed.data(), ed.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mtp prefill (wide): the group tables did not upload";
            return false;
        }
        wide_.w = W;
        std::fprintf(stderr, "strata mtp: STRATA_MTP_PREFILL_WIDE=%d: the prompt pass builds its K/V in groups of %d rows, the Q8_0 projections on "
                             "the int8 tile kernels (%.1f MiB of buffers on CUDA%d; drafts are not bit-identical to the narrow pass)\n",
                     W, W, (double) total / 1048576.0, device_);
    }
    // the rows: skip what the window never reaches, then whole groups; the tail is the narrow pass's
    const int64_t a = std::min<int64_t>(n, std::max<int64_t>(0, first_needed - cell0));
    const int64_t groups = (n - a) / W;
    if (groups <= 0) { *done = a >= n ? n : 0; return true; }
    static const int tm_env = [] { const char* v = std::getenv("STRATA_MTP_PREFILL_WIDE_TM"); return v != nullptr ? std::atoi(v) : 0; }();
    const int tm_t = tm_env > 0 ? tm_env : (W >= 512 ? 8 : 4), tm_th = tm_env > 0 ? tm_env : (W * HC >= 512 ? 8 : 4);
    // every group's records, alive until the sync below (a pageable async copy may read them late)
    const int64_t rows = groups * W, per_row = 1 + 4 + NH;
    std::vector<int32_t> rec((size_t) (rows * per_row));
    int32_t* tk = rec.data();
    int32_t* stp = tk + rows;
    int32_t* ps = stp + 4 * rows;
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t cell = cell0 + a + i;
        tk[i] = next_tokens[a + i];
        stp[i * 4 + 0] = (int32_t) cell;
        stp[i * 4 + 1] = (int32_t) (cell + 1);
        stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
        stp[i * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) ps[i * NH + h] = (int32_t) cell;
    }
    const WeightRef* we = wt_->find("token_embd.weight");
    if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
    const int64_t HCN = HC * N;
    cudaStream_t cs = cs_;
    try {
        for (int64_t gi = 0; gi < groups; ++gi) {
            const int64_t r0 = gi * W;
            const float* Rin = R_rows + (size_t) (a + r0) * HCN;
            if (cudaMemcpyAsync(wide_.tok, tk + r0, (size_t) W * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(wide_.step, stp + r0 * 4, (size_t) W * 16, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(wide_.pos, ps + r0 * NH, (size_t) (W * NH) * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = std::string("mtp prefill (wide): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // ---- the two input branches
            if (const NativeEmbed* ne = native_embed()) {
                ne->gather_dev(wide_.tok, W, wide_.emb, cs);
            } else {
                const auto* codes = (const uint8_t*) we->data;
                const auto* scales = (const float*) (codes + we->codes_bytes);
                const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
                embedding_gather_dev(codes, scales, offsets, wide_.tok, W, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                     (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), wide_.emb, cs);
            }
            native_qsa_rms_norm_weighted(wide_.emb, f32("pre_fc_norm_embedding.weight"), wide_.en, (int) N, W, EPS, cs);
            native_expert_i8_quantize(wide_.en, W, N, wide_.img, cs);
            native_i8_dense_down(8, N, N, tm_t, wide_.gp + 0, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.e2, cs);
            if (hnorm_stream_)
                native_qsa_rms_norm_grouped(Rin, f32("pre_fc_norm_hidden.weight"), wide_.hn, (int) N, (int) HC, (int) (W * HC), EPS, cs);
            else
                native_qsa_rms_norm_weighted(Rin, f32("pre_fc_norm_hidden.weight"), wide_.hn, (int) (HC * N), W, EPS, cs);
            native_expert_i8_quantize(wide_.hn, W * HC, N, wide_.img, cs);
            native_i8_dense_down(8, N, N, tm_th, wide_.gp + 1, wide_.gs_th, wide_.ng, wide_.ed, W * HC, wide_.img, wide_.to, wide_.h2, cs);
            add_streams_broadcast(wide_.h2, wide_.e2, wide_.R, N, (int) HC, W, cs);
            // ---- the attention hyper-connection, in slices of 8 rows (every row's outputs are its own)
            for (int t0 = 0; t0 < W; t0 += 8) {
                FusedGrArgs fa[kFusedGrMaxT];
                const int nt = std::min(8, W - t0);
                for (int j = 0; j < nt; ++j) {
                    const int t = t0 + j;
                    fa[j].R = wide_.R + (size_t) t * HC * N; fa[j].R_out = wide_.R + (size_t) t * HC * N; fa[j].apply = false;
                    fa[j].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                    fa[j].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                    fa[j].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                    fa[j].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                    fa[j].eps = EPS; fa[j].lo = wide_.lo + t * g.hc_lr; fa[j].rs = wide_.rs + t * HC;
                    fa[j].inject_out = wide_.inj + t * HC; fa[j].mixed = wide_.mixed + (size_t) t * N;
                }
                (void) fused_gr_read_multi(fa, nt, xn_, cs);
            }
            // ---- attention: K/V into the layer's own cache
            native_expert_i8_quantize(wide_.mixed, W, N, wide_.img, cs);
            native_i8_dense_down(8, N, KVN, tm_t, wide_.gp + 2, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.kc, cs);
            native_i8_dense_down(8, N, KVN, tm_t, wide_.gp + 3, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.vc, cs);
            native_qsa_rms_norm_weighted(wide_.kc, f32("self_attn.k_norm.weight"), wide_.kc, (int) HD, (int) (W * NKV), EPS, cs);
            for (int t = 0; t < W; ++t) {
                float* kc = wide_.kc + (size_t) t * KVN;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), wide_.pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, wide_.pos + t * NH, cs);
            }
            if (st_.kv_rot) {
                fwht256_inplace_cuda(wide_.kc, (int64_t) W * NKV, cs);
                fwht256_inplace_cuda(wide_.vc, (int64_t) W * NKV, cs);
            }
            for (int t0 = 0; t0 < W; t0 += 8) {   // (the batched appends were written for a window of up to 8)
                const int nt = std::min(8, W - t0);
                const int32_t* step = wide_.step + t0 * 4;
                const float* kc = wide_.kc + (size_t) t0 * KVN;
                const float* vc = wide_.vc + (size_t) t0 * KVN;
                if (st_.kv_q4)
                    kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, nt, kc, vc, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kc, vc, (int) KVN, nt, s, cs, &st_.host);
                else
                    for (int j = 0; j < nt; ++j)
                        kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + j * 4, kc + (size_t) j * KVN, vc + (size_t) j * KVN, s, cs, &st_.host);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mtp prefill (wide): ") + e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("mtp prefill (wide): ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    wide_.rows_done += rows;
    wide_.groups_done += groups;
    *done = a + rows;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
#if defined(STRATA_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return strata::metal_engine::mtp_prefill(next_tokens, n, cell0, err);
#endif
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = this->first_needed();
    if (n > 0) {   // STRATA_MTP_PREFILL_WIDE: whole wide groups first, the rest below as before
        int64_t wdone = 0;
        if (!prefill_wide(R_rows, next_tokens, n, cell0, first_needed, &wdone, err)) return false;
        if (wdone > 0) {
            R_rows += (size_t) wdone * HCN; next_tokens += wdone; n -= wdone; cell0 += wdone;
            if (n <= 0) { ms_prefill += ms_since(t0); return true; }
        }
    }
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  STRATA_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    const bool per_group_sync = prefill_per_group_sync();
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
        }
        if (pf_ring_.h2d(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= first_needed) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                                cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / 4);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
        }
        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    ms_prefill += ms_since(t0);
    return true;
}

// STRATA_DRAFT_TIMING=1: where a draft round's time goes, from cudaEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() {
        const char* e = std::getenv("STRATA_DRAFT_TIMING");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) { on = false; (void) cudaGetLastError(); return; }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "strata mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "strata mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;

void flush_mtp_profile_and_timing() {
    if (g_dt.on && g_dt.rounds > 0 && (g_dt.rounds % 300) != 0) g_dt.report();
    if (g_mp.on) g_mp.report();
}
}  // namespace

void MtpDrafter::stage_qsa_sel(int64_t p_now) {
    if (!mtp_sparse_kv_on_ || d_qsa_sel_ == nullptr || h_qsa_floor_ == nullptr) return;
    int64_t fl = first_needed();
    if (floor_on_ && h_floor_ != nullptr && *h_floor_ > fl) fl = *h_floor_;
    if (window_ > 0 && p_now > window_ && p_now - window_ > fl) fl = p_now - window_;
    h_qsa_floor_[0] = (int32_t) fl;
    if (qsa_sel_row_ != nullptr && qsa_sel_cap_ > 0) {
        h_qsa_floor_[1] = 1;
        const int cp_n = std::min(qsa_sel_cap_, 2064);
        (void) cudaMemcpyAsync(d_qsa_sel_, qsa_sel_row_, (size_t) cp_n * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
        if (cp_n < 2064)
            (void) cudaMemsetAsync(d_qsa_sel_ + cp_n, 0, (size_t) (2064 - cp_n) * sizeof(int32_t), cs_);
    } else {
        // No verifier selection was handed off (e.g. batch per-slot fallback or CLI first round):
        // signal dense fallback in mtp_qsa_sparse_ids_kernel instead of dropping the middle context.
        h_qsa_floor_[1] = 0;
    }
}

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)
#if defined(STRATA_GPU_METAL)
    {
        if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
        const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), (int64_t) 1 << 30);
        const Clock::time_point t0 = Clock::now();
        const NativeHead::CpuScope cpu_head_scope(head_);
    int n = 0;
        if (!strata::metal_engine::mtp_draft(T, tokens, p, a, max_steps, drafts, probs, min_p, &n, err)) return false;
        for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = n;
        if (result) *result = {n, max_steps};
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    if (!capture_round(T, cp, err)) return false;
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(j, cp, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    stage_qsa_sel(p + T);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    const NativeHead::CpuScope cpu_head_scope(head_);
    int n = 0;
    static const bool greedy_burst_env = [] {
        const char* v = std::getenv("STRATA_MTP_GREEDY_BURST");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static const bool early_stop_env = [] {
        const char* v = std::getenv("STRATA_MTP_EARLY_STOP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool greedy_burst = greedy_burst_env && !early_stop_env && !cp && max_steps > 0 && !g_dt.on && !g_mp.on;
    const bool halo_pipe_minp = strata::core::halo_q4_active() && !early_stop_env && min_p > 0.0f && !cp && !chain_rule_ &&
                                max_steps > 0 && !g_dt.on && !g_mp.on;
    if (((min_p <= 0.0f || halo_pipe_minp) && !chain_rule_ && max_steps > 0) || greedy_burst) {
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int j = 1; j < max_steps; ++j) {
            if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        bool stopped = false;
        for (int j = 0; j + 1 < max_steps; ++j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();   // the token was seen: its probability is read after it (a no-op on x86)
            const int32_t dj = ((volatile int32_t*) h_out_)[j];
            const float pj = ((volatile float*) h_prob_)[j];
            drafts[j] = dj;
            if (probs) probs[j] = pj;
            n = j + 1;
            prefetch_ple(dj);
            if (greedy_burst && chain_rule_) {
                if (!chain_rule_(j, pj)) { stopped = true; break; }
            } else if ((halo_pipe_minp || greedy_burst) && min_p > 0.0f && pj < min_p) {
                stopped = true;
                break;
            }
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!stopped) {
            const int last = max_steps - 1;
            drafts[last] = ((volatile int32_t*) h_out_)[last];
            const float plast = ((volatile float*) h_prob_)[last];
            if (probs) probs[last] = plast;
            prefetch_ple(drafts[last]);
            n = max_steps;
            if (greedy_burst && chain_rule_) (void) chain_rule_(last, plast);
        }
    } else if (mtp_pipe_minp_env() && !early_stop_env && min_p > 0.0f && !chain_rule_ && max_steps >= 2 && !g_dt.on && !g_mp.on) {
        // 1-step lookahead pipeline: always keep 1 next step queued on the GPU while host checks min_p -> 0 inter-step gaps!
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess ||
            cudaGraphLaunch(cp ? step_exec_c_[1] : step_exec_[1], cs_) != cudaSuccess) {
            err = std::string("mtp draft pipe: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");
        auto wait_step_p = [&](int j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();
        };
        wait_step_p(0);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        int queued = 2;   // round (0) and step 1 already launched
        for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
            if (j + 1 < max_steps && queued <= j + 1) {
                if (cudaGraphLaunch(cp ? step_exec_c_[j + 1] : step_exec_[j + 1], cs_) != cudaSuccess) {
                    err = std::string("mtp draft pipe step: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                (void) cudaStreamQuery(cs_);
                queued = j + 2;
            }
            prefetch_ple(drafts[j - 1]);
            wait_step_p(j);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);
        prefetch_ple(drafts[n - 1]);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft pipe sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } else if (max_steps > 0) {
        g_dt.init();
        const bool dt = g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        auto wait_step = [&](int j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();
        };
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        static const int drop_tail = [] { const char* v = std::getenv("STRATA_MTP_DROP_TAIL"); return v ? std::atoi(v) : 0; }();
        static const float min_cum_p = [] { const char* v = std::getenv("STRATA_MTP_MIN_CUM_P"); return v ? (float) std::atof(v) : 0.0f; }();
        float cum_p = pj;
        n = 1;
        if (drop_tail >= 2 && pj < min_p) {
            n = 0;
        } else {
            for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : (pj >= min_p && (min_cum_p <= 0.0f || cum_p >= min_cum_p))); ++j) {
                if (dt) cudaEventRecord(g_dt.eb[j], cs_);
                tl = Clock::now();
                if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                    err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (dt) g_dt.launch_ms += hms(tl);
                if (dt) cudaEventRecord(g_dt.ea[j], cs_);
                (void) cudaStreamQuery(cs_);
                prefetch_ple(drafts[j - 1]);
                tl = Clock::now();
                wait_step(j);
                if (dt) g_dt.waitj_ms += hms(tl);
                drafts[j] = ((volatile int32_t*) h_out_)[j];
                pj = ((volatile float*) h_prob_)[j];
                if (probs) probs[j] = pj;
                cum_p *= pj;
                if (drop_tail >= 1 && (pj < min_p || (min_cum_p > 0.0f && cum_p < min_cum_p))) {
                    break;
                }
                ++n;
            }
        }
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
        if (n > 0) prefetch_ple(drafts[n - 1]);
        const Clock::time_point t_pre_sync = Clock::now();
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) {
            float ms = 0;
            double r = 0, s = 0, gp = 0;
            if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
            for (int j = 1; j < n; ++j) {
                if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
            }
            g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
            g_dt.steps += n - 1; ++g_dt.rounds;
            g_dt.wall_ms += ms_since(t0);
            g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
            if (g_dt.rounds % 300 == 0) g_dt.report();
        }
        if (g_mp.on) {
            g_mp.collect(n);
            if (g_mp.n[0] % 300 == 0) g_mp.report();
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    if (result) *result = {n, max_steps};
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (T < 1 || T > strata::kernels::kVerifyLongT || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    if (a < max_t_) return draft(std::min(T, max_t_), tokens, p, a, drafts, err, probs, min_p, n_drafts, result);
    // the window's rows: the bound buffer, or the rows draft() would stage from
    const float* rows = (src_R_ != nullptr && src_R_ != window_R_) ? src_R_ : window_R_;
    if (rows == nullptr) { err = "mtp: no window rows bound"; return false; }
    // rows 0..a-1 at cells p..p+a-1 (what the round's catch-up writes), queued on the drafter's stream
    if (!prefill(rows, tokens, a, p, err, false)) return false;
    // row a as a one-row round: stage_source_R copies its residual row into the bound buffer's row 0 (row a >= max_t
    // of the same buffer: the two never overlap), after the catch-up above has read row 0 on the same stream
    const float* saved = src_R_;
    src_R_ = rows + (size_t) a * (size_t) (g_->hc * g_->n_embd);
    const bool ok = draft(1, tokens + a, p + a, 0, drafts, err, probs, min_p, n_drafts, result);
    src_R_ = saved;
    return ok;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaMemcpyAsync((void*) window_R_, src_R_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    const OnDevice on_device(device_);
    if (!decode_ready(err)) return false;   // the chain's step graphs read the 512 experts
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    if (round_exec_[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    // every step's cell, staged at once: the ones launched now and the ones chain_extend may add
    for (int j = 1; j < max_t_ - 1; ++j) put(max_t_ + j - 1, p + a + j);
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    stage_qsa_sel(p + T);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    if (head_ != nullptr) head_->wake_cpu();
    bool ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
    if (ok && chain_early_ >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
    for (int j = 1; ok && j < n_out; ++j) {
        ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess;
        if (ok && j < chain_early_) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::chain_extend(int n_out, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_n_ < 1 || n_out <= chain_n_) return true;
    if (!decode_ready(err)) return false;
    if (n_out > max_t_ - 1 || chain_early_ != chain_n_) { err = "mtp: chain arguments out of range"; return false; }
    for (int j = chain_n_; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (!chain_live_) steps_seen_ = chain_n_;   // an ended chain's outputs are all in chain_tok_ (chain_poll)
    bool ok = true;
    if (head_ != nullptr) head_->wake_cpu();
    for (int j = chain_n_; ok && j < n_out; ++j)
        ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess && cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    chain_early_ = n_out;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 16; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the first round's steps read the 512 experts
#if defined(STRATA_GPU_METAL)
    {   // the decode window's row 0 is the residual (the window that just ran)
        (void) R_row;
        std::vector<int32_t> toks((size_t) T, token);
        return draft(1, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
    }
#endif
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
}

// ---- STRATA_BATCH_MTP_FUSED=1: multi-slot batched MTP drafting (opt-in, default off)

bool MtpDrafter::can_draft_slots(const BatchSlotDraft* items, int n_items) const {
#if defined(STRATA_GPU_METAL)
    (void) items; (void) n_items;
    return false;
#else
    if (items == nullptr || n_items < 2 || g_ == nullptr || head_ == nullptr || wt_ == nullptr) return false;
    if (experts_lent_ || chain_live_ || max_t_ < 2 || cell_floor_enabled() || mtp_catchup_all() || top2_env()) return false;
    if (rr_res_ != nullptr) return false;
    constexpr int kBmMaxDrafts = 3;
    const int cap_m = std::min(std::min(max_t_, strata::kernels::kFusedGrMaxT),
                               std::min(strata::kernels::kQsaAttnMaxSlots, 8));
    if (cap_m < 2) return false;
    int sum_cu = 0;
    for (int i = 0; i < n_items; ++i) {
        const BatchSlotDraft& it = items[i];
        const MtpDrafter* sl = it.slot;
        if (sl == nullptr || it.R_rows == nullptr || it.tokens == nullptr || it.out_drafts == nullptr) return false;
        if (it.keep < 1 || it.keep > 4 || it.n_drafts < 1 || it.n_drafts > kBmMaxDrafts || it.pos0 < 0) return false;
        sum_cu += it.keep - 1;
        for (int j = 0; j < i; ++j)
            if (items[j].slot == sl) return false;
        if (sl->device_ != device_ || sl->window_ != window_ || sl->cap_ != cap_ || sl->g_ != g_) return false;
        if (sl->max_t_ < 2 || std::min(sl->max_t_ - 1, sl->max_drafts_) < it.n_drafts) return false;
        if (sl->coupled_active_ || sl->cell_floor_enabled() || sl->chain_live_ || sl->experts_lent_) return false;
        if (sl->rr_res_ != nullptr) return false;
        if (sl->hnorm_stream_ != hnorm_stream_ || sl->q4_ != q4_ || sl->q4_head_ != q4_head_ ||
            sl->native_experts_ != native_experts_) return false;
        if (sl->head_ != head_ || sl->dhead_ != dhead_ || sl->dhead_type_ != dhead_type_ ||
            sl->dvocab_ != dvocab_ || sl->n_dvocab_ != n_dvocab_) return false;
        if (sl->st_.kv_hybrid || st_.kv_hybrid) return false;
        if (sl->st_.kv_rot != st_.kv_rot || sl->st_.kv_q4 != st_.kv_q4 || sl->st_.kv_int8 != st_.kv_int8) return false;
        const int a = it.keep - 1;
        if (sl->st_.max_cells - (it.pos0 + a + it.n_drafts - 1) < 1) return false;
    }
    if (sum_cu > cap_m) return false;
    return true;
#endif
}

bool MtpDrafter::ensure_batch_mtp_buffers(std::string& err) {
    if (bm_ready_) return true;
    const int cap_m = std::min(std::min(max_t_, strata::kernels::kFusedGrMaxT),
                               std::min(strata::kernels::kQsaAttnMaxSlots, 8));
    if (cap_m < 2) { err = "mtp batch: max_t < 2"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t M = (uint64_t) cap_m, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc;
    const uint64_t NH = (uint64_t) g.n_head, FF = (uint64_t) g.n_ff;
    const uint64_t attn_bytes = M * (uint64_t) attn_scratch_floats_ * sizeof(float);
    static const int attn_slots_env = [] {
        const char* v = std::getenv("STRATA_BATCH_MTP_ATTN_SLOTS");
        return v == nullptr || v[0] == '\0' ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    const bool want_attn_slots = attn_slots_env > 0 || (attn_slots_env < 0 && attn_bytes <= 32ull * 1024ull * 1024ull);

    auto cleanup = [&]() {
        if (bm_arena_) { cudaFree(bm_arena_); bm_arena_ = nullptr; }
        void* hs[] = {h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_out_, h_bm_prob_};
        for (void* h : hs) if (h) cudaFreeHost(h);
        h_bm_tok_ = m_bm_tok_ = nullptr;
        h_bm_step_ = m_bm_step_ = nullptr;
        h_bm_pos_ = m_bm_pos_ = nullptr;
        h_bm_out_ = m_bm_out_ = nullptr;
        h_bm_prob_ = m_bm_prob_ = nullptr;
        bm_Rin_cu_ = bm_Rin_acc_ = nullptr;
        bm_tok_ = bm_step_ = bm_pos_ = nullptr;
        bm_sh_gate_ = bm_sh_up_ = bm_sh_g_ = nullptr;
        bm_x_bf16_ = nullptr;
        bm_dummy_inj_ = nullptr;
        bm_attn_scratch_ = nullptr;
    };

    constexpr uint64_t kBmMaxDrafts = 3;
    const bool ok_map = mapped((size_t) (2 * M * 4 + 64), (void**) &h_bm_tok_, (void**) &m_bm_tok_) &&
                        mapped((size_t) ((1 + kBmMaxDrafts) * M * 4 * 4 + 64), (void**) &h_bm_step_, (void**) &m_bm_step_) &&
                        mapped((size_t) ((1 + kBmMaxDrafts) * M * NH * 4 + 64), (void**) &h_bm_pos_, (void**) &m_bm_pos_) &&
                        mapped((size_t) (kBmMaxDrafts * M * 4 + 64), (void**) &h_bm_out_, (void**) &m_bm_out_) &&
                        mapped((size_t) (M * 4 + 64), (void**) &h_bm_prob_, (void**) &m_bm_prob_);
    if (!ok_map) {
        cleanup();
        err = "mtp batch: mapped staging failed";
        return false;
    }

    auto carve = [&](Bump& b) {
        bm_tok_ = b.take<int32_t>(2 * M);
        bm_step_ = b.take<int32_t>((1 + kBmMaxDrafts) * M * 4);
        bm_pos_ = b.take<int32_t>((1 + kBmMaxDrafts) * M * NH);
        bm_Rin_cu_ = b.take<float>(M * HC * N);
        bm_Rin_acc_ = b.take<float>(M * HC * N);
        bm_sh_gate_ = b.take<float>(M * FF);
        bm_sh_up_ = b.take<float>(M * FF);
        bm_sh_g_ = b.take<float>(M);
        bm_x_bf16_ = b.take<uint16_t>(M * N);
        bm_dummy_inj_ = b.take<float>(M * HC);
        bm_attn_scratch_ = want_attn_slots ? b.take<float>(M * (uint64_t) attn_scratch_floats_) : nullptr;
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&bm_arena_, count.used) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        err = "mtp batch: staging buffers do not fit";
        return false;
    }
    cudaMemset(bm_arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) bm_arena_;
    carve(real);
    vram_ += count.used;
    bm_max_t_ = cap_m;
    bm_ready_ = true;
    std::fprintf(stderr, "strata mtp: STRATA_BATCH_MTP_FUSED=1 active (chunk_cap=%d, staging %.2f MiB, attn_slots=%s)\n",
                 bm_max_t_, (double) count.used / 1048576.0, bm_attn_scratch_ != nullptr ? "on" : "per-row");
    return true;
}

bool MtpDrafter::record_front_slots(int T, const int32_t* tok_d, const int32_t* step_d, const int32_t* pos_d,
                                    const float* Rin_d, QsaState* const* states, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp batch: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_d, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_d, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        if (hnorm_stream_)
            native_qsa_rms_norm_grouped(Rin_d, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_d, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = false;
        {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);
        }
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        native_mmvq(wt_k_proj, wp_k_proj, xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(wt_v_proj, wp_v_proj, xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos_d, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + (size_t) t * NKV * HD;
                if (native_rope_enabled())
                    native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos_d + t * NH, cs);
                else
                    rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, states[t]->cos_tab, states[t]->sin_tab,
                                    pos_d + t * NH, cs);
            }
        }
        if (st_.kv_rot) {
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // Each row appends into its own slot's QsaState (grouped into 1 launch when STRATA_BATCH_HIP_GROUPS=1 and all INT8)
        static const bool mtp_kv_groups = [] {
            const char* e = std::getenv("STRATA_BATCH_HIP_GROUPS");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        bool all_q8 = mtp_kv_groups && T >= 2 && T <= kKvAppendMaxGroups;
        for (int t = 0; all_q8 && t < T; ++t) all_q8 = states[t]->kv_int8 && !states[t]->kv_q4;
        if (all_q8) {
            KvAppendQ8Groups kg;
            for (int t = 0; t < T; ++t) {
                QsaState& st = *states[t];
                kg.group[kg.ng++] = {st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.host, t, 1};
            }
            kv_append_q8_groups(kg, step_d, 4, kcur_, vcur_, (int) (NKV * HD), T, s, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                QsaState& st = *states[t];
                if (st.kv_q4)
                    kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                                      vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
                else if (st.kv_int8)
                    kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_d + t * 4,
                                      kcur_ + (size_t) t * NKV * HD, vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
                else
                    kv_append_step(st.k_pool, st.v_pool, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                                   vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mtp batch front: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::record_rest_slots(int T, int32_t* step_d, const int32_t* pos_d, QsaState* const* states,
                                   cudaStream_t cs, std::string& err, int draft_j, bool need_prob) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
    try {
        // ---- batched Q projection + Q norm + RoPE (xq_ already holds mixed_[0..T-1] from Pass 2 record_front_slots)
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_d, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp batch: q split failed";
                return false;
            }
            native_qsa_rms_norm_weighted(qcur_, f32("self_attn.q_norm.weight"), qcur_, (int) HD, (int) (T * NH), EPS, cs);
            if (native_rope_enabled()) {
                native_rope_apply(qcur_, qcur_, (int) (T * NH), (int) HD, (int) s.n_rot, rope_scaling(), pos_d, cs);
            } else {
                for (int t = 0; t < T; ++t)
                    rope_neox_apply(qcur_ + (size_t) t * NH * HD, qcur_ + (size_t) t * NH * HD, (int) NH, (int) HD,
                                    (int) s.n_rot, states[t]->cos_tab, states[t]->sin_tab, pos_d + t * NH, cs);
            }
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);

        // ---- per-slot dense attention (dual-track: fused qsa_decode_attn_slots when available, else sequential per-row on attn_scratch_)
        if (window_ > 0) window_ids(step_d, T, (int) window_, ident_, cap_, cs);
        QsaAttnSlotPools sp{};
        for (int t = 0; t < T; ++t) sp.p[t] = qsa_attn_pools(*states[t]);
        static const bool split_attn = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool fused_attn = !split_attn && bm_attn_scratch_ != nullptr &&
                                qsa_decode_attn_slots(qcur_, sp, ident_, step_d, cap_, s, bm_attn_scratch_, attn_, T, cs);
        if (!fused_attn) {
            for (int t = 0; t < T; ++t) {
                if (!(split_attn && qsa_decode_attn_split(qcur_ + (size_t) t * NH * HD, sp.p[t],
                                                          ident_ + (size_t) t * (size_t) cap_, step_d + t * 4, cap_, s,
                                                          attn_scratch_, (uint64_t) attn_scratch_floats_,
                                                          attn_ + (size_t) t * NH * HD, 1, cs)))
                    qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, sp.p[t], ident_ + (size_t) t * (size_t) cap_,
                                          step_d + t * 4, cap_, s, attn_scratch_, attn_ + (size_t) t * NH * HD, 1, cs);
            }
        }
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);

        // ---- MLP hyper-connection (attention residual write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        }

        // ---- MoE: batched shared expert on side_ + batched router + grouped 512 resident experts across all T*K entries
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && strata::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr);
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        static const bool branch_on = [] {
#if defined(STRATA_USE_HIP)
            return false;
#else
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        const bool use_branch = branch_on && side_ != nullptr && sh_fork_ != nullptr && sh_join_ != nullptr;
        cudaStream_t sh_cs = cs;
        if (use_branch) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp batch: shared expert fork failed";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            if (need_bf16_x) f32_to_bf16_bulk(mixed_, bm_x_bf16_, (int64_t) T * N, sh_cs);
            shared_expert_multi(T, mixed_, bm_x_bf16_, nsw, bf16("mlp.shared_expert_gate.weight"),
                                bm_sh_gate_, bm_sh_up_, bm_sh_g_, shared_, N, g.n_ff, sh_cs,
                                q8_mlp ? (const void*) xq_ : nullptr, 0);
        };
        if (use_branch) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                err = "mtp batch: shared expert join record failed";
                return false;
            }
        }
        if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        }
#ifdef STRATA_Q4_OPT   // qwen4-opt: as in record_rest
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_topk_logits(logits_, ids_, w_, T, cs);
        }
#endif
        else {
            for (int t = 0; t < T; ++t) {
                bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router_enabled() && g.n_expert == 512 && K == 10)
                    native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
                else
                    router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
            }
        }
        if (native_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        if (use_branch) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
                err = "mtp batch: shared expert join wait failed";
                return false;
            }
        } else {
            shared_rows();
        }
        static const bool no_multi_gr = [] {
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (T > 1 && native_moe_combine_enabled()) {
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
        }
        if (!fuse_head_gr) {
            if (no_multi_gr) {
                for (int t = 0; t < T; ++t)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
            } else {
                gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
            }
        }

        // ---- final mixer + batched draft head (1x lm_head weight read for all T slots)
        bool q8_head = false;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = bm_dummy_inj_ + t * HC; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, bm_dummy_inj_ + t * HC, cs);
        }
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        if (!sub && head_->cpu_split_active()) {
            head_->run_cpu_split(xq_, head_logits_, T, cs);
        } else {
            native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                        (int) nv, T, cs);
        }
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp_g;
            sp_g.greedy = true;
            sp_g.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp_g, out_ids_, cs);
        }
        const bool want_prob = need_prob && draft_j == 0;
        if (want_prob) {
            if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
            else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        }
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        int32_t* dst_out = m_bm_out_ + (size_t) draft_j * bm_max_t_;
        if (want_prob) {
            const MappedCopy out_c[2] = {{dst_out, out_ids_, T}, {m_bm_prob_, probs_, T}};
            copy_from_mapped_multi(out_c, 2, cs);
        } else {
            copy_i32_from_mapped(dst_out, out_ids_, T, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("mtp batch rest: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::capture_batch_slots(const std::vector<uintptr_t>& key, int n_cu, QsaState* const* states_cu, int n_acc,
                                     QsaState* const* states_acc, int n_drafts, bool need_prob, cudaGraphExec_t& out_exec,
                                     std::string& err) {
    auto it = bm_graphs_.find(key);
    if (it != bm_graphs_.end()) {
        bm_used_[key] = ++bm_tick_;
        out_exec = it->second;
        return true;
    }
    constexpr size_t kBmGraphLimit = 64;
    if (bm_graphs_.size() >= kBmGraphLimit) {
        auto victim = bm_used_.begin();
        for (auto u = bm_used_.begin(); u != bm_used_.end(); ++u)
            if (u->second < victim->second) victim = u;
        if (cs_) (void) cudaStreamSynchronize(cs_);
        auto gi = bm_graphs_.find(victim->first);
        if (gi != bm_graphs_.end()) {
            if (gi->second) cudaGraphExecDestroy(gi->second);
            bm_graphs_.erase(gi);
        }
        bm_used_.erase(victim);
    }
    using namespace strata::kernels;
    const int64_t NH = g_->n_head;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int M = bm_max_t_;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp batch: begin capture";
        return false;
    }
    const int64_t step_words = n_drafts > 1 ? (int64_t) n_drafts * M * 4 : (int64_t) n_acc * 4;
    const int64_t pos_words = n_drafts > 1 ? (int64_t) n_drafts * M * NH : (int64_t) n_acc * NH;
    if (n_cu > 0) {
        const MappedCopy in[6] = {
            {bm_tok_, m_bm_tok_, n_cu},
            {bm_step_, m_bm_step_, (int64_t) n_cu * 4},
            {bm_pos_, m_bm_pos_, (int64_t) n_cu * NH},
            {bm_tok_ + M, m_bm_tok_ + M, n_acc},
            {bm_step_ + M * 4, m_bm_step_ + M * 4, step_words},
            {bm_pos_ + M * NH, m_bm_pos_ + M * NH, pos_words},
        };
        copy_from_mapped_multi(in, 6, cs_);
    } else {
        const MappedCopy in[3] = {
            {bm_tok_ + M, m_bm_tok_ + M, n_acc},
            {bm_step_ + M * 4, m_bm_step_ + M * 4, step_words},
            {bm_pos_ + M * NH, m_bm_pos_ + M * NH, pos_words},
        };
        copy_from_mapped_multi(in, 3, cs_);
    }
    bool ok = true;
    if (n_cu > 0)
        ok = record_front_slots(n_cu, bm_tok_, bm_step_, bm_pos_, bm_Rin_cu_, states_cu, cs_, err);
    for (int j = 0; ok && j < n_drafts; ++j) {
        const int row_off = (1 + j) * M;
        if (j > 0) {
            if (cudaMemcpyAsync(bm_Rin_acc_, R_, (size_t) n_acc * HCN * sizeof(float), cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "mtp batch: chain residual copy failed";
                ok = false;
                break;
            }
        }
        const int32_t* tok_j = j == 0 ? (bm_tok_ + M) : out_ids_;
        ok = record_front_slots(n_acc, tok_j, bm_step_ + row_off * 4, bm_pos_ + row_off * NH, bm_Rin_acc_, states_acc, cs_, err);
        if (ok)
            ok = record_rest_slots(n_acc, bm_step_ + row_off * 4, bm_pos_ + row_off * NH, states_acc, cs_, err, j, need_prob);
    }
    cudaGraphExec_t exec = nullptr;
    if (!finish_capture(cs_, ok, exec, "batch slots", err)) return false;
    bm_graphs_[key] = exec;
    bm_used_[key] = ++bm_tick_;
    out_exec = exec;
    return true;
}

bool MtpDrafter::draft_slots(const BatchSlotDraft* items, int n_items, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) items; (void) n_items;
    err = "mtp batch: unsupported on Metal";
    return false;
#else
    if (!decode_ready(err)) return false;
    if (!can_draft_slots(items, n_items)) {
        err = "mtp batch: preconditions not met";
        return false;
    }
    const OnDevice on_device(device_);
    if (!ensure_batch_mtp_buffers(err)) return false;

    // Canonicalize order by slot pointer so round-robin slot rotation reuses the exact same captured graphs (<= 16 for 4 slots).
    std::vector<int> order((size_t) n_items);
    for (int i = 0; i < n_items; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return items[a].slot < items[b].slot; });

    const int64_t NH = g_->n_head;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int M = bm_max_t_;
    auto put_step = [&](int row, int64_t cell) {
        h_bm_step_[row * 4 + 0] = (int32_t) cell;
        h_bm_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_bm_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_bm_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_bm_pos_[row * NH + h] = (int32_t) cell;
    };

    static const bool skip_unused_prob = [] {
        const char* f = std::getenv("STRATA_MTP_FUSE_PICK_HIP");
        const char* g = std::getenv("STRATA_BATCH_HIP_GROUPS");
        return (f != nullptr && f[0] != '\0' && f[0] != '0') || (g != nullptr && g[0] != '\0' && g[0] != '0');
    }();

    for (int base = 0; base < n_items; base += M) {
        const int chunk = std::min(M, n_items - base);
        QsaState* states_cu[8] = {};
        QsaState* states_acc[8] = {};
        int cu_items[8] = {};
        int cu_row_off[8] = {};
        int n_cu = 0;
        int n_drafts = 1;
        bool need_prob = !skip_unused_prob;
        for (int i = 0; i < chunk; ++i) {
            const int idx = order[(size_t) (base + i)];
            const BatchSlotDraft& it = items[idx];
            states_acc[i] = &it.slot->kv_state_rw();
            if (it.n_drafts > n_drafts) n_drafts = it.n_drafts;
            if (it.out_prob != nullptr) need_prob = true;
            for (int r = 0; r < it.keep - 1; ++r) {
                cu_items[n_cu] = idx;
                cu_row_off[n_cu] = r;
                states_cu[n_cu] = states_acc[i];
                ++n_cu;
            }
        }
        std::vector<uintptr_t> key;
        key.reserve((size_t) (3 + n_cu + chunk));
        key.push_back((uintptr_t) n_cu | ((uintptr_t) (need_prob ? 1 : 0) << 28));
        key.push_back((uintptr_t) chunk | ((uintptr_t) n_drafts << 16));
        for (int c = 0; c < n_cu; ++c) key.push_back((uintptr_t) states_cu[c]);
        for (int i = 0; i < chunk; ++i) key.push_back((uintptr_t) states_acc[i]);

        cudaGraphExec_t exec = nullptr;
        if (!capture_batch_slots(key, n_cu, states_cu, chunk, states_acc, n_drafts, need_prob, exec, err)) return false;

        const Clock::time_point t0 = Clock::now();
        for (int c = 0; c < n_cu; ++c) {
            const BatchSlotDraft& it = items[cu_items[c]];
            const int r = cu_row_off[c];
            h_bm_tok_[c] = it.tokens[r];
            put_step(c, it.pos0 + r);
        }
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            const int a = it.keep - 1;
            h_bm_tok_[M + i] = it.tokens[a];
            for (int j = 0; j < n_drafts; ++j)
                put_step((1 + j) * M + i, it.pos0 + a + j);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        for (int c = 0; c < n_cu; ++c) {
            const BatchSlotDraft& it = items[cu_items[c]];
            const int r = cu_row_off[c];
            if (cudaMemcpyAsync(bm_Rin_cu_ + (size_t) c * HCN, it.R_rows + (size_t) r * HCN, (size_t) HCN * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = std::string("mtp batch: staging catch-up R failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            const int a = it.keep - 1;
            if (cudaMemcpyAsync(bm_Rin_acc_ + (size_t) i * HCN, it.R_rows + (size_t) a * HCN, (size_t) HCN * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = std::string("mtp batch: staging accepted R failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        const NativeHead::CpuScope cpu_head_scope(head_, chunk);
        if (cudaGraphLaunch(exec, cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamQuery(cs_);

        // Overlap per-slot NVMe PLE prefetch with the batched MTP graph on the GPU
        int32_t ple_prev[8][2] = {};
        SessionState* ple_ss_arr[8] = {};
        auto prefetch_slot_ple = [&](int i, int32_t tok) {
            SessionState* pss = ple_ss_arr[i];
            if (pss == nullptr || tok < 0) return;
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, ple_prev[i], 1, pss->ple.consts, rows16);
            ple_prev[i][0] = ple_prev[i][1];
            ple_prev[i][1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        };
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            SessionState* pss = it.slot->ple_session();
            if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                ple_ss_arr[i] = pss;
                ple_prev[i][0] = pss->ple_prev[0];
                ple_prev[i][1] = pss->ple_prev[1];
                prefetch_slot_ple(i, it.tokens[it.keep - 1]);
            }
        }

        progress_at("mtp batch draft: waiting for the GPU");
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        strata_load_fence();
        const double chunk_ms = ms_since(t0);
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            for (int j = 0; j < n_drafts; ++j) {
                const int32_t dj = ((volatile int32_t*) h_bm_out_)[j * M + i];
                it.out_drafts[j] = dj;
                prefetch_slot_ple(i, dj);
            }
            for (int j = n_drafts; j < it.slot->max_t_ - 1; ++j) it.out_drafts[j] = 0;
            if (it.out_prob != nullptr) *it.out_prob = ((volatile float*) h_bm_prob_)[i];
            it.slot->ms_draft += chunk_ms / (double) chunk;
            ++it.slot->rounds;
        }
    }
    return true;
#endif
}

// ============================================================================
// Exact Coupled MTP Tree Drafting (STRATA_MTP_TREE=1)
// Single-submission graph-captured batched-frontier T=8 tree (0 host waits!).
// ============================================================================
namespace {
struct MtpTreePass {
    int n_nodes = 0;          // frontier width B in [1, 3]
    int node[3] = {};         // tree node indices in [0, 7]
    int child_start[3] = {};  // first child node index in [1, 7]
    int child_n[3] = {};      // number of distinct children B_ch in [1, 4]
};
struct MtpTreeTopo {
    const char* name = "";
    int T = 8;
    int parent[8] = {};
    int depth[8] = {};
    uint32_t anc_mask[8] = {};
    int n_passes = 0;
    MtpTreePass pass[7] = {};
};

const MtpTreeTopo& mtp_tree_topo(int shape_id) {
    static const MtpTreeTopo kTopos[11] = {
        // 0: wide3 (1-3-3-1, T=8, depth 3, ONLY 3 passes!): 0->{1,2,3}, [1->{4,5}, 2->{6}], [4->{7}]
        {"wide3_1-3-3-1", 8,
         {-1, 0, 0, 0, 1, 1, 2, 4},
         { 0, 1, 1, 1, 2, 2, 2, 3},
         { 0, 1u, 1u, 1u, 3u, 3u, 5u, 19u},
         3,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {3, 0, 0}},
             {2, {1, 2, 0}, {4, 6, 0}, {2, 1, 0}},
             {1, {4, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 1: bal4 (1-2-3-1-1, T=8, depth 4, 4 passes): 0->{1,2}, [1->{3,4}, 2->{5}], [3->{6}], [6->{7}]
        {"bal4_1-2-3-1-1", 8,
         {-1, 0, 0, 1, 1, 2, 3, 6},
         { 0, 1, 1, 2, 2, 2, 3, 4},
         { 0, 1u, 1u, 3u, 3u, 5u, 11u, 75u},
         4,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {2, {1, 2, 0}, {3, 5, 0}, {2, 1, 0}},
             {1, {3, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 2: wide4 (1-3-2-1-1, T=8, depth 4, 4 passes): 0->{1,2,3}, [1->{4}, 2->{5}], [4->{6}], [6->{7}]
        {"wide4_1-3-2-1-1", 8,
         {-1, 0, 0, 0, 1, 2, 4, 6},
         { 0, 1, 1, 1, 2, 2, 3, 4},
         { 0, 1u, 1u, 1u, 3u, 5u, 19u, 83u},
         4,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {3, 0, 0}},
             {2, {1, 2, 0}, {4, 5, 0}, {1, 1, 0}},
             {1, {4, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 3: code5 (1-2-2-1-1-1, T=8, depth 5, 5 passes): 0->{1,2}, [1->{3,4}], [3->{5}], [5->{6}], [6->{7}]
        {"code5_1-2-2-1-1-1", 8,
         {-1, 0, 0, 1, 1, 3, 5, 6},
         { 0, 1, 1, 2, 2, 3, 4, 5},
         { 0, 1u, 1u, 3u, 3u, 11u, 43u, 107u},
         5,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {2, 0, 0}},
             {1, {3, 0, 0}, {5, 0, 0}, {1, 0, 0}},
             {1, {5, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 4: code6 (1-2-1-1-1-1-1, T=8, depth 6, 6 passes): 0->{1,2}, 1->3->4->5->6->7
        {"code6_1-2-1-1-1-1-1", 8,
         {-1, 0, 0, 1, 3, 4, 5, 6},
         { 0, 1, 1, 2, 3, 4, 5, 6},
         { 0, 1u, 1u, 3u, 11u, 27u, 59u, 123u},
         6,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {1, 0, 0}},
             {1, {3, 0, 0}, {4, 0, 0}, {1, 0, 0}},
             {1, {4, 0, 0}, {5, 0, 0}, {1, 0, 0}},
             {1, {5, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 5: t6_wide3 (1-2-2-1, T=6, depth 3, ONLY 3 passes!): 0->{1,2}, [1->{3,4}], [3->{5}]
        {"t6_wide3_1-2-2-1", 6,
         {-1, 0, 0, 1, 1, 3, 0, 0},
         { 0, 1, 1, 2, 2, 3, 0, 0},
         { 0, 1u, 1u, 3u, 3u, 11u, 0u, 0u},
         3,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {2, 0, 0}},
             {1, {3, 0, 0}, {5, 0, 0}, {1, 0, 0}},
         }},
        // 6: t6_bal4 (1-2-1-1-1, T=6, depth 4, 4 passes): 0->{1,2}, 1->3->4->5
        {"t6_bal4_1-2-1-1-1", 6,
         {-1, 0, 0, 1, 3, 4, 0, 0},
         { 0, 1, 1, 2, 3, 4, 0, 0},
         { 0, 1u, 1u, 3u, 11u, 27u, 0u, 0u},
         4,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {1, 0, 0}},
             {1, {3, 0, 0}, {4, 0, 0}, {1, 0, 0}},
             {1, {4, 0, 0}, {5, 0, 0}, {1, 0, 0}},
         }},
        // 7: t7_wide4 (1-2-2-1-1, T=7, depth 4, 4 passes): 0->{1,2}, [1->{3,4}], [3->{5}], [5->{6}]
        {"t7_wide4_1-2-2-1-1", 7,
         {-1, 0, 0, 1, 1, 3, 5, 0},
         { 0, 1, 1, 2, 2, 3, 4, 0},
         { 0, 1u, 1u, 3u, 3u, 11u, 43u, 0u},
         4,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {2, 0, 0}},
             {1, {3, 0, 0}, {5, 0, 0}, {1, 0, 0}},
             {1, {5, 0, 0}, {6, 0, 0}, {1, 0, 0}},
         }},
        // 8: t5_1211 (1-2-1-1, T=5, depth 3, 3 passes): 0->{1,2}, 1->3, 3->4 (lean T=5 sampled tree)
        {"t5_1211", 5,
         {-1, 0, 0, 1, 3, 0, 0, 0},
         { 0, 1, 1, 2, 3, 0, 0, 0},
         { 0, 1u, 1u, 3u, 11u, 0u, 0u, 0u},
         3,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {1, {1, 0, 0}, {3, 0, 0}, {1, 0, 0}},
             {1, {3, 0, 0}, {4, 0, 0}, {1, 0, 0}},
             {0, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
         }},
        // 9: code5_b2 (1-2-2b-1-1-1, T=8, depth 5, 5 passes, BOTH root branches extended!): 0->{1,2}, [1->3, 2->4], 3->5->6->7
        {"code5_b2", 8,
         {-1, 0, 0, 1, 2, 3, 5, 6},
         { 0, 1, 1, 2, 2, 3, 4, 5},
         { 0, 1u, 1u, 3u, 5u, 11u, 43u, 107u},
         5,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}},
             {2, {1, 2, 0}, {3, 4, 0}, {1, 1, 0}},
             {1, {3, 0, 0}, {5, 0, 0}, {1, 0, 0}},
             {1, {5, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
        // 10: chain7 (linear T=8, depth 7, 7 passes in ONE single graph launch — zero WDDM inter-graph launches!)
        {"chain7", 8,
         {-1, 0, 1, 2, 3, 4, 5, 6},
         { 0, 1, 2, 3, 4, 5, 6, 7},
         { 0, 1u, 3u, 7u, 15u, 31u, 63u, 127u},
         7,
         {
             {1, {0, 0, 0}, {1, 0, 0}, {1, 0, 0}},
             {1, {1, 0, 0}, {2, 0, 0}, {1, 0, 0}},
             {1, {2, 0, 0}, {3, 0, 0}, {1, 0, 0}},
             {1, {3, 0, 0}, {4, 0, 0}, {1, 0, 0}},
             {1, {4, 0, 0}, {5, 0, 0}, {1, 0, 0}},
             {1, {5, 0, 0}, {6, 0, 0}, {1, 0, 0}},
             {1, {6, 0, 0}, {7, 0, 0}, {1, 0, 0}},
         }},
    };
    const int idx = (shape_id >= 0 && shape_id < 11) ? shape_id : 0;
    return kTopos[idx];
}

int mtp_tree_pick_shape(bool coupled) {
    static const int env_sampled = [] {
        const char* v = std::getenv("STRATA_MTP_TREE_SHAPE_SAMPLED");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        const char* g = std::getenv("STRATA_MTP_TREE_SHAPE");
        return (g != nullptr && g[0] != '\0') ? std::atoi(g) : -1;
    }();
    static const int env_greedy = [] {
        const char* v = std::getenv("STRATA_MTP_TREE_SHAPE_GREEDY");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        const char* g = std::getenv("STRATA_MTP_TREE_SHAPE");
        return (g != nullptr && g[0] != '\0') ? std::atoi(g) : -1;
    }();
    if (coupled) return (env_sampled >= 0 && env_sampled < 11) ? env_sampled : 0;
    return (env_greedy >= 0 && env_greedy < 11) ? env_greedy : 3;
}
}  // namespace

bool MtpDrafter::ensure_tree_buffers(std::string& err) {
    if (tree_ready_) return true;
    const OnDevice on_device(device_);
    const int64_t HCN = g_->hc * g_->n_embd;
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t csb = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    auto alloc_mapped = [&](size_t bytes, void** h, void** d) -> bool {
        if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) { cudaFreeHost(*h); *h = nullptr; return false; }
        std::memset(*h, 0, bytes);
        return true;
    };
    bool ok = cudaMalloc((void**) &tree_R_, (size_t) (8 * HCN) * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &tree_attn_scratch_, (size_t) (4 * attn_scratch_floats_) * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &tree_tok_, 16 * sizeof(int32_t)) == cudaSuccess &&
              (cscratch_ != nullptr || csb == 0 || cudaMalloc(&tree_cscratch_, csb) == cudaSuccess) &&
              alloc_mapped(64, (void**) &h_tree_tok_, (void**) &m_tree_tok_) &&
              alloc_mapped(64, (void**) &h_tree_prob_, (void**) &m_tree_prob_);
    if (!ok) {
        (void) cudaGetLastError();
        err = "mtp tree: lazy buffer allocation failed";
        return false;
    }
    cudaMemset(tree_R_, 0, (size_t) (8 * HCN) * sizeof(float));
    cudaMemset(tree_tok_, 0, 16 * sizeof(int32_t));
    tree_ready_ = true;
    return true;
}

bool MtpDrafter::record_rest_tree(int B, int step_row0, uint32_t spec_masks_packed, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    int32_t* step = step_ + step_row0 * 4;
    const int32_t* pos = pos_ + step_row0 * NH;
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
    try {
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), B, cs);
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (B * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (B * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp tree: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (B * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) B * NH, cs);

        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (spec_masks_packed == 0u) {
            // Root pass (B == 1): standard committed window (or QSA-sparse window when STRATA_MTP_SPARSE_KV=1)
            if (mtp_sparse_kv_on_ && d_qsa_sel_ != nullptr && m_qsa_floor_ != nullptr)
                mtp_qsa_sparse_ids(step, B, d_qsa_sel_, 2064, mtp_sparse_k_, mtp_local_win_, ident_, cap_, m_qsa_floor_, cs);
            else if (floor_on_ && m_floor_ != nullptr)
                window_ids_floor(step, B, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
            else if (window_ > 0)
                window_ids(step, B, (int) window_, ident_, cap_, cs);
        } else {
            // Frontier pass (B >= 1): committed window [start..p_base] + each node's own speculative ancestor cells
            mtp_tree_window_ids(step, B, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_,
                                step_ + max_t_ * 4, spec_masks_packed,
                                (floor_on_ && m_floor_ != nullptr) ? m_floor_ : nullptr, cs);
        }
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, tree_attn_scratch_, attn_, B, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) B * NH, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (B * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), B, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, B, cs);

        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < B; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = (native_experts_ ? hit_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, B, xn_, cs);
        }

        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;
        if (q8_mlp && B == 1) nsw.x_q8_1 = native_experts_ ? hit_xq_ : xq_;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && strata::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr);

        const bool use_sh9_t = mtp_sh9_env() && native_experts_ && !q4_ &&
                               N == 2048 && g.n_ff == 512 &&
                               nsw.gate_type == GGML_Q8_0 && nsw.up_type == GGML_Q8_0 && nsw.down_type == GGML_Q8_0 &&
                               native_moe_combine_enabled() &&
                               native_expert_sh9_enabled() &&
                               native_expert_sh9_supported(expert_layout_.gu_type, expert_layout_.d_type, N, g.n_ff);
        bool sh9_t_gated = false;
        if (B > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, B, cs);
            native_router_top10_multi(logits_, ids_, w_, B, cs);
        }
#ifdef STRATA_Q4_OPT
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            if (use_sh9_t) {
                sh9_t_gated = bf16_gemv_fp32_mmvf_multi_aux(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert,
                                                            N, g.n_expert, B, bf16("mlp.shared_expert_gate.weight"),
                                                            sh_g_, 1, cs);
            }
            if (!sh9_t_gated)
                bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, B, cs);
            native_router_topk_logits(logits_, ids_, w_, B, cs);
        }
#endif
        else {
            for (int t = 0; t < B; ++t) {
                bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router_enabled() && g.n_expert == 512 && K == 10)
                    native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
                else
                    router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
            }
        }
        bool sh9_t_ran = false;
        if (native_experts_) {
            moe_group_resident(ids_, (int) (B * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            if (!q8_mlp) native_quantize_q8_1(mixed_, hit_xq_, (int) N, B, cs);
            if (use_sh9_t && sh9_t_gated) {
                sh9_t_ran = native_expert_grouped_sh9(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                                      (int64_t) B * K, (int64_t) B * K, hit_xq_, hit_scratch_, parts_,
                                                      nsw.gate_data, nsw.up_data, nsw.down_data, xq_, shared_, B, cs);
            }
            if (!sh9_t_ran) {
                native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                      (int64_t) B * K, (int64_t) B * K, hit_xq_, hit_scratch_, parts_, cs);
            }
        } else {
            moe_group_resident(ids_, (int) (B * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) B * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) B * K, (int64_t) B * K,
                           hit_xq_, hit_xs_, hit_scratch_, parts_, cs);
        }
        if (sh9_t_ran) {
            native_moe_combine_multi_hits_gated(parts_, w_, shared_, sh_g_, y_, N, K, B, cs);
        } else {
            for (int t = 0; t < B; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, cs, mixed_ + t * N, &nsw);
            }
            if (B > 1 && native_moe_combine_enabled()) {
                native_moe_combine_multi(parts_, w_, shared_, y_, N, K, B, cs);
            } else {
                for (int t = 0; t < B; ++t) {
                    if (native_moe_combine_enabled())
                        native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                    else
                        moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                }
            }
        }
        if (!fuse_head_gr) gr_write_multi(R_, y_, inj2_, gs, R_, B, cs);

        bool q8_head = false;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < B; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, B, xn_, cs);
        } else {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < B; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].q8_down = hc_q8("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].q8_up = hc_q8("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, B, xn_, cs);
        }
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, B, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        if (!sub && head_->cpu_split_active()) {
            head_->run_cpu_split(xq_, head_logits_, B, cs);
        } else {
            native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                        (int) nv, B, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("mtp tree rest: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::capture_tree_round(int n_cu, int shape_id, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = tree_exec_[coupled ? 1 : 0][shape_id][n_cu];
    if (exec) return true;
    if (!ensure_tree_buffers(err)) return false;
    using namespace strata::kernels;
    const MtpTreeTopo& topo = mtp_tree_topo(shape_id);
    const int64_t HCN = g_->hc * g_->n_embd, N = g_->n_embd, NH = g_->n_head;
    const bool sub = dhead_ != nullptr;
    const int64_t nv = sub ? n_dvocab_ : n_vocab_;
    void* scratch = cscratch_ != nullptr ? cscratch_ : tree_cscratch_;

    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp tree: begin capture failed";
        return false;
    }
    bool ok = true;
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);

    // Copy all catch-up + tree step/pos records in ONE launch
    const int total_step_rows = 2 * max_t_;
    const MappedCopy in[5] = {
        {tok_, m_tok_, n_cu},
        {step_, m_step_, (int64_t) total_step_rows * 4},
        {pos_, m_pos_, (int64_t) total_step_rows * NH},
        {row_, m_row_, 2},
        {Rin_, window_R_, (int64_t) n_cu * HCN},
    };
    copy_from_mapped_multi(in, 5, cs_);

    // ---- Pass 0: catch-up rows 0..n_cu-1 -> rest on root (row a, staged at step_row = max_t_)
    ok = record_front(n_cu, 0, cs_, err);
    if (ok) {
        if (n_cu > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        ok = record_rest_tree(1, max_t_, 0u, cs_, err);
    }
    if (ok) {
        mtp_tree_scatter_R(R_, HCN, 0u, 1, tree_R_, cs_);
        const MtpTreePass& p0 = topo.pass[0];
        coupled_draft_topk_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr,
                                  (int) n_vocab_, coupled ? cparams_ : nullptr, coupled ? cring_ : nullptr,
                                  kCoupledHistCap, tree_tok_, 0, 0u, pos_ + max_t_ * NH, scratch,
                                  p0.child_n[0], !coupled,
                                  tree_tok_ + p0.child_start[0], m_tree_tok_ + p0.child_start[0],
                                  m_tree_prob_ + p0.child_start[0], cs_);
    }

    // ---- Passes 1..n_passes-1: batched frontier passes (ZERO host waits!)
    int row_cursor = max_t_ + 1;
    for (int pi = 1; ok && pi < topo.n_passes; ++pi) {
        const MtpTreePass& pa = topo.pass[pi];
        const int B = pa.n_nodes;
        uint32_t nodes_p = 0u, parents_p = 0u, spec_masks_p = 0u;
        for (int r = 0; r < B; ++r) {
            const int u = pa.node[r];
            const int par = topo.parent[u];
            nodes_p |= ((uint32_t) (u & 15)) << (4 * r);
            parents_p |= ((uint32_t) (par & 15)) << (4 * r);
            const uint32_t sm = (topo.anc_mask[u] | (1u << u)) & ~1u;
            spec_masks_p |= (sm & 0xffu) << (8 * r);
        }
        mtp_tree_gather(tree_R_, HCN, tree_tok_, nodes_p, parents_p, B, Rin_, tok_, cs_);
        ok = record_front(B, row_cursor, cs_, err);
        if (ok) ok = record_rest_tree(B, row_cursor, spec_masks_p, cs_, err);
        if (ok) {
            if (pi + 1 < topo.n_passes) mtp_tree_scatter_R(R_, HCN, nodes_p, B, tree_R_, cs_);
            for (int r = 0; r < B; ++r) {
                const int u = pa.node[r];
                // Extra penalty history tokens along root->u excluding root 0 (already last entry in cring_)
                uint32_t extra_p = 0u;
                int n_extra = 0;
                const uint32_t path_no_root = (topo.anc_mask[u] | (1u << u)) & ~1u;
                for (int v = 1; v < 8; ++v) {
                    if ((path_no_root >> v) & 1u) {
                        extra_p |= ((uint32_t) (v & 15)) << (4 * n_extra);
                        ++n_extra;
                    }
                }
                coupled_draft_topk_sample(head_logits_ + (size_t) r * nv, (int) nv,
                                          sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                          coupled ? cparams_ : nullptr, coupled ? cring_ : nullptr, kCoupledHistCap,
                                          tree_tok_, n_extra, extra_p, pos_ + (row_cursor + r) * NH, scratch,
                                          pa.child_n[r], !coupled,
                                          tree_tok_ + pa.child_start[r], m_tree_tok_ + pa.child_start[r],
                                          m_tree_prob_ + pa.child_start[r], cs_);
            }
        }
        row_cursor += B;
    }

    char label[64];
    std::snprintf(label, sizeof label, "tree %s (cu=%d, cp=%d)", topo.name, n_cu, coupled ? 1 : 0);
    return finish_capture(cs_, ok, exec, label, err);
}

bool MtpDrafter::draft_tree(int T, const int32_t* tokens, int64_t p, int a,
                            strata::spec::TreePlan& out_plan, std::string& err, void* wait_event) {
    if (!decode_ready(err)) return false;
#if defined(STRATA_GPU_METAL)
    (void) T; (void) tokens; (void) p; (void) a; (void) out_plan; (void) wait_event;
    err = "mtp tree: not supported on Metal";
    return false;
#else
    const OnDevice on_device(device_);
    if (T < 1 || a < 0 || a >= T) { err = "mtp tree: arguments out of range"; return false; }
    if (chain_live_) { err = "mtp tree: a pipelined chain is still in flight"; return false; }
    if (wait_event != nullptr) {
        if (cudaStreamWaitEvent(cs_, static_cast<cudaEvent_t>(wait_event), 0) != cudaSuccess) {
            err = std::string("mtp tree wait commit: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    const int64_t HCN = g_->hc * g_->n_embd;
    const int64_t NH = g_->n_head;
    const int64_t p_base = p + a;
    if (p_base + 8 >= st_.max_cells) {
        // Near context limit: return 1-node fallback plan
        out_plan = {};
        out_plan.T = 1;
        out_plan.tok[0] = tokens[a];
        out_plan.parent[0] = -1;
        return true;
    }

    // Long accepted prefix (e.g. from T=16 suffix window): catch up 0..a-1 via prefill(), then 1-row root
    int n_cu = a + 1;
    int64_t p_cu = p;
    const int32_t* tok_cu = tokens;
    const float* saved_src_R = src_R_;
    if (n_cu > max_t_) {
        if (!prefill(src_R_ != nullptr ? src_R_ : window_R_, tokens, a, p, err)) return false;
        set_source_R((src_R_ != nullptr ? src_R_ : window_R_) + (size_t) a * HCN);
        n_cu = 1;
        p_cu = p_base;
        tok_cu = tokens + a;
    }
    struct RestoreSrc { const float*& slot; const float* orig; ~RestoreSrc() { slot = orig; } } restore{src_R_, saved_src_R};

    const bool cp = coupled_active_;
    const int shape_id = mtp_tree_pick_shape(cp);
    const MtpTreeTopo& topo = mtp_tree_topo(shape_id);
    if (!capture_tree_round(n_cu, shape_id, cp, err)) return false;

    const Clock::time_point t0 = Clock::now();
    auto put = [&](int row, int64_t cell, int64_t rope_pos) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) rope_pos;
    };
    for (int t = 0; t < n_cu; ++t) {
        h_tok_[t] = tok_cu[t];
        put(t, p_cu + t, p_cu + t);
    }
    put(max_t_, p_base, p_base);   // Pass 0 root
    int row_cursor = max_t_ + 1;
    for (int pi = 1; pi < topo.n_passes; ++pi) {
        const MtpTreePass& pa = topo.pass[pi];
        for (int r = 0; r < pa.n_nodes; ++r) {
            const int u = pa.node[r];
            put(row_cursor + r, p_base + u, p_base + topo.depth[u]);
        }
        row_cursor += pa.n_nodes;
    }
    h_row_[0] = n_cu - 1;
    h_row_[1] = 0;
    for (int u = 0; u < 8; ++u) ((volatile int32_t*) h_tree_tok_)[u] = -1;
    stage_qsa_sel(p_base + 1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(n_cu, err)) return false;

    const NativeHead::CpuScope cpu_head_scope(head_);
    if (cudaGraphLaunch(tree_exec_[cp ? 1 : 0][shape_id][n_cu], cs_) != cudaSuccess) {
        err = std::string("mtp tree launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);

    // Prefetch root anchor's PLE while GPU executes the tree graph
    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    if (do_ple) {
        int32_t prev[2] = {pss->ple_prev[0], pss->ple_prev[1]};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tokens[a], prev, 1, pss->ple.consts, rows16);
        pss->ple.table->prefetch_rows(rows16);
    }

    progress_at("mtp tree draft: waiting for the GPU");
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp tree sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    strata_load_fence();

    out_plan = {};
    out_plan.T = topo.T;
    out_plan.tok[0] = tokens[a];
    out_plan.parent[0] = -1;
    out_plan.depth[0] = 0;
    out_plan.anc_mask[0] = 0u;
    out_plan.reach[0] = 1.0f;
    for (int u = 1; u < topo.T; ++u) {
        out_plan.tok[u] = ((volatile int32_t*) h_tree_tok_)[u];
        out_plan.parent[u] = topo.parent[u];
        out_plan.depth[u] = topo.depth[u];
        out_plan.anc_mask[u] = topo.anc_mask[u];
        out_plan.reach[u] = ((volatile float*) h_tree_prob_)[u];
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
#endif
}

}  // namespace strata::core
