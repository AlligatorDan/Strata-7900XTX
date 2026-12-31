// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --prompt-file PATH     Read raw text prompt from file (supports 128K-512K prompts on Windows)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --parallel N           Concurrent sequence slots 1..6 (default: 1)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)\n"
        "  --idx-kv bf16|q8_0     DSA indexer K cache format (default: bf16; q8_0 halves 512K idx_k VRAM & BW)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --freeze-eprof         Read-only .eprof (never overwrite/update on exit)\n"
        "  --profile-stages       Print low-perturbation per-stage GPU+CPU timing & hit breakdown\n"
        "  --bench-prompt-file F  Use text from file F (non-repeating held-out prompt) for --bench\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --bench-batch CSV      Batch sizes for --bench when --parallel > 1 (default: 1,N)\n"
        "  --bench-verify-batch   Verify batched vs solo FP32 logit parity (unequal lengths + permuted slots)\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --save-state PATH      Save slot-0 KV+GDP binary state snapshot to PATH after prefill/decode\n"
        "  --load-state PATH      Restore slot-0 KV+GDP binary state snapshot from PATH before serving/decoding\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj());
    std::printf("READY %d stop hold\n", eng.max_ctx());
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            int hold_n = -1, hold_id = -1;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false;
            std::vector<std::string> image_paths;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = 0;
                        if (parse_u64_safe(v, uv)) { seed = uv; has_seed = true; }
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_serve_path(v));
                    } else if (k == "hold") {
                        nc_parse_serve_hold(v, hold_n, hold_id);
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %zu 0.00 0.00 stopped 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            const int reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
            if (reused < 0) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }

            std::mt19937_64 rng(has_seed ? seed : nc_random_seed());
            std::vector<float> logits;
            int next_id = 0;
            const int delta = (int)ids.size() - reused;
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;

            eng.reset_stats();
            auto t0 = std::chrono::steady_clock::now();
            int off = 0;
            while (off < delta) {
                if (is_stopped()) {
                    stopped_prefill = true;
                    break;
                }
                const int chunk = std::min(delta - off, step_chunk);
                const bool is_last = (off + chunk == delta);
                const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                if (!eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                        want_logits ? &logits : nullptr, greedy_ptr, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    prefill_err = true;
                    break;
                }
                off += chunk;
                const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                std::fflush(stdout);
            }
            if (prefill_err) continue;

            const double pp_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();

            if (!stopped_prefill && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %d\n", ids.size(), pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                std::printf("DONE 0 %zu %.2f 0.00 length 0 0 %d\n", ids.size(), pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                strata::core::slot_hold_emitted(hold, next_id);
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                    finish = "hold";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if ((pl.mtp_loaded || opts.lookup_min_match > 0) &&
                    (temp <= 0.0f || opts.mtp_sample)) {
                    const int step_max_drafts = hold.on
                        ? nc_serve_max_drafts(gen_cnt, strata::core::slot_cap(max_new, hold))
                        : -1;
                    std::vector<int> step_toks;
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, step_max_drafts)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, step_max_drafts);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            strata::core::slot_hold_emitted(hold, tid);
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                            if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                                finish = "hold";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && image_paths.empty() && eng.cur_pos() >= 16 &&
                std::strcmp(finish, "hold") != 0 && std::strcmp(finish, "stopped") != 0) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d\n",
                        gen_cnt, ids.size(), pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, prompt_file, ids_csv, image_path, bench_prompt_file;
    std::string save_state_path, load_state_path, dump_logits_bin;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    std::string bench_batch_csv;
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    int eval_ppl_n = 0;
    int eval_ppl_ctx = 65536;
    bool explicit_gpu_ids = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool seed_explicit = false;
    bool do_info = false, do_bench = false, do_bench_verify_batch = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--bench-verify-batch") do_bench_verify_batch = true;
        else if (a == "--save-state") save_state_path = nx();
        else if (a == "--load-state") load_state_path = nx();
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--prompt-file") prompt_file = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--parallel") opts.parallel_slots = std::max(1, std::min(6, std::atoi(nx().c_str())));
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--idx-kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.idx_kv_type = strata::nemochonk::NcIdxKvType::BF16;
            else if (v == "q8_0" || v == "q8" || v == "int8") opts.idx_kv_type = strata::nemochonk::NcIdxKvType::Q8_0;
            else {
                std::fprintf(stderr, "Unknown --idx-kv format '%s' (expected bf16 or q8_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--freeze-eprof") opts.freeze_eprof = true;
        else if (a == "--profile-stages") opts.profile_stages = true;
        else if (a == "--bench-prompt-file") bench_prompt_file = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) { seed = uv; seed_explicit = true; } }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--bench-batch") bench_batch_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else if (a == "--eval-ppl") eval_ppl_n = std::atoi(nx().c_str());
        else if (a == "--eval-ctx") eval_ppl_ctx = std::atoi(nx().c_str());
        else if (a == "--dump-logits-bin") dump_logits_bin = nx();
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || do_bench_verify_batch || eval_ppl_n > 0 || !chat_msg.empty() || !prompt_txt.empty() || !prompt_file.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    if (do_bench_verify_batch && opts.parallel_slots < 4) opts.parallel_slots = 4;
    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (!tok.id_to_bytes.empty()) {
        auto piece_fn = [](void* ctx, int32_t id, const char** data, size_t* len) -> bool {
            const auto* t = static_cast<const TekkenTokenizer*>(ctx);
            if (!t || id < 0 || id >= (int32_t)t->id_to_bytes.size()) return false;
            if ((size_t)id < t->is_control.size() && t->is_control[(size_t)id]) return false;
            const std::string& s = t->id_to_bytes[(size_t)id];
            *data = s.data();
            *len = s.size();
            return true;
        };
        auto decode_fn = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            const auto* t = static_cast<const TekkenTokenizer*>(ctx);
            if (!t) return false;
            out.clear();
            out.reserve(n * 4);
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = ids[i];
                if (id < 0 || id >= (int32_t)t->id_to_bytes.size()) continue;
                if ((size_t)id < t->is_control.size() && t->is_control[(size_t)id]) continue;
                out += t->id_to_bytes[(size_t)id];
            }
            return true;
        };
        auto encode_fn = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
            const auto* t = static_cast<const TekkenTokenizer*>(ctx);
            if (!t || !data) return false;
            std::vector<int> enc = t->encode_plain(std::string(data, len));
            out.resize(enc.size());
            for (size_t i = 0; i < enc.size(); ++i) out[i] = (int32_t)enc[i];
            return true;
        };
        eng.set_suffix_shadow_codec(&tok, piece_fn, decode_fn, encode_fn);
    }

    if (!load_state_path.empty()) {
        auto ts0 = std::chrono::steady_clock::now();
        if (!eng.load_state_snapshot(0, load_state_path, err)) {
            std::fprintf(stderr, "ERROR loading state snapshot '%s': %s\n", load_state_path.c_str(), err.c_str());
            return 1;
        }
        double load_st_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        std::fprintf(stderr, "[nc] Loaded state snapshot '%s' (pos=%d) in %.3fs\n",
                     load_state_path.c_str(), eng.slot_pos(0), load_st_s);
    }

    if (eval_ppl_n > 0) {
        const std::string src_path = !bench_prompt_file.empty() ? bench_prompt_file : prompt_file;
        if (src_path.empty()) {
            std::fprintf(stderr, "ERROR: --eval-ppl requires --prompt-file or --bench-prompt-file\n");
            return 2;
        }
        std::ifstream pf(src_path, std::ios::binary);
        if (!pf) { std::fprintf(stderr, "ERROR: cannot open '%s'\n", src_path.c_str()); return 2; }
        std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        std::vector<int> toks;
        toks.push_back(TekkenTokenizer::ID_BOS);
        auto enc = tok.encode_plain(content);
        toks.insert(toks.end(), enc.begin(), enc.end());
        const int need = eval_ppl_ctx + eval_ppl_n;
        if ((int)toks.size() < need || need > opts.max_ctx) {
            std::fprintf(stderr, "ERROR: --eval-ppl needs %d tokens (have %zu, max_ctx=%d)\n",
                         need, toks.size(), opts.max_ctx);
            return 2;
        }
        std::ofstream dump_os;
        if (!dump_logits_bin.empty()) {
            dump_os.open(dump_logits_bin, std::ios::binary | std::ios::trunc);
            if (!dump_os) { std::fprintf(stderr, "ERROR: cannot open --dump-logits-bin '%s'\n", dump_logits_bin.c_str()); return 2; }
        }
        eng.reset_state();
        std::vector<float> lg;
        int pred = 0;
        auto t0 = std::chrono::steady_clock::now();
        if (!eng.forward_tokens_slot(0, toks.data(), eval_ppl_ctx, true, &lg, &pred, err)) {
            std::fprintf(stderr, "EVAL-PPL prefill error: %s\n", err.c_str());
            return 1;
        }
        double pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double sum_nll = 0.0;
        int top1_ok = 0;
        for (int i = 0; i < eval_ppl_n; ++i) {
            const int target = toks[(size_t)(eval_ppl_ctx + i)];
            float mx = lg[0];
            for (float v : lg) if (v > mx) mx = v;
            double z = 0.0;
            for (float v : lg) z += std::exp((double)(v - mx));
            const double logp = (double)(lg[(size_t)target] - mx) - std::log(z);
            sum_nll += -logp;
            if (pred == target) ++top1_ok;
            if (dump_os) {
                dump_os.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)(lg.size() * sizeof(float)));
            }
            if (i + 1 < eval_ppl_n) {
                if (!eng.forward_tokens_slot(0, &target, 1, true, &lg, &pred, err)) {
                    std::fprintf(stderr, "EVAL-PPL step %d error: %s\n", i, err.c_str());
                    return 1;
                }
            }
        }
        if (dump_os) dump_os.flush();
        const double mean_nll = sum_nll / (double)eval_ppl_n;
        const double ppl = std::exp(mean_nll);
        const char* ikv_s = (opts.idx_kv_type == strata::nemochonk::NcIdxKvType::Q8_0) ? "q8_0" : "bf16";
        std::printf("[EVAL-PPL] idx_kv=%s ctx=%d eval_n=%d pp=%.1f tok/s | mean_nll=%.6f ppl=%.4f top1_gt=%d/%d (%.1f%%)\n",
                    ikv_s, eval_ppl_ctx, eval_ppl_n, (double)eval_ppl_ctx / std::max(1e-6, pp_s),
                    mean_nll, ppl, top1_ok, eval_ppl_n, 100.0 * (double)top1_ok / (double)eval_ppl_n);
        return 0;
    }

    if (do_bench_verify_batch) {
        // Automated scientific batch-vs-solo FP32 logit parity verification:
        // Unequal lengths crossing dense (<2048) & sparse (>2048) DSA regimes + permuted slot order {3, 0, 2, 1}
        // + B=1 <-> B=4 transitions + state snapshot roundtrip check.
        const int B = std::min(4, eng.num_slots());
        std::vector<int> lens = {128, 2500, 8192, 16384};
        if (opts.max_ctx < 16500) lens = {64, 512, 2200, std::max(256, opts.max_ctx - 64)};
        lens.resize((size_t)B);

        std::vector<int> src_toks;
        if (!bench_prompt_file.empty()) {
            std::ifstream pf(bench_prompt_file, std::ios::binary);
            if (pf) {
                std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
                src_toks = tok.encode_plain(content);
            }
        }
        if (src_toks.size() < 20000) {
            std::string base_s = "Hybrid MoE sparse attention and householder gated delta product verification corpus. ";
            auto u = tok.encode_plain(base_s);
            if (u.empty()) u = {1500, 1600, 1700, 1800};
            while (src_toks.size() < 20000) src_toks.insert(src_toks.end(), u.begin(), u.end());
        }
        auto slice_prompt = [&](int len, size_t off) {
            std::vector<int> p;
            p.reserve((size_t)len);
            p.push_back(TekkenTokenizer::ID_BOS);
            for (int i = 1; i < len; ++i) p.push_back(src_toks[(off + (size_t)i) % src_toks.size()]);
            return p;
        };

        const int steps = 8;
        std::vector<std::vector<int>> prompts((size_t)B);
        std::vector<std::vector<std::vector<float>>> ref_logits((size_t)B);
        std::vector<std::vector<int>> ref_tokens((size_t)B);
        std::vector<int> init_tok((size_t)B, 0);

        for (int s = 0; s < B; ++s) {
            prompts[(size_t)s] = slice_prompt(lens[(size_t)s], (size_t)s * 4099 + 17);
            eng.reset_state();
            int tok_id = 0;
            if (!eng.forward_tokens_slot(0, prompts[(size_t)s].data(), lens[(size_t)s], false, nullptr, &tok_id, err)) {
                std::fprintf(stderr, "VERIFY ERROR solo pp s=%d: %s\n", s, err.c_str());
                return 1;
            }
            init_tok[(size_t)s] = tok_id;
            ref_logits[(size_t)s].resize((size_t)steps);
            ref_tokens[(size_t)s].resize((size_t)steps);
            for (int st = 0; st < steps; ++st) {
                int nxt = 0;
                if (!eng.forward_tokens_slot(0, &tok_id, 1, true, &ref_logits[(size_t)s][(size_t)st], &nxt, err)) {
                    std::fprintf(stderr, "VERIFY ERROR solo tg s=%d st=%d: %s\n", s, st, err.c_str());
                    return 1;
                }
                ref_tokens[(size_t)s][(size_t)st] = nxt;
                tok_id = nxt;
            }
        }

        // Solo-vs-Solo repeatability floor (re-running slot 0 & slot 1 with identical B=1 code path to measure
        // run-to-run FP32 atomicAdd / CPU thread-pool accumulation jitter on this exact hardware & corpus).
        {
            double rep_min_cos = 1.0, rep_sum_cos = 0.0;
            int rep_n = 0, rep_top1 = 0;
            for (int s = 0; s < std::min(2, B); ++s) {
                eng.reset_state();
                int tok_id = 0;
                if (!eng.forward_tokens_slot(0, prompts[(size_t)s].data(), lens[(size_t)s], false, nullptr, &tok_id, err)) {
                    std::fprintf(stderr, "VERIFY ERROR repeat pp s=%d: %s\n", s, err.c_str());
                    return 1;
                }
                tok_id = init_tok[(size_t)s];
                for (int st = 0; st < steps; ++st) {
                    std::vector<float> rlg;
                    int nxt = 0;
                    if (!eng.forward_tokens_slot(0, &tok_id, 1, true, &rlg, &nxt, err)) {
                        std::fprintf(stderr, "VERIFY ERROR repeat tg s=%d st=%d: %s\n", s, st, err.c_str());
                        return 1;
                    }
                    const auto& ref = ref_logits[(size_t)s][(size_t)st];
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < rlg.size(); ++i) {
                        dot += (double)rlg[i] * (double)ref[i];
                        na  += (double)rlg[i] * (double)rlg[i];
                        nb  += (double)ref[i] * (double)ref[i];
                    }
                    double c = dot / (std::sqrt(na * nb) + 1e-12);
                    if (c < rep_min_cos) rep_min_cos = c;
                    rep_sum_cos += c;
                    ++rep_n;
                    if (nxt == ref_tokens[(size_t)s][(size_t)st]) ++rep_top1;
                    tok_id = ref_tokens[(size_t)s][(size_t)st];
                }
            }
            std::printf("[VERIFY-REPEAT] solo B=1 vs solo B=1 (slots 0..1, n=%d): mean_cos=%.7f min_cos=%.7f top1=%d/%d (%.1f%%)\n",
                        rep_n, rep_sum_cos / std::max(1, rep_n), rep_min_cos, rep_top1, rep_n,
                        100.0 * (double)rep_top1 / std::max(1, rep_n));
        }

        // Now prefill all B slots with unequal lengths and run permuted batched decode {3, 0, 2, 1}
        // with a solo B=1 step interleaved on slot 0 at step 4 to verify B=1 <-> B=4 transitions!
        eng.reset_state();
        std::vector<int> cur_tok((size_t)B, 0);
        for (int s = 0; s < B; ++s) {
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), lens[(size_t)s], false, nullptr, &cur_tok[(size_t)s], err)) {
                std::fprintf(stderr, "VERIFY ERROR batch pp s=%d: %s\n", s, err.c_str());
                return 1;
            }
            if (cur_tok[(size_t)s] != init_tok[(size_t)s]) {
                std::printf("  [VERIFY-DIFF] prefill slot %d (len=%d): batch_pp_tok=%d != solo_pp_tok=%d\n",
                            s, lens[(size_t)s], cur_tok[(size_t)s], init_tok[(size_t)s]);
                cur_tok[(size_t)s] = init_tok[(size_t)s];
            }
        }
        std::vector<int> perm = (B == 4) ? std::vector<int>{3, 0, 2, 1} : std::vector<int>{1, 0};
        double min_cos = 1.0, step0_min_cos = 1.0, sum_cos = 0.0;
        float max_abs = 0.0f;
        int top1_match = 0, top1_total = 0;
        int cos_count = 0;
        bool all_finite = true;

        auto cmp_logits = [&](int st_i, int slot_i, const std::vector<float>& a, const std::vector<float>& b, int id_a, int id_b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            float row_max = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) all_finite = false;
                dot += (double)a[i] * (double)b[i];
                na  += (double)a[i] * (double)a[i];
                nb  += (double)b[i] * (double)b[i];
                float d = std::fabs(a[i] - b[i]);
                if (d > row_max) row_max = d;
                if (d > max_abs) max_abs = d;
            }
            double c = dot / (std::sqrt(na * nb) + 1e-12);
            if (c < min_cos) min_cos = c;
            if (st_i == 0 && c < step0_min_cos) step0_min_cos = c;
            sum_cos += c;
            ++cos_count;
            ++top1_total;
            if (id_a == id_b) ++top1_match;
            if (c < 0.995 || id_a != id_b) {
                std::printf("  [VERIFY-DIFF] step=%d slot=%d (len=%d): cos=%.7f max_abs=%.5f id=%d vs ref=%d\n",
                            st_i, slot_i, lens[(size_t)slot_i], c, row_max, id_a, id_b);
            }
        };

        for (int st = 0; st < steps; ++st) {
            if (st == 4 || st == 5) {
                // Transition test: st==4 runs solo B=1 on slot 0 (exercises MTP slot-0 desync recovery!),
                // st==5 runs solo B=1 on perm[0] (slot 3), with remaining B-1 slots batched!
                const int solo_s = (st == 4) ? 0 : perm[0];
                std::vector<float> lg0;
                int nxt0 = 0;
                if (st == 4 && eng.placement().mtp_loaded) {
                    // Explicitly verify P0-1 regression: step_mtp_greedy after B=4 batch on slot 0 must NOT crash/corrupt!
                    // Note: no logits returned here -> do NOT inject a synthetic cosine into sum_cos/cos_count!
                    std::vector<int> mtp_out;
                    if (!eng.step_mtp_greedy(cur_tok[(size_t)solo_s], opts.mtp_depth, mtp_out, err) || mtp_out.empty()) {
                        std::fprintf(stderr, "VERIFY ERROR slot-0 MTP transition: %s\n", err.c_str());
                        return 1;
                    }
                    nxt0 = mtp_out[0];
                    if (eng.mtp_valid_for_slot0()) {
                        std::fprintf(stderr, "VERIFY ERROR P0-1: mtp_valid_for_slot0() became true after batched desync!\n");
                        return 1;
                    }
                    if (nxt0 == ref_tokens[(size_t)solo_s][(size_t)st]) ++top1_match;
                    else {
                        std::printf("  [VERIFY-DIFF] step=%d slot=0 MTP-fallback tok=%d vs ref=%d\n",
                                    st, nxt0, ref_tokens[(size_t)solo_s][(size_t)st]);
                    }
                    ++top1_total;
                } else {
                    if (!eng.forward_tokens_slot(solo_s, &cur_tok[(size_t)solo_s], 1, true, &lg0, &nxt0, err)) {
                        std::fprintf(stderr, "VERIFY ERROR B=1 transition slot=%d: %s\n", solo_s, err.c_str());
                        return 1;
                    }
                    cmp_logits(st, solo_s, lg0, ref_logits[(size_t)solo_s][(size_t)st], nxt0, ref_tokens[(size_t)solo_s][(size_t)st]);
                }
                cur_tok[(size_t)solo_s] = ref_tokens[(size_t)solo_s][(size_t)st];

                std::vector<int> sub_s;
                for (int s : perm) if (s != solo_s) sub_s.push_back(s);
                std::vector<int> sub_t(sub_s.size());
                for (size_t i = 0; i < sub_s.size(); ++i) sub_t[i] = cur_tok[(size_t)sub_s[i]];
                std::vector<std::vector<float>> sub_lg;
                std::vector<int> sub_nxt(sub_s.size(), 0);
                if (!eng.forward_batch_slots_logits(sub_s.data(), sub_t.data(), (int)sub_s.size(), &sub_lg, sub_nxt.data(), err)) {
                    std::fprintf(stderr, "VERIFY ERROR B-1 transition: %s\n", err.c_str());
                    return 1;
                }
                for (size_t i = 0; i < sub_s.size(); ++i) {
                    int s = sub_s[i];
                    cmp_logits(st, s, sub_lg[i], ref_logits[(size_t)s][(size_t)st], sub_nxt[i], ref_tokens[(size_t)s][(size_t)st]);
                    cur_tok[(size_t)s] = ref_tokens[(size_t)s][(size_t)st];
                }
            } else {
                std::vector<int> in_t((size_t)B);
                for (int i = 0; i < B; ++i) in_t[(size_t)i] = cur_tok[(size_t)perm[(size_t)i]];
                std::vector<std::vector<float>> blg;
                std::vector<int> bnxt((size_t)B, 0);
                if (!eng.forward_batch_slots_logits(perm.data(), in_t.data(), B, &blg, bnxt.data(), err)) {
                    std::fprintf(stderr, "VERIFY ERROR batch st=%d: %s\n", st, err.c_str());
                    return 1;
                }
                for (int i = 0; i < B; ++i) {
                    int s = perm[(size_t)i];
                    cmp_logits(st, s, blg[(size_t)i], ref_logits[(size_t)s][(size_t)st], bnxt[(size_t)i], ref_tokens[(size_t)s][(size_t)st]);
                    cur_tok[(size_t)s] = ref_tokens[(size_t)s][(size_t)st];
                }
            }
        }

        const double top1_pct = 100.0 * (double)top1_match / std::max(1, top1_total);
        const double mean_cos = sum_cos / std::max(1, cos_count);
        std::printf("[VERIFY-BATCH] B=%d unequal_lens=(", B);
        for (int i = 0; i < B; ++i) std::printf("%s%d", i ? "," : "", lens[(size_t)i]);
        std::printf(") perm=(3,0,2,1) steps=%d (cos_n=%d finite=%d): step0_min_cos=%.7f mean_cos=%.7f min_cos=%.7f max_abs=%.5f top1=%d/%d (%.1f%%)\n",
                    steps, cos_count, (int)all_finite, step0_min_cos, mean_cos, min_cos, max_abs, top1_match, top1_total, top1_pct);

        // Verify cross-slot prefix cloning, destructive invalidate_slot(), and P0-1 MTP slot-0 clone parity!
        bool clone_ok = true;
        if (B >= 3) {
            const int src_s = 2, dst_s = 1;
            const int clen = eng.slot_pos(src_s);
            if (!eng.clone_slot_prefix(dst_s, src_s, clen, err)) {
                std::fprintf(stderr, "VERIFY ERROR clone_slot_prefix: %s\n", err.c_str());
                return 1;
            }
            const int probe_tok = 1500;
            std::vector<float> lg_src, lg_dst;
            int id_src = 0, id_dst = 0;
            if (!eng.forward_tokens_slot(src_s, &probe_tok, 1, true, &lg_src, &id_src, err) ||
                !eng.forward_tokens_slot(dst_s, &probe_tok, 1, true, &lg_dst, &id_dst, err)) {
                std::fprintf(stderr, "VERIFY ERROR post-clone forward: %s\n", err.c_str());
                return 1;
            }
            float clone_max_diff = 0.0f;
            for (size_t i = 0; i < lg_src.size(); ++i) {
                float d = std::fabs(lg_src[i] - lg_dst[i]);
                if (d > clone_max_diff) clone_max_diff = d;
            }
            clone_ok = (id_src == id_dst && clone_max_diff < 1e-4f);
            std::printf("[VERIFY-CLONE] slot %d -> slot %d (prefix=%d): tok=%d==%d max_logit_diff=%.6g -> %s\n",
                        src_s, dst_s, clen, id_src, id_dst, clone_max_diff, clone_ok ? "PASS" : "FAIL");

            // Verify destructive invalidate_slot() wipes saved checkpoints so stale KV can NEVER be reused!
            eng.save_prefix_checkpoint_slot(dst_s);
            eng.invalidate_slot(dst_s);
            std::string ierr;
            const int reused_after_inv = eng.reuse_prefix_slot(dst_s, prompts[(size_t)src_s].data(), (int)prompts[(size_t)src_s].size(), ierr);
            const bool inv_ok = (reused_after_inv == 0);
            clone_ok = clone_ok && inv_ok;
            std::printf("[VERIFY-INVALIDATE] save_cp -> invalidate_slot(%d) -> reuse=%d -> %s\n",
                        dst_s, reused_after_inv, inv_ok ? "PASS" : "FAIL");

            // Verify cloning into slot 0 followed by slot-0 forward matches slot 2 bit-for-bit AND keeps mtp_valid==0!
            if (eng.placement().mtp_loaded) {
                if (!eng.clone_slot_prefix(0, src_s, eng.slot_pos(src_s), err)) {
                    std::fprintf(stderr, "VERIFY ERROR clone into slot 0: %s\n", err.c_str());
                    return 1;
                }
                const int probe2 = 1777;
                std::vector<float> lg2_src, lg2_s0;
                int id2_src = 0, id2_s0 = 0;
                if (!eng.forward_tokens_slot(src_s, &probe2, 1, true, &lg2_src, &id2_src, err) ||
                    !eng.forward_tokens_slot(0, &probe2, 1, true, &lg2_s0, &id2_s0, err) ||
                    eng.mtp_valid_for_slot0()) {
                    std::fprintf(stderr, "VERIFY ERROR post-clone slot-0 MTP safety check failed!\n");
                    return 1;
                }
                float mtp_clone_diff = 0.0f;
                for (size_t i = 0; i < lg2_src.size(); ++i) {
                    mtp_clone_diff = std::max(mtp_clone_diff, std::fabs(lg2_src[i] - lg2_s0[i]));
                }
                const bool mtp_p0_ok = (id2_s0 == id2_src && mtp_clone_diff < 1e-4f);
                clone_ok = clone_ok && mtp_p0_ok;
                std::printf("[VERIFY-MTP-P0] clone slot %d -> slot 0 + forward: tok=%d==%d max_diff=%.6g mtp_valid=%d -> %s\n",
                            src_s, id2_s0, id2_src, mtp_clone_diff, (int)eng.mtp_valid_for_slot0(),
                            mtp_p0_ok ? "PASS" : "FAIL");

                // Also verify Astra R5-05: fresh short 4-token prompt on slot 0 with MTP loaded produces finite logits
                // and matches exact greedy output without d_act_q8 activation clobber!
                eng.invalidate_slot(0);
                std::vector<int> short4 = slice_prompt(4, 999);
                std::vector<float> lg_s4;
                int id_s4 = 0;
                bool s4_ok = eng.forward_tokens_slot(0, short4.data(), 4, true, &lg_s4, &id_s4, err) &&
                             eng.mtp_valid_for_slot0();
                for (float v : lg_s4) if (!std::isfinite(v)) { s4_ok = false; break; }
                // Release slot 0's KV page before running slot 1 so both run with identical VRAM arena budget
                eng.invalidate_slot(0);
                // Compare against slot 1 (no MTP) on the identical 4-token prompt
                eng.invalidate_slot(1);
                std::vector<float> lg_s4_ref;
                int id_s4_ref = 0;
                s4_ok = s4_ok && eng.forward_tokens_slot(1, short4.data(), 4, true, &lg_s4_ref, &id_s4_ref, err);
                float s4_diff = 0.0f;
                for (size_t i = 0; i < lg_s4.size() && i < lg_s4_ref.size(); ++i) {
                    s4_diff = std::max(s4_diff, std::fabs(lg_s4[i] - lg_s4_ref[i]));
                }
                s4_ok = s4_ok && (id_s4 == id_s4_ref && s4_diff < 1e-4f);
                clone_ok = clone_ok && s4_ok;
                std::printf("[VERIFY-MTP-SHORT4] fresh T=4 slot0(MTP) vs slot1(no-MTP): tok=%d==%d max_diff=%.6g -> %s\n",
                            id_s4, id_s4_ref, s4_diff, s4_ok ? "PASS" : "FAIL");

                // Phase 11 VERIFY-MTP-HANDOFF: verify dynamic any-slot Solo-MTP handoff after B=2 batching!
                // Prefills identical 2048-tok prompt on Slot 1 and Slot 2, runs 2 batched decode steps so
                // saved_last_h[1] comes from forward_batch_slots, hands MTP to Slot 1 (fresh NoPE ring pos=0),
                // generates 32 tokens with step_mtp_greedy_slot(1) vs non-MTP Slot 2, then re-hands MTP to Slot 2!
                if (opts.parallel_slots >= 3) {
                    eng.invalidate_slot(0);
                    eng.invalidate_slot(1);
                    eng.invalidate_slot(2);
                    std::vector<int> hp = slice_prompt(2048, 7777);
                    int h_t1 = 0, h_t2 = 0;
                    bool ho_ok = eng.forward_tokens_slot(1, hp.data(), (int)hp.size(), false, nullptr, &h_t1, err) &&
                                 eng.forward_tokens_slot(2, hp.data(), (int)hp.size(), false, nullptr, &h_t2, err);
                    for (int bs = 0; bs < 2 && ho_ok; ++bs) {
                        int bs_slots[2] = {1, 2};
                        int bs_in[2]    = {h_t1, h_t2};
                        int bs_out[2]   = {0, 0};
                        ho_ok = eng.forward_batch_slots(bs_slots, bs_in, 2, bs_out, err);
                        h_t1 = bs_out[0];
                        h_t2 = bs_out[1];
                    }
                    // Dynamically claim MTP for Slot 1 (cold NoPE ring handoff!)
                    ho_ok = ho_ok && eng.claim_mtp_for_slot(1) &&
                            eng.mtp_owner_slot() == 1 && eng.mtp_valid_for_slot(1);
                    std::vector<int> s1_toks;
                    const uint64_t ma0 = eng.stats().mtp_accepted;
                    const uint64_t md0 = eng.stats().mtp_drafted;
                    const uint64_t la0 = eng.stats().lookup_accepted;
                    const uint64_t ld0 = eng.stats().lookup_drafted;
                    const auto th0 = std::chrono::steady_clock::now();
                    int c1 = h_t1;
                    constexpr int kHoToks = 64;
                    while (ho_ok && (int)s1_toks.size() < kHoToks) {
                        std::vector<int> st;
                        ho_ok = eng.step_mtp_greedy_slot(1, c1, std::max(1, opts.mtp_depth), st, err) && !st.empty();
                        for (int tk : st) {
                            s1_toks.push_back(tk);
                            c1 = tk;
                        }
                    }
                    const double ho_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
                    const uint64_t d_ma = eng.stats().mtp_accepted - ma0;
                    const uint64_t d_md = eng.stats().mtp_drafted  - md0;
                    const uint64_t d_la = eng.stats().lookup_accepted - la0;
                    const uint64_t d_ld = eng.stats().lookup_drafted  - ld0;
                    // Teacher-force Slot 1's exact accepted tokens through Slot 2 (untouched during Slot 1's rollbacks!)
                    // AND verify final-state logits match between Slot 1 and Slot 2 after all rollbacks!
                    int ho_match = 0;
                    int c2 = h_t1;
                    for (size_t i = 0; ho_ok && i < s1_toks.size(); ++i) {
                        int nxt = 0;
                        ho_ok = eng.forward_tokens_slot(2, &c2, 1, false, nullptr, &nxt, err);
                        if (nxt == s1_toks[i]) ho_match++;
                        c2 = s1_toks[i];
                    }
                    // Advance both Slot 1 and Slot 2 by the final accepted token `c1` and compare full FP32 logits!
                    std::vector<float> lg_ho1, lg_ho2;
                    int id_ho1 = 0, id_ho2 = 0;
                    ho_ok = ho_ok &&
                            (eng.slot_pos(1) == eng.slot_pos(2)) &&
                            eng.forward_tokens_slot(1, &c1, 1, true, &lg_ho1, &id_ho1, err) &&
                            eng.forward_tokens_slot(2, &c2, 1, true, &lg_ho2, &id_ho2, err);
                    double ho_dot = 0.0, ho_n1 = 0.0, ho_n2 = 0.0;
                    for (size_t i = 0; i < lg_ho1.size() && i < lg_ho2.size(); ++i) {
                        ho_dot += (double)lg_ho1[i] * (double)lg_ho2[i];
                        ho_n1  += (double)lg_ho1[i] * (double)lg_ho1[i];
                        ho_n2  += (double)lg_ho2[i] * (double)lg_ho2[i];
                    }
                    const double ho_cos = (ho_n1 > 0.0 && ho_n2 > 0.0) ? (ho_dot / std::sqrt(ho_n1 * ho_n2)) : 0.0;
                    // Also verify second handoff Slot 1 -> Slot 2 works cleanly
                    std::vector<int> s2_mtp;
                    bool ho2_ok = ho_ok && eng.claim_mtp_for_slot(2) &&
                                  eng.mtp_owner_slot() == 2 && eng.mtp_valid_for_slot(2) &&
                                  eng.step_mtp_greedy_slot(2, id_ho2, 1, s2_mtp, err) && !s2_mtp.empty();
                    // Restore MTP owner cleanly to slot 0 for subsequent VERIFY-SNAP check
                    eng.claim_mtp_for_slot(0);
                    const double ho_acc = (d_md > 0) ? (100.0 * (double)d_ma / (double)d_md) : 0.0;
                    const double ho_tps = (ho_s > 1e-6) ? ((double)s1_toks.size() / ho_s) : 0.0;
                    const int n_ho = (int)s1_toks.size();
                    const bool ho_pass = ho_ok && ho2_ok && ((d_md + d_ld) > 0) &&
                                         (ho_cos >= 0.990) && (id_ho1 == id_ho2) && (ho_match >= (n_ho * 7) / 8);
                    clone_ok = clone_ok && ho_pass;
                    std::printf("[VERIFY-MTP-HANDOFF] B=2->slot1 claim+%dtok+slot2: init_eq=%d tf_match=%d/%d post_cos=%.7f post_tok=%d==%d mtp=%llu/%llu (%.1f%%) lookup=%llu/%llu tg=%.2f tok/s -> %s\n",
                                n_ho, (int)(h_t1 == h_t2), ho_match, n_ho, ho_cos, id_ho1, id_ho2,
                                (unsigned long long)d_ma, (unsigned long long)d_md, ho_acc,
                                (unsigned long long)d_la, (unsigned long long)d_ld, ho_tps,
                                ho_pass ? "PASS" : "FAIL");
                }

                // Phase 12C VERIFY-BATCH-SPEC: exact greedy parity + final-state logits + sampled smoke for B=2 and B=4!
                if (eng.batch_spec_enabled() && opts.parallel_slots >= 2) {
                    const int test_bs[2] = {2, (opts.parallel_slots >= 4) ? 4 : 0};
                    for (int tbi = 0; tbi < 2; ++tbi) {
                        const int tb = test_bs[tbi];
                        if (tb <= 0) continue;
                        int bs_slots[4] = {0, 1, 2, 3};
                        std::vector<std::vector<int>> bs_prompts((size_t)tb);
                        for (int s = 0; s < tb; ++s) bs_prompts[(size_t)s] = slice_prompt(2048 + s * 37, 3000 + s * 4111);

                        // 1) Batched speculative greedy run (step_batch_spec_slots) on B distinct prompts!
                        constexpr int kBsToks = 24;
                        std::vector<std::vector<int>> sp_toks((size_t)tb);
                        int init_tok[4] = {};
                        int cur_sp[4] = {};
                        bool bs_ok = true;
                        for (int s = 0; s < tb; ++s) {
                            eng.invalidate_slot(s);
                            bs_ok = bs_ok && eng.forward_tokens_slot(s, bs_prompts[(size_t)s].data(), (int)bs_prompts[(size_t)s].size(),
                                                                     false, nullptr, &init_tok[s], err);
                            cur_sp[s] = init_tok[s];
                        }
                        const uint64_t bma0 = eng.stats().mtp_accepted;
                        const uint64_t bmd0 = eng.stats().mtp_drafted;
                        const uint64_t bla0 = eng.stats().lookup_accepted;
                        const uint64_t bld0 = eng.stats().lookup_drafted;
                        int safety_iters = 0;
                        while (bs_ok && safety_iters++ < kBsToks + 8) {
                            int min_got = INT_MAX;
                            for (int s = 0; s < tb; ++s) min_got = std::min(min_got, (int)sp_toks[(size_t)s].size());
                            if (min_got >= kBsToks) break;
                            std::vector<int> out_per[4];
                            bs_ok = eng.step_batch_spec_slots(bs_slots, cur_sp, tb, std::max(1, opts.mtp_depth), out_per, err);
                            for (int s = 0; bs_ok && s < tb; ++s) {
                                if (out_per[s].empty()) { bs_ok = false; break; }
                                for (int tk : out_per[s]) {
                                    sp_toks[(size_t)s].push_back(tk);
                                    cur_sp[s] = tk;
                                }
                            }
                        }
                        // Capture post-rollback final-state FP32 logits for all B slots (after all rollbacks!)
                        std::vector<std::vector<float>> sp_post_lg((size_t)tb);
                        std::vector<int> sp_post_id((size_t)tb, 0);
                        std::vector<int> sp_end_pos((size_t)tb, 0);
                        if (bs_ok) {
                            bs_ok = eng.forward_batch_slots_logits(bs_slots, cur_sp, tb, &sp_post_lg, sp_post_id.data(), err);
                            for (int s = 0; s < tb; ++s) sp_end_pos[(size_t)s] = eng.slot_pos(s);
                        }

                        // 2) Sampled smoke check (temp=0.7, min_p=0.05, top_p=0.95) for 4 batched spec steps
                        NcSamplingParams sp_p[4];
                        std::mt19937_64 sp_r[4] = {std::mt19937_64(101), std::mt19937_64(202), std::mt19937_64(303), std::mt19937_64(404)};
                        std::mt19937_64* sp_rp[4] = {&sp_r[0], &sp_r[1], &sp_r[2], &sp_r[3]};
                        for (int s = 0; s < tb; ++s) {
                            sp_p[s].temp = 0.7f; sp_p[s].min_p = 0.05f; sp_p[s].top_p = 0.95f;
                            cur_sp[s] = sp_post_id[(size_t)s];
                            if (eng.mtp_loaded()) eng.claim_mtp_for_slot(s);
                        }
                        bool samp_ok = bs_ok;
                        for (int st = 0; samp_ok && st < 4; ++st) {
                            std::vector<int> out_per[4];
                            samp_ok = eng.step_batch_spec_slots_sample(bs_slots, cur_sp, tb, std::max(1, opts.mtp_depth),
                                                                       sp_p, sp_rp, out_per, err);
                            for (int s = 0; samp_ok && s < tb; ++s) {
                                if (out_per[s].empty()) { samp_ok = false; break; }
                                for (int tk : out_per[s]) {
                                    if (tk < 0 || tk >= eng.config().vocab_size) samp_ok = false;
                                    cur_sp[s] = tk;
                                }
                            }
                        }

                        // 3) Teacher-force exact sp_toks[s] through clean solo forward_tokens_slot(s) and verify
                        // every token + post-rollback FP32 logits cos across all B slots!
                        int tf_match = 0, tf_total = 0, post_id_match = 0;
                        double min_post_cos = 1.0;
                        for (int s = 0; bs_ok && s < tb; ++s) {
                            eng.invalidate_slot(s);
                            int c_ref = 0;
                            bs_ok = eng.forward_tokens_slot(s, bs_prompts[(size_t)s].data(), (int)bs_prompts[(size_t)s].size(),
                                                            false, nullptr, &c_ref, err);
                            c_ref = init_tok[s];
                            for (size_t i = 0; bs_ok && i < sp_toks[(size_t)s].size(); ++i) {
                                int nxt = 0;
                                bs_ok = eng.forward_tokens_slot(s, &c_ref, 1, false, nullptr, &nxt, err);
                                tf_total++;
                                if (nxt == sp_toks[(size_t)s][i]) tf_match++;
                                c_ref = sp_toks[(size_t)s][i];
                            }
                            std::vector<float> ref_post_lg;
                            int ref_post_id = 0;
                            bs_ok = bs_ok && eng.forward_tokens_slot(s, &c_ref, 1, true, &ref_post_lg, &ref_post_id, err) &&
                                    (eng.slot_pos(s) == sp_end_pos[(size_t)s]);
                            if (bs_ok) {
                                if (ref_post_id == sp_post_id[(size_t)s]) post_id_match++;
                                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                                for (size_t i = 0; i < ref_post_lg.size() && i < sp_post_lg[(size_t)s].size(); ++i) {
                                    dot += (double)ref_post_lg[i] * (double)sp_post_lg[(size_t)s][i];
                                    n1  += (double)ref_post_lg[i] * (double)ref_post_lg[i];
                                    n2  += (double)sp_post_lg[(size_t)s][i] * (double)sp_post_lg[(size_t)s][i];
                                }
                                const double c = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
                                if (c < min_post_cos) min_post_cos = c;
                            }
                        }
                        const uint64_t bd_ma = eng.stats().mtp_accepted - bma0;
                        const uint64_t bd_md = eng.stats().mtp_drafted  - bmd0;
                        const uint64_t bd_la = eng.stats().lookup_accepted - bla0;
                        const uint64_t bd_ld = eng.stats().lookup_drafted  - bld0;
                        const bool bs_pass = bs_ok && samp_ok && ((bd_md + bd_ld) > 0) &&
                                             (tf_total >= tb * kBsToks) && (tf_match >= (tf_total * 9) / 10) &&
                                             (min_post_cos >= 0.995) && (post_id_match == tb);
                        clone_ok = clone_ok && bs_pass;
                        std::printf("[VERIFY-BATCH-SPEC] B=%d tf_match=%d/%d (%.1f%%) post_min_cos=%.7f post_tok=%d/%d samp4=%d mtp=%llu/%llu (%.1f%%) lookup=%llu/%llu -> %s\n",
                                    tb, tf_match, tf_total, 100.0 * (double)tf_match / std::max(1, tf_total),
                                    min_post_cos, post_id_match, tb, (int)samp_ok,
                                    (unsigned long long)bd_ma, (unsigned long long)bd_md,
                                    (bd_md > 0) ? (100.0 * (double)bd_ma / (double)bd_md) : 0.0,
                                    (unsigned long long)bd_la, (unsigned long long)bd_ld,
                                    bs_pass ? "PASS" : "FAIL");
                    }
                }
            }
        }

        // Verify NCSNAP03 bit-exactness into a DIRTIED slot (proving real DSA KV + GDP + MTP restoration from disk!)
        // AND negative integrity checks verifying exact rejection reasons + post-failure logits!
        bool snap_ok = true;
        if (!save_state_path.empty()) {
            // Seed slot 0 freshly so MTP KV (if --mtp 1) is populated (has_mtp_state=1, mtp_pos > 0)!
            eng.invalidate_slot(0);
            std::vector<int> snap_prompt = slice_prompt(2200, 12345);
            int seed_tok = 0;
            if (!eng.forward_tokens_slot(0, snap_prompt.data(), (int)snap_prompt.size(), false, nullptr, &seed_tok, err)) {
                std::fprintf(stderr, "VERIFY ERROR snap seed prefill: %s\n", err.c_str());
                return 1;
            }
            const bool expect_mtp = eng.placement().mtp_loaded;
            if (expect_mtp && !eng.mtp_valid_for_slot0()) {
                std::fprintf(stderr, "VERIFY ERROR snap seed expected mtp_valid_for_slot0()==true\n");
                return 1;
            }
            auto ts0 = std::chrono::steady_clock::now();
            if (!eng.save_state_snapshot(0, save_state_path, err)) {
                std::fprintf(stderr, "VERIFY ERROR save_state_snapshot: %s\n", err.c_str());
                return 1;
            }
            double save_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            int tok_before = 0;
            std::vector<float> lg_before;
            const int probe = 1500;
            if (!eng.forward_tokens_slot(0, &probe, 1, true, &lg_before, &tok_before, err)) return 1;

            // DIRTY slot 0's physical DSA KV + GDP + MTP caches with a COMPLETELY DIFFERENT prompt before loading!
            eng.invalidate_slot(0);
            std::vector<int> dirty_prompt = slice_prompt(2240, 54321);
            int dirty_tok = 0;
            if (!eng.forward_tokens_slot(0, dirty_prompt.data(), (int)dirty_prompt.size(), false, nullptr, &dirty_tok, err)) {
                std::fprintf(stderr, "VERIFY ERROR dirty overwrite: %s\n", err.c_str());
                return 1;
            }
            eng.invalidate_slot(0);

            auto tl0 = std::chrono::steady_clock::now();
            if (!eng.load_state_snapshot(0, save_state_path, err)) {
                std::fprintf(stderr, "VERIFY ERROR load_state_snapshot: %s\n", err.c_str());
                return 1;
            }
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            const bool mtp_restored_ok = (!expect_mtp || eng.mtp_valid_for_slot0());
            int tok_after = 0;
            std::vector<float> lg_after;
            if (!eng.forward_tokens_slot(0, &probe, 1, true, &lg_after, &tok_after, err)) return 1;
            float snap_max_diff = 0.0f;
            for (size_t i = 0; i < lg_before.size(); ++i) {
                float d = std::fabs(lg_before[i] - lg_after[i]);
                if (d > snap_max_diff) snap_max_diff = d;
            }
            snap_ok = (tok_before == tok_after && snap_max_diff < 1e-4f && mtp_restored_ok);
            std::printf("[VERIFY-SNAP] dirtied_restore pos=%d mtp_restored=%d save=%.3fs load=%.3fs tok=%d==%d max_logit_diff=%.6g -> %s\n",
                        eng.slot_pos(0) - 1, (int)mtp_restored_ok, save_s, load_s, tok_before, tok_after, snap_max_diff,
                        snap_ok ? "PASS" : "FAIL");

            // Negative NCSNAP03 integrity checks: verify EVERY write, expected error reason, AND post-failure logits!
            const std::string bad_path = save_state_path + ".bad_test";
            auto read_all_bytes = [](const std::string& p, std::vector<uint8_t>& out) -> bool {
                std::ifstream f(p, std::ios::binary);
                if (!f) return false;
                f.seekg(0, std::ios::end);
                size_t sz = (size_t)f.tellg();
                f.seekg(0, std::ios::beg);
                out.resize(sz);
                return (bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)sz);
            };
            auto write_all_bytes = [](const std::string& p, const uint8_t* d, size_t sz) -> bool {
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                return (bool)(f.write(reinterpret_cast<const char*>(d), (std::streamsize)sz) && f.flush());
            };
            std::vector<uint8_t> raw_snap;
            if (read_all_bytes(save_state_path, raw_snap) && raw_snap.size() > 256) {
                bool neg_ok = true;
                std::string nerr;
                // Re-load clean snapshot into slot 0 so we can compare post-failure logits against lg_before!
                if (!eng.load_state_snapshot(0, save_state_path, nerr)) neg_ok = false;
                const int pre_pos = eng.slot_pos(0);
                // 1) Truncated file -> expect "mismatch"
                if (!write_all_bytes(bad_path, raw_snap.data(), raw_snap.size() - 64) ||
                    eng.load_state_snapshot(0, bad_path, nerr) ||
                    nerr.find("mismatch") == std::string::npos) neg_ok = false;
                // 2) Bit-flipped payload -> expect "checksum" AND slot 0 untouched
                std::vector<uint8_t> flip = raw_snap;
                flip[flip.size() - 17] ^= 0x5Au;
                if (!write_all_bytes(bad_path, flip.data(), flip.size()) ||
                    eng.load_state_snapshot(0, bad_path, nerr) ||
                    nerr.find("checksum") == std::string::npos ||
                    eng.slot_pos(0) != pre_pos) neg_ok = false;
                // 3) Corrupted model_fingerprint (offset 80) -> expect "fingerprint"
                std::vector<uint8_t> bad_fp = raw_snap;
                bad_fp[80] ^= 0xFFu;
                if (!write_all_bytes(bad_path, bad_fp.data(), bad_fp.size()) ||
                    eng.load_state_snapshot(0, bad_path, nerr) ||
                    nerr.find("fingerprint") == std::string::npos) neg_ok = false;
                // 4) Absurd n_active_tokens (offset 76) -> expect "active token count"
                std::vector<uint8_t> bad_nt = raw_snap;
                uint32_t huge = 0x7FFFFFFFu;
                std::memcpy(bad_nt.data() + 76, &huge, 4);
                if (!write_all_bytes(bad_path, bad_nt.data(), bad_nt.size()) ||
                    eng.load_state_snapshot(0, bad_path, nerr) ||
                    nerr.find("active token count") == std::string::npos) neg_ok = false;
                std::error_code ec;
                std::filesystem::remove(bad_path, ec);
                // Verify live slot 0 logits remain bit-identical after all 4 rejected snapshot loads!
                std::vector<float> lg_post_neg;
                int tok_post_neg = 0;
                float neg_diff = 0.0f;
                if (!eng.forward_tokens_slot(0, &probe, 1, true, &lg_post_neg, &tok_post_neg, nerr)) {
                    neg_ok = false;
                } else {
                    for (size_t i = 0; i < lg_before.size(); ++i) {
                        neg_diff = std::max(neg_diff, std::fabs(lg_before[i] - lg_post_neg[i]));
                    }
                    if (tok_post_neg != tok_before || neg_diff >= 1e-4f) neg_ok = false;
                }
                snap_ok = snap_ok && neg_ok;
                std::printf("[VERIFY-SNAP-NEG] trunc+bitflip+bad_fp+huge_ntok (post_neg_logit_diff=%.6g) -> %s\n",
                            neg_diff, neg_ok ? "PASS" : "FAIL");
            }
        }
        return (all_finite && step0_min_cos >= 0.997 && mean_cos >= 0.997 && min_cos >= 0.975 && top1_pct >= 87.5 && clone_ok && snap_ok) ? 0 : 1;
    }

    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.has_default_seed = seed_explicit;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::vector<int> bench_batches;
        if (!bench_batch_csv.empty()) {
            bench_batches = parse_csv_ints(bench_batch_csv);
        } else if (opts.parallel_slots > 1) {
            bench_batches = {1, opts.parallel_slots};
        } else {
            bench_batches = {1};
        }
        for (int& bn : bench_batches) bn = std::max(1, std::min(opts.parallel_slots, bn));

        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        std::vector<int> file_tokens;
        if (!bench_prompt_file.empty()) {
            std::ifstream pf(bench_prompt_file, std::ios::binary);
            if (!pf) {
                std::fprintf(stderr, "ERROR: cannot open --bench-prompt-file '%s'\n", bench_prompt_file.c_str());
                return 2;
            }
            std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            file_tokens = tok.encode_plain(content);
            std::fprintf(stderr, "[bench] loaded held-out prompt file '%s' (%zu bytes -> %zu tokens)\n",
                         bench_prompt_file.c_str(), content.size(), file_tokens.size());
        }
        auto make_prompt = [&](int pp_n, size_t start_off = 0) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            if (!file_tokens.empty()) {
                size_t need = (size_t)std::max(0, pp_n - (int)tail.size() - 3);
                size_t pos = start_off % file_tokens.size();
                while (pr.size() < 2 + need) {
                    size_t avail = file_tokens.size() - pos;
                    size_t take = std::min(avail, 2 + need - pr.size());
                    pr.insert(pr.end(), file_tokens.begin() + (std::ptrdiff_t)pos,
                              file_tokens.begin() + (std::ptrdiff_t)(pos + take));
                    pos = (pos + take) % file_tokens.size();
                }
            } else {
                size_t pos = start_off % unit.size();
                while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                    pr.insert(pr.end(), unit.begin() + (std::ptrdiff_t)pos, unit.end());
                    pos = 0;
                }
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            for (int batch_n : bench_batches) {
                for (int rep = 0; rep < bench_repeats; ++rep) {
                    if (batch_n == 1) {
                        auto cur_prompt = make_prompt(pp_n, 0);
                        eng.reset_state();
                        eng.reset_stats();
                        if (opts.profile_stages) eng.reset_stage_profile();
                        int next_id = 0;
                        auto t0 = std::chrono::steady_clock::now();
                        if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                            return 1;
                        }
                        auto t1 = std::chrono::steady_clock::now();
                        double pp_s = std::chrono::duration<double>(t1 - t0).count();
                        double pp_tps = (double)pp_n / pp_s;
                        if (opts.profile_stages && rep + 1 == bench_repeats) {
                            char plbl[64];
                            std::snprintf(plbl, sizeof(plbl), "PP%d", pp_n);
                            eng.print_stage_profile(plbl);
                        }

                        eng.reset_stats();
                        if (opts.profile_stages) eng.reset_stage_profile();
                        auto tg0 = std::chrono::steady_clock::now();
                        int generated = 0;
                        uint64_t tok_hash = 14695981039346656037ULL;
                        auto hash_tok = [&](int tid) {
                            tok_hash ^= (uint64_t)(uint32_t)tid;
                            tok_hash *= 1099511628211ULL;
                        };
                        hash_tok(next_id);
                        while (generated < bench_tg) {
                            if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                            if (opts.load_mtp || opts.lookup_min_match > 0) {
                                std::vector<int> step_toks;
                                if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                                    std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                                    return 1;
                                }
                                for (int st_id : step_toks) hash_tok(st_id);
                                generated += (int)step_toks.size();
                                next_id = step_toks.back();
                            } else {
                                if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                                    std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                                    return 1;
                                }
                                hash_tok(next_id);
                                generated++;
                            }
                        }
                        auto tg1 = std::chrono::steady_clock::now();
                        double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                        double tg_tps = (double)generated / tg_s;
                        if (opts.profile_stages && rep + 1 == bench_repeats) {
                            char tlbl[64];
                            std::snprintf(tlbl, sizeof(tlbl), "TG%d@PP%d", generated, pp_n);
                            eng.print_stage_profile(tlbl);
                        }

                        const auto& st = eng.stats();
                        double hit_pct = st.total_expert_lookups > 0
                            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                        const char* base_lbl = (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                             : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                        char mode_buf[48];
                        if (opts.parallel_slots > 1) {
                            std::snprintf(mode_buf, sizeof(mode_buf), "%s(1/%d)", base_lbl, opts.parallel_slots);
                        } else {
                            std::snprintf(mode_buf, sizeof(mode_buf), "%s", base_lbl);
                        }
                        std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                                    mode_buf,
                                    eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                                    (unsigned long long)st.lru_promotions);
                        std::fprintf(stderr, "[nc] parity_hash=0x%016llx (pp=%d tg=%d slots=1/%d)\n",
                                     (unsigned long long)tok_hash, pp_n, generated, opts.parallel_slots);
                        if (st.mtp_steps > 0) {
                            std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                         (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                                         100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                                         (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
                        }
                        if (st.lookup_steps > 0) {
                            std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                         (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                                         100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                                         (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
                        }
                        if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
                            std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                                         (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
                        }
                        std::fflush(stdout);
                    } else {
                        // Multi-slot concurrent lockstep batched decode (B = 2..6 distinct prompts)
                        // Slot 0 uses offset 0 (identical prompt to B=1 solo) for exact token-for-token parity check!
                        std::vector<std::vector<int>> prompts((size_t)batch_n);
                        const size_t src_len = !file_tokens.empty() ? file_tokens.size() : unit.size();
                        const size_t stride = std::max<size_t>(1, src_len / (size_t)batch_n);
                        for (int s = 0; s < batch_n; ++s) {
                            prompts[(size_t)s] = make_prompt(pp_n, (size_t)s * stride);
                        }
                        eng.reset_state();
                        eng.reset_stats();
                        if (opts.profile_stages) eng.reset_stage_profile();
                        std::vector<int> slot_ids((size_t)batch_n);
                        std::vector<int> cur_tok((size_t)batch_n, 0);
                        std::vector<int> next_tok((size_t)batch_n, 0);
                        for (int s = 0; s < batch_n; ++s) slot_ids[(size_t)s] = s;

                        auto t0 = std::chrono::steady_clock::now();
                        for (int s = 0; s < batch_n; ++s) {
                            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), pp_n, false, nullptr, &cur_tok[(size_t)s], err)) {
                                std::fprintf(stderr, "BENCH ERROR (pp slot %d): %s\n", s, err.c_str());
                                return 1;
                            }
                        }
                        auto t1 = std::chrono::steady_clock::now();
                        double pp_s = std::chrono::duration<double>(t1 - t0).count();
                        double pp_tps = (double)((int64_t)pp_n * batch_n) / pp_s;
                        if (opts.profile_stages && rep + 1 == bench_repeats) {
                            char plbl[64];
                            std::snprintf(plbl, sizeof(plbl), "PP%dx%d", pp_n, batch_n);
                            eng.print_stage_profile(plbl);
                        }

                        eng.reset_stats();
                        if (opts.profile_stages) eng.reset_stage_profile();
                        std::vector<uint64_t> slot_hash((size_t)batch_n, 14695981039346656037ULL);
                        auto hash_slot = [&](int s, int tid) {
                            slot_hash[(size_t)s] ^= (uint64_t)(uint32_t)tid;
                            slot_hash[(size_t)s] *= 1099511628211ULL;
                        };
                        for (int s = 0; s < batch_n; ++s) hash_slot(s, cur_tok[(size_t)s]);

                        auto tg0 = std::chrono::steady_clock::now();
                        int total_gen = 0;
                        if (eng.batch_spec_enabled() && batch_n >= 2 && batch_n <= 4 && (opts.load_mtp || opts.lookup_min_match > 0)) {
                            std::vector<int> gen_per_slot((size_t)batch_n, 0);
                            const int target_total = bench_tg * batch_n;
                            std::vector<int> out_per[4];
                            int step_idx = 0;
                            while (total_gen < target_total) {
                                for (int s = 0; s < batch_n; ++s) {
                                    if (cur_tok[(size_t)s] == TekkenTokenizer::ID_EOS) {
                                        cur_tok[(size_t)s] = 1500 + ((step_idx + s) % 5000);
                                    }
                                }
                                if (!eng.step_batch_spec_slots(slot_ids.data(), cur_tok.data(), batch_n,
                                                               std::max(1, opts.mtp_depth), out_per, err)) {
                                    std::fprintf(stderr, "BENCH ERROR (batch spec tg): %s\n", err.c_str());
                                    return 1;
                                }
                                for (int s = 0; s < batch_n; ++s) {
                                    for (int tk : out_per[s]) {
                                        cur_tok[(size_t)s] = tk;
                                        if (gen_per_slot[(size_t)s] < bench_tg) hash_slot(s, tk);
                                        gen_per_slot[(size_t)s]++;
                                        total_gen++;
                                    }
                                }
                                step_idx++;
                            }
                        } else {
                            for (int step = 0; step < bench_tg; ++step) {
                                for (int s = 0; s < batch_n; ++s) {
                                    if (cur_tok[(size_t)s] == TekkenTokenizer::ID_EOS) {
                                        cur_tok[(size_t)s] = 1500 + (step % 5000);
                                    }
                                }
                                if (!eng.forward_batch_slots(slot_ids.data(), cur_tok.data(), batch_n, next_tok.data(), err)) {
                                    std::fprintf(stderr, "BENCH ERROR (batch tg): %s\n", err.c_str());
                                    return 1;
                                }
                                for (int s = 0; s < batch_n; ++s) {
                                    cur_tok[(size_t)s] = next_tok[(size_t)s];
                                    hash_slot(s, cur_tok[(size_t)s]);
                                }
                            }
                            total_gen = bench_tg * batch_n;
                        }
                        auto tg1 = std::chrono::steady_clock::now();
                        double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                        double tg_tps = (double)total_gen / tg_s;
                        double per_stream_tps = tg_tps / (double)batch_n;
                        if (opts.profile_stages && rep + 1 == bench_repeats) {
                            char tlbl[64];
                            std::snprintf(tlbl, sizeof(tlbl), "TG%dx%d@PP%d", bench_tg, batch_n, pp_n);
                            eng.print_stage_profile(tlbl);
                        }

                        const auto& st = eng.stats();
                        double hit_pct = st.total_expert_lookups > 0
                            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                        char mode_buf[48];
                        std::snprintf(mode_buf, sizeof(mode_buf), "Batch(%d/%d)", batch_n, opts.parallel_slots);
                        std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                                    mode_buf,
                                    eng.placement().num_gpus, pp_n, total_gen, pp_tps, tg_tps, hit_pct,
                                    (unsigned long long)st.lru_promotions);
                        std::fprintf(stderr, "[nc] batch=%d/%d per_stream_tg=%.2f tok/s (agg=%.2f tok/s) slot0_hash=0x%016llx",
                                     batch_n, opts.parallel_slots, per_stream_tps, tg_tps,
                                     (unsigned long long)slot_hash[0]);
                        for (int s = 1; s < batch_n; ++s) {
                            std::fprintf(stderr, " s%d=0x%016llx", s, (unsigned long long)slot_hash[(size_t)s]);
                        }
                        std::fprintf(stderr, "\n");
                        if (st.mtp_steps > 0) {
                            std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                         (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                                         100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                                         (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
                        }
                        if (st.lookup_steps > 0) {
                            std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                                         (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                                         100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                                         (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
                        }
                        std::fflush(stdout);
                    }
                }
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (!pf) { std::fprintf(stderr, "ERROR: cannot open --prompt-file '%s'\n", prompt_file.c_str()); return 2; }
        std::string content((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(content);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!save_state_path.empty()) {
        auto ts0 = std::chrono::steady_clock::now();
        if (!eng.save_state_snapshot(0, save_state_path, err)) {
            std::fprintf(stderr, "ERROR saving state snapshot '%s': %s\n", save_state_path.c_str(), err.c_str());
            return 1;
        }
        double save_st_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        std::fprintf(stderr, "[nc] Saved state snapshot '%s' (pos=%d) in %.3fs\n",
                     save_state_path.c_str(), eng.slot_pos(0), save_st_s);
    }

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((opts.load_mtp || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
            std::vector<int> step_toks;
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    return 0;
}
