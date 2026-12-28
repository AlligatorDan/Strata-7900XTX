// engine/src/glimmer/glimmer_main.cpp - CLI, --info, --jobs, --bench-batch, --serve (C1-C64), and --serve-stdio runner for Muse-Glimmer 1.5 GGUF

#include "glimmer_engine.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::glimmer;

#ifndef GLIMMER_VERSION
#define GLIMMER_VERSION "0.1.90"
#endif
static constexpr const char* kStrataGlimmerVersion = GLIMMER_VERSION;

static std::string percent_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            const int hi = hex_val(in[i + 1]);
            const int lo = hex_val(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

// ---- Non-blocking / blocking line reader for --serve ----

class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_ || quit_seen_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    bool try_next(std::string& out, bool& out_eof) {
        std::lock_guard<std::mutex> lk(m_);
        if (!q_.empty()) {
            out = std::move(q_.front());
            q_.pop_front();
            out_eof = false;
            return true;
        }
        out_eof = eof_ || quit_seen_;
        return false;
    }
    bool eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_;
    }
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        while (!q_.empty() && (q_.front() == "BYIELD" || q_.front().rfind("BYIELD ", 0) == 0)) {
            q_.pop_front();
        }
        if (q_.empty()) return false;
        if (q_.front() != "STOP") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    void drain_async_batch_ctl(std::vector<int>& out_bstop_slots, bool* out_stop_seen = nullptr) {
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = q_.begin(); it != q_.end();) {
            if (*it == "BYIELD" || it->rfind("BYIELD ", 0) == 0) {
                it = q_.erase(it);
            } else if (*it == "STOP" && out_stop_seen != nullptr) {
                *out_stop_seen = true;
                it = q_.erase(it);
            } else if (it->rfind("BSTOP ", 0) == 0) {
                const char* p = it->c_str() + 6;
                char* endp = nullptr;
                const long v = std::strtol(p, &endp, 10);
                if (endp != p && *endp == '\0' && v >= 0 && v < 1024) {
                    out_bstop_slots.push_back(static_cast<int>(v));
                }
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            const bool is_quit = (line == "QUIT");
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(std::move(line));
                if (is_quit) quit_seen_ = true;
            }
            cv_.notify_all();
            if (is_quit) return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
        }
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    bool eof_ = false;
    bool quit_seen_ = false;
};

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += static_cast<char>(c);
            }
        }
    }
    return o + "\"";
}

bool write_text_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

// ---- Header-only --info & --export-tokenizer (uses glimmer_gguf.hpp, zero GPU init) ----

int print_model_info(const std::string& path, bool show_kv) {
    GgufReader r = GgufReader::open(path, /*use_mmap=*/false);
    const std::string arch = r.get_str("general.architecture", "muse-glimmer");
    const std::string p = arch + ".";
    const uint32_t layers = r.get_u32(p + "block_count", 0);
    const uint32_t hidden = r.get_u32(p + "embedding_length", 0);
    const uint32_t ffn = r.get_u32(p + "feed_forward_length", 0);
    const uint32_t heads = r.get_u32(p + "attention.head_count", 0);
    const uint32_t kv_heads = r.get_u32(p + "attention.head_count_kv", 0);
    uint32_t vocab = r.get_u32(p + "vocab_size", 0);
    if (vocab == 0) {
        if (const auto* tok_arr = r.get_meta("tokenizer.ggml.tokens");
            tok_arr && tok_arr->type == GgufValType::ARRAY) {
            vocab = static_cast<uint32_t>(tok_arr->items.size());
        } else if (const auto* emb = r.find_tensor("token_embd.weight");
                   emb && emb->dims.size() >= 2) {
            vocab = static_cast<uint32_t>(emb->dims[1]);
        }
    }
    const uint32_t ctx = r.get_u32(p + "context_length", 0);
    std::printf("arch=%s layers=%u hidden=%u ffn=%u heads=%u kv_heads=%u vocab=%u ctx=%u\n",
                arch.c_str(), layers, hidden, ffn, heads, kv_heads, vocab, ctx);

    if (show_kv) {
        struct QSum {
            size_t count = 0;
            uint64_t bytes = 0;
        };
        std::map<int, QSum> qsums;
        size_t total_tensors = 0;
        uint64_t total_bytes = 0;
        for (size_t s = 0; s < r.shard_count(); ++s) {
            for (const auto& t : r.shard(s).tensors()) {
                uint64_t b = 0;
                try {
                    b = tensor_payload_bytes(t.qtype, t.dims);
                } catch (...) {
                    b = 0;
                }
                auto& qs = qsums[t.qtype];
                qs.count += 1;
                qs.bytes += b;
                total_tensors += 1;
                total_bytes += b;
            }
        }
        std::printf("shards=%zu tensors=%zu total_gib=%.2f",
                    r.shard_count(), total_tensors,
                    static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
        for (const auto& [qt, qs] : qsums) {
            std::printf(" %s=%zu(%.2fGiB)",
                        qtype_name(qt), qs.count,
                        static_cast<double>(qs.bytes) / (1024.0 * 1024.0 * 1024.0));
        }
        std::printf("\n");

        static const char* kKeyTensors[] = {
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_gate.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        };
        bool first = true;
        for (const char* name : kKeyTensors) {
            const auto* ti = r.find_tensor(name);
            if (!ti) continue;
            std::printf("%s%s=%s", first ? "key_qtypes: " : " ", name, qtype_name(ti->qtype));
            first = false;
        }
        if (!first) std::printf("\n");
    }
    return 0;
}

int export_tokenizer(const std::string& path, const std::string& dir) {
    GgufReader r = GgufReader::open(path, /*use_mmap=*/false);
    const std::vector<std::string> tokens = r.get_str_array("tokenizer.ggml.tokens");
    if (tokens.empty()) {
        std::fprintf(stderr, "strata-glimmer: no tokenizer.ggml.tokens in %s\n", path.c_str());
        return 1;
    }
    std::error_code ec;
    if (std::filesystem::exists(dir + "/vocab.json", ec)) {
        std::printf("%s already has a tokenizer; nothing written\n", dir.c_str());
        return 0;
    }
    const std::vector<std::string> merges = r.get_str_array("tokenizer.ggml.merges");
    const std::string pre = r.get_str("tokenizer.ggml.pre", "gpt2");
    const std::string tmpl = r.get_str("tokenizer.chat_template", "");
    const int64_t bos = r.has_key("tokenizer.ggml.bos_token_id")
                            ? r.get_meta("tokenizer.ggml.bos_token_id")->as_i64()
                            : -1;
    const int64_t eos = r.has_key("tokenizer.ggml.eos_token_id")
                            ? r.get_meta("tokenizer.ggml.eos_token_id")->as_i64()
                            : -1;
    std::vector<int64_t> tok_types;
    if (const auto* ty_meta = r.get_meta("tokenizer.ggml.token_type");
        ty_meta && ty_meta->type == GgufValType::ARRAY) {
        tok_types.reserve(ty_meta->items.size());
        for (const auto& item : ty_meta->items) tok_types.push_back(item.as_i64());
    }

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) vocab += ',';
        vocab += json_str(tokens[i]) + ":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < tok_types.size(); ++i) types += (i ? "," : "") + std::to_string(tok_types[i]);
    types += "]";
    std::string merges_txt;
    for (const std::string& m : merges) merges_txt += m + "\n";
    const std::string cfg = "{\n \"model\": \"gpt2\",\n \"pre\": " + json_str(pre.empty() ? "gpt2" : pre) +
                            ",\n \"vocab_size\": " + std::to_string(tokens.size()) +
                            ",\n \"n_merges\": " + std::to_string(merges.size()) +
                            ",\n \"special_ids\": {" +
                            (bos >= 0 ? "\"bos\":" + std::to_string(bos) : "") +
                            (bos >= 0 && eos >= 0 ? "," : "") +
                            (eos >= 0 ? "\"eos\":" + std::to_string(eos) : "") +
                            "},\n \"add_bos_token\": false,\n \"source\": " +
                            json_str("Muse Glimmer GGUF metadata") + "\n}\n";
    std::filesystem::create_directories(dir, ec);
    std::string err;
    if (!write_text_file(dir + "/vocab.json", vocab, err) ||
        !write_text_file(dir + "/merges.txt", merges_txt, err) ||
        !write_text_file(dir + "/token_type.json", types, err) ||
        !write_text_file(dir + "/tokenizer.json", cfg, err) ||
        (!tmpl.empty() && !write_text_file(dir + "/chat_template.jinja", tmpl, err))) {
        std::fprintf(stderr, "strata-glimmer: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n",
                dir.c_str(), tokens.size(), merges.size(), tok_types.size(), tmpl.size());
    return 0;
}

// ---- Parsing helpers ----

struct ServeRequest {
    int slot = -1;
    int max_new = 1;
    int pos0_override = -1;
    SampleOptions smp;
    bool ignore_eos = false;
    bool cache_prompt = true;
    bool ephemeral = false;
    std::vector<std::string> images;
    std::vector<int32_t> ids;
};

bool is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

bool parse_strict_float(const std::string& s, float& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    size_t idx = (s[0] == '+' || s[0] == '-') ? 1 : 0;
    if (idx + 1 < s.size() && s[idx] == '0' && (s[idx + 1] == 'x' || s[idx + 1] == 'X')) return false;
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(d)) return false;
    if (std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<long long>(INT_MIN) || v > static_cast<long long>(INT_MAX)) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_csv_ids(const std::string& csv, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    for (std::size_t i = 0; i < csv.size();) {
        const std::size_t c = csv.find(',', i);
        const std::string t = csv.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!t.empty()) {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(t.c_str(), &end, 10);
            if (errno != 0 || end != t.c_str() + t.size() || v < 0 || v > 0x7fffffffLL) {
                err = "token id outside valid int32 range: " + t;
                return false;
            }
            out.push_back(static_cast<int32_t>(v));
        }
        if (c == std::string::npos) break;
        i = c + 1;
    }
    return !out.empty();
}

std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> f;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        const std::size_t s = i;
        while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    return f;
}

bool parse_kv_params(const std::vector<std::string>& f, std::size_t begin_idx, std::size_t end_idx,
                     ServeRequest& r, std::string& err) {
    for (std::size_t i = begin_idx; i < end_idx; ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") r.smp.temperature = static_cast<float>(std::atof(v.c_str()));
        else if (k == "top_p") r.smp.top_p = static_cast<float>(std::atof(v.c_str()));
        else if (k == "top_k") r.smp.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.smp.min_p = static_cast<float>(std::atof(v.c_str()));
        else if (k == "penalty_repeat") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv) || fv <= 0.0f) {
                err = "invalid penalty_repeat (must be finite and > 0)";
                return false;
            }
            r.smp.penalty_repeat = fv;
        } else if (k == "penalty_freq") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_freq (must be finite)";
                return false;
            }
            r.smp.penalty_freq = fv;
        } else if (k == "penalty_present") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_present (must be finite)";
                return false;
            }
            r.smp.penalty_present = fv;
        } else if (k == "penalty_last_n") {
            int iv = 0;
            if (!parse_strict_int(v, iv)) {
                err = "invalid penalty_last_n (must be an int32 integer)";
                return false;
            }
            r.smp.penalty_last_n = iv;
        } else if (k == "ignore_eos") r.ignore_eos = (v == "1");
        else if (k == "cache_prompt") r.cache_prompt = (v != "0");
        else if (k == "ephemeral") r.ephemeral = (v == "1");
        else if (k == "pos0") r.pos0_override = std::atoi(v.c_str());
        else if (k == "image" && !v.empty()) r.images.push_back(percent_decode(v));
        else if (k == "seed") r.smp.seed = std::strtoull(v.c_str(), nullptr, 10);
    }
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

bool parse_gen(const std::string& line, ServeRequest& r, std::string& err) {
    const auto f = split_ws(line);
    if (f.size() < 3) { err = "GEN needs a token count and ids"; return false; }
    if (!parse_strict_int(f[1], r.max_new) || r.max_new < 1) {
        err = "GEN max_new must be at least 1";
        return false;
    }
    if (!parse_kv_params(f, 2, f.size() - 1, r, err)) return false;
    if (!parse_csv_ids(f.back(), r.ids, err)) {
        if (err.empty()) err = "GEN had no ids";
        return false;
    }
    return true;
}

bool parse_bgen(const std::string& line, ServeRequest& r, std::string& err) {
    const auto f = split_ws(line);
    if (f.size() < 4) { err = "BGEN needs <slot> <max_new> [params] <ids>"; return false; }
    if (!parse_strict_int(f[1], r.slot) || r.slot < 0) {
        err = "BGEN slot must be a non-negative integer";
        return false;
    }
    if (!parse_strict_int(f[2], r.max_new) || r.max_new < 1) {
        err = "BGEN max_new must be at least 1";
        return false;
    }
    if (!parse_kv_params(f, 3, f.size() - 1, r, err)) return false;
    if (!parse_csv_ids(f.back(), r.ids, err)) {
        if (err.empty()) err = "BGEN had no ids";
        return false;
    }
    return true;
}

// ---- C1..C64 line protocol (--serve) ----

struct BatchSlotState {
    bool active = false;
    bool ignore_eos = false;
    int max_new = 0;
    int generated = 0;
    std::chrono::steady_clock::time_point start_tp{};
};

int run_serve_line_proto(GlimmerEngine& engine, int capacity, int gpus) {
    const auto& cfg = engine.config();
    const auto& ri = engine.runtime_info();
    const int n_slots = std::max(1, engine.batch_slots());
    std::vector<BatchSlotState> slots(static_cast<size_t>(n_slots));
#if defined(STRATA_GLIMMER_HIP)
    const bool bco_enabled = []() {
        const char* e = std::getenv("GLIMMER_BCO");
        return e && e[0] == '1';
    }() && (n_slots > 1);
    std::vector<GlimmerEngine::CoalescePrompt> pending_bco;
    struct BcoFollowerAccounting {
        bool valid = false;
        std::vector<int32_t> prompt_ids;
        int true_reused = 0;
        double attributed_ms = 0.0;
    };
    std::vector<BcoFollowerAccounting> bco_follower_acct(static_cast<size_t>(n_slots));
#else
    const bool bco_enabled = false;
#endif

    std::printf("INFO engine=%s arch=muse-glimmer backend=cuda gpus=%d vocab=%d batch_slots=%d "
                "kv_global=%s kv_swa=%s mtp=%d images=%d prefix_cache=1 bco=%d\n",
                kStrataGlimmerVersion,
                gpus,
                cfg.vocab_size,
                n_slots,
                ri.global_kv_name.empty() ? "auto" : ri.global_kv_name.c_str(),
                ri.swa_kv_name.empty() ? "auto" : ri.swa_kv_name.c_str(),
                ri.dflash_loaded ? 1 : 0,
                engine.has_mmproj() ? 1 : 0,
                bco_enabled ? 1 : 0);
    std::printf("READY %d stop\n", capacity);
    std::fflush(stdout);

    auto in = Lines::start();
    std::string line;
    bool eof_seen = false;

    auto elapsed_ms_since = [](std::chrono::steady_clock::time_point tp) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
    };

    auto cancel_slot = [&](int slot, const char* reason) {
        if (slot < 0 || slot >= n_slots) return;
        auto& st = slots[static_cast<size_t>(slot)];
        if (!st.active) return;
        engine.batch_cancel(slot);
        std::printf("BDONE %d %d %s %.1f\n", slot, st.generated, reason, elapsed_ms_since(st.start_tp));
        std::fflush(stdout);
        st = BatchSlotState{};
    };

    auto emit_batch_steps = [&](const std::vector<BatchSlotStep>& steps) {
        for (const auto& step : steps) {
            if (step.slot < 0 || step.slot >= n_slots) continue;
            auto& st = slots[static_cast<size_t>(step.slot)];
            std::printf("BT %d %d\n", step.slot, static_cast<int>(step.token_id));
            st.generated = (step.generated > 0) ? step.generated : (st.generated + 1);
            const bool is_eos = !st.ignore_eos &&
                                (step.token_id == cfg.eos_id || step.token_id == cfg.eot_id);
            if (step.finished || is_eos) {
                const char* reason = is_eos ? "stop"
                                   : (!step.finish_reason.empty() ? step.finish_reason.c_str() : "length");
                if (!step.finished && is_eos) {
                    engine.batch_cancel(step.slot);
                }
                const double dms = (step.decode_ms > 0.0) ? step.decode_ms : elapsed_ms_since(st.start_tp);
                std::printf("BDONE %d %d %s %.1f\n", step.slot, st.generated, reason, dms);
                st = BatchSlotState{};
            }
        }
        if (!steps.empty()) std::fflush(stdout);
    };

#if defined(STRATA_GLIMMER_HIP)
    const bool interleave_prefill = []() {
        const char* e = std::getenv("GLIMMER_INTERLEAVE_PREFILL");
        return !(e && e[0] == '0');
    }();
    const int interleave_steps_override = []() {
        const char* e = std::getenv("GLIMMER_INTERLEAVE_STEPS");
        return (e && *e) ? std::max(0, std::atoi(e)) : 0;
    }();
#endif

    while (true) {
        const bool batch_busy = (engine.batch_active_count() > 0);
        bool have_line = false;
        if (batch_busy) {
            have_line = in->try_next(line, eof_seen);
            if (!have_line) {
                std::vector<BatchSlotStep> steps;
                const bool stepped = engine.batch_step(steps);
                emit_batch_steps(steps);
                if (!stepped && engine.batch_active_count() == 0 && eof_seen) return 0;
                if (!stepped) {
                    // Safety exit if engine cannot advance while EOF was already received.
                    for (int s = 0; s < n_slots; ++s) {
                        if (slots[static_cast<size_t>(s)].active) cancel_slot(s, "cancel");
                    }
                    if (eof_seen) return 0;
                }
                continue;
            }
        } else {
            if (!in->next(line)) return 0;
        }

        if (line.empty()) continue;
        if (line == "QUIT") {
            for (int s = 0; s < n_slots; ++s) {
                if (slots[static_cast<size_t>(s)].active) engine.batch_cancel(s);
            }
            return 0;
        }
        if (line == "STOP") {
#if defined(STRATA_GLIMMER_HIP)
            pending_bco.clear();
            for (auto& a : bco_follower_acct) a = BcoFollowerAccounting{};
#endif
            for (int s = 0; s < n_slots; ++s) {
                if (slots[static_cast<size_t>(s)].active) cancel_slot(s, "cancel");
            }
            continue;
        }
        if (line == "BYIELD" || line.rfind("BYIELD ", 0) == 0) {
            // Silently ignore BYIELD (#656): interleaved prefill already yields decode steps every chunk;
            // never emit an unsolicited ERR on stdout (which desynchronizes server.py's control queue).
            continue;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            int slot = -1;
            const auto f = split_ws(line);
            if (f.size() != 2 || !parse_strict_int(f[1], slot) || slot < 0 || slot >= n_slots) {
                std::printf("ERR BSTOP requires valid <slot>\n");
                std::fflush(stdout);
                continue;
            }
#if defined(STRATA_GLIMMER_HIP)
            pending_bco.erase(
                std::remove_if(pending_bco.begin(), pending_bco.end(),
                               [slot](const GlimmerEngine::CoalescePrompt& p) { return p.slot == slot; }),
                pending_bco.end());
            bco_follower_acct[static_cast<size_t>(slot)] = BcoFollowerAccounting{};
#endif
            cancel_slot(slot, "cancel");
            continue;
        }
#if defined(STRATA_GLIMMER_HIP)
        if (line.rfind("BCO ", 0) == 0) {
            // BCO is sent fire-and-forget immediately before the lead BGEN: NEVER emit ERR on stdout
            // (which would poison the lead BGEN's control queue in server.py). Log rejections to stderr
            // and let the follower seamlessly fall back to its own ordinary BGEN.
            if (!bco_enabled) {
                std::fprintf(stderr, "[glimmer] BCO ignored: GLIMMER_BCO=0\n");
                continue;
            }
            const auto f = split_ws(line);
            int bco_slot = -1;
            std::vector<int32_t> bco_ids;
            std::string bco_err;
            if (f.size() != 3 || !parse_strict_int(f[1], bco_slot) || bco_slot < 0 || bco_slot >= n_slots) {
                std::fprintf(stderr, "[glimmer] BCO ignored: invalid slot/args\n");
                continue;
            }
            if (slots[static_cast<size_t>(bco_slot)].active) {
                std::fprintf(stderr, "[glimmer] BCO ignored: slot %d active\n", bco_slot);
                continue;
            }
            if (!parse_csv_ids(f[2], bco_ids, bco_err) || bco_ids.size() < 2) {
                std::fprintf(stderr, "[glimmer] BCO ignored: %s\n", bco_err.empty() ? "prompt < 2 tokens" : bco_err.c_str());
                continue;
            }
            if (static_cast<int>(bco_ids.size()) > capacity) {
                std::fprintf(stderr, "[glimmer] BCO ignored: slot %d prompt %zu > capacity %d\n", bco_slot, bco_ids.size(), capacity);
                continue;
            }
            bool bad_id = false;
            for (int32_t id : bco_ids) bad_id = bad_id || id < 0 || id >= cfg.vocab_size;
            if (bad_id) {
                std::fprintf(stderr, "[glimmer] BCO ignored: token outside vocabulary\n");
                continue;
            }
            // Replace any stale queued entry for bco_slot rather than rejecting.
            pending_bco.erase(
                std::remove_if(pending_bco.begin(), pending_bco.end(),
                               [bco_slot](const GlimmerEngine::CoalescePrompt& p) { return p.slot == bco_slot; }),
                pending_bco.end());
            bco_follower_acct[static_cast<size_t>(bco_slot)] = BcoFollowerAccounting{};
            engine.set_next_ephemeral(bco_slot, false);
            pending_bco.push_back(GlimmerEngine::CoalescePrompt{bco_slot, std::move(bco_ids)});
            std::printf("BCOK %d %d\n", bco_slot, static_cast<int>(pending_bco.back().prompt_ids.size()));
            std::fflush(stdout);
            continue;
        }
#endif
        if (line.rfind("BGEN ", 0) == 0) {
#if defined(STRATA_GLIMMER_HIP)
            // Always take ownership of pending_bco at BGEN entry so validation/cancel errors never leak stale followers.
            std::vector<GlimmerEngine::CoalescePrompt> bco_batch = std::move(pending_bco);
            pending_bco.clear();
#endif
            ServeRequest r;
            std::string err;
            if (!parse_bgen(line, r, err)) {
                std::printf("ERR BGEN: %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (r.slot < 0 || r.slot >= n_slots) {
                std::fprintf(stderr, "[glimmer] BGEN slot %d out of range [0, %d)\n", r.slot, n_slots);
                std::printf("ERR BGEN: slot %d out of range [0, %d)\n", r.slot, n_slots);
                std::fflush(stdout);
                continue;
            }
            if (slots[static_cast<size_t>(r.slot)].active) {
                std::printf("ERR BGEN: slot %d busy\n", r.slot);
                std::fflush(stdout);
                continue;
            }
            bool bad = false;
            for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
            if (bad) {
                std::printf("ERR BGEN: token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }
#if defined(STRATA_GLIMMER_HIP)
            engine.set_next_ephemeral(r.slot, r.ephemeral);
#endif
            try {
                int32_t first_tok = 0;
                bool done = false;
                double prompt_ms = 0.0;
                int reused = 0;
                std::string berr;
#if defined(STRATA_GLIMMER_HIP)
                // Consume any saved follower accounting from a preceding coalesced pass on this slot.
                double bco_ms = 0.0;
                int bco_true_reused = -1;
                {
                    auto& fa = bco_follower_acct[static_cast<size_t>(r.slot)];
                    if (fa.valid && fa.prompt_ids == r.ids) {
                        bco_true_reused = fa.true_reused;
                        bco_ms = fa.attributed_ms;
                    }
                    fa = BcoFollowerAccounting{};
                }
                bool admit_cancelled = false;
                {
                    // Drain any STOP/BSTOP already queued before prefill begins so an already-disconnected
                    // client aborts immediately without blocking the control line.
                    std::vector<int> pre_stops;
                    bool pre_stop_seen = false;
                    in->drain_async_batch_ctl(pre_stops, &pre_stop_seen);
                    for (int s : pre_stops) {
                        bco_batch.erase(
                            std::remove_if(bco_batch.begin(), bco_batch.end(),
                                           [s](const GlimmerEngine::CoalescePrompt& p) { return p.slot == s; }),
                            bco_batch.end());
                        if (s >= 0 && s < n_slots) bco_follower_acct[static_cast<size_t>(s)] = BcoFollowerAccounting{};
                        if (s == r.slot) admit_cancelled = true;
                        else cancel_slot(s, "cancel");
                    }
                    if (pre_stop_seen) admit_cancelled = true;
                }
                if (admit_cancelled) {
                    std::printf("DONE 0 %d 0.0 0.0 cancel 0 0 0\n", static_cast<int>(r.ids.size()));
                    std::printf("BADM %d 0\n", r.slot);
                    std::fflush(stdout);
                    continue;
                }
                auto on_slice = [&](int done_toks, int total_toks, double elapsed_ms) -> bool {
                    std::vector<int> stops;
                    bool stop_seen = false;
                    in->drain_async_batch_ctl(stops, &stop_seen);
                    for (int s : stops) {
                        if (s >= 0 && s < n_slots) bco_follower_acct[static_cast<size_t>(s)] = BcoFollowerAccounting{};
                        if (s == r.slot) admit_cancelled = true;
                        else cancel_slot(s, "cancel");
                    }
                    if (stop_seen) admit_cancelled = true;
                    if (admit_cancelled) return false;
                    std::printf("PP %d %d %.1f\n", done_toks, total_toks, elapsed_ms);
                    std::fflush(stdout);
                    if (!interleave_prefill || engine.batch_active_count() <= 0) return true;
                    const int rem = std::max(0, total_toks - done_toks);
                    const int n_dec = (interleave_steps_override > 0)
                                          ? interleave_steps_override
                                          : ((rem <= 4096) ? 4 : ((rem <= 16384) ? 3 : 2));
                    std::vector<BatchSlotStep> steps;
                    for (int di = 0; di < n_dec && engine.batch_active_count() > 0; ++di) {
                        steps.clear();
                        if (!engine.batch_step(steps)) break;
                        emit_batch_steps(steps);
                    }
                    // Re-check for STOP/BSTOP that arrived during the interleaved decode steps.
                    stops.clear();
                    stop_seen = false;
                    in->drain_async_batch_ctl(stops, &stop_seen);
                    for (int s : stops) {
                        if (s >= 0 && s < n_slots) bco_follower_acct[static_cast<size_t>(s)] = BcoFollowerAccounting{};
                        if (s == r.slot) admit_cancelled = true;
                        else cancel_slot(s, "cancel");
                    }
                    if (stop_seen) admit_cancelled = true;
                    return !admit_cancelled;
                };
                if (bco_enabled && !bco_batch.empty()) {
                    // Consume all queued BCO followers excluding any stale entry matching r.slot.
                    std::vector<GlimmerEngine::CoalescePrompt> followers;
                    for (auto& p : bco_batch) {
                        if (p.slot != r.slot) followers.push_back(std::move(p));
                    }
                    if (!followers.empty()) {
                        double co_ms = 0.0;
                        int co_lead_reused = -1;
                        std::vector<GlimmerEngine::CoalesceResult> co_fres;
                        std::string cerr;
                        const bool co_ok = engine.batch_prefill_coalesced(
                            r.slot, r.ids, followers, co_ms, co_lead_reused, co_fres, cerr, on_slice);
                        if (co_ms > 0.0) bco_ms += co_ms;
                        if (co_lead_reused >= 0) bco_true_reused = co_lead_reused;
                        for (const auto& fr : co_fres) {
                            if (fr.slot >= 0 && fr.slot < n_slots) {
                                for (const auto& f : followers) {
                                    if (f.slot == fr.slot) {
                                        auto& fa = bco_follower_acct[static_cast<size_t>(fr.slot)];
                                        fa.valid = true;
                                        fa.prompt_ids = f.prompt_ids;
                                        fa.true_reused = fr.true_reused;
                                        fa.attributed_ms = fr.attributed_ms;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!co_ok) {
                            if (admit_cancelled) {
                                const int cancel_reused = std::max(0, bco_true_reused);
                                if (cancel_reused > 0) std::printf("RESUME %d\n", cancel_reused);
                                std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 %d\n",
                                            static_cast<int>(r.ids.size()), bco_ms, cancel_reused);
                                std::printf("BADM %d 0\n", r.slot);
                                std::fflush(stdout);
                                continue;
                            }
                            std::fprintf(stderr, "[glimmer] BCO fallback to sequential BGEN: %s\n", cerr.c_str());
                        }
                    }
                }
                const bool admitted = engine.batch_admit(
                    r.slot, r.ids, r.max_new, r.smp, first_tok, done, prompt_ms, reused, berr, on_slice);
                if (bco_ms > 0.0) prompt_ms += bco_ms;
                if (bco_true_reused >= 0) reused = bco_true_reused;
                if (!admitted && admit_cancelled) {
                    if (reused > 0) {
                        std::printf("RESUME %d\n", reused);
                    }
                    std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 %d\n",
                                static_cast<int>(r.ids.size()), prompt_ms, reused);
                    std::printf("BADM %d 0\n", r.slot);
                    std::fflush(stdout);
                    continue;
                }
#else
                const bool admitted = engine.batch_admit(
                    r.slot, r.ids, r.max_new, r.smp, first_tok, done, prompt_ms, reused, berr);
#endif
                if (!admitted) {
                    const std::string msg = berr.empty() ? "slot rejected" : berr;
                    std::fprintf(stderr, "[glimmer] BGEN slot %d rejected: %s\n", r.slot, msg.c_str());
                    std::printf("ERR BGEN: %s\n", msg.c_str());
                    std::fflush(stdout);
                    continue;
                }
                const bool is_eos = !r.ignore_eos && (first_tok == cfg.eos_id || first_tok == cfg.eot_id);
                const bool finished_now = (done || is_eos || r.max_new <= 1);
                if (finished_now && !done) {
                    engine.batch_cancel(r.slot);
                }
                const char* finish_str = is_eos ? "stop" : (finished_now ? "length" : "continue");
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                }
                std::printf("T %d\n", static_cast<int>(first_tok));
                std::printf("DONE 1 %d %.1f 0.0 %s 0 0 %d\n",
                            static_cast<int>(r.ids.size()), prompt_ms, finish_str, reused);
                if (finished_now) {
                    std::printf("BADM %d 0\n", r.slot);
                    slots[static_cast<size_t>(r.slot)] = BatchSlotState{};
                } else {
                    auto& st = slots[static_cast<size_t>(r.slot)];
                    st.active = true;
                    st.ignore_eos = r.ignore_eos;
                    st.max_new = r.max_new;
                    st.generated = 1;
                    st.start_tp = std::chrono::steady_clock::now();
                    std::printf("BADM %d 1\n", r.slot);
                }
                std::fflush(stdout);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[glimmer] BGEN slot %d error: %s\n", r.slot, e.what());
                std::printf("ERR BGEN: %s\n", e.what());
                std::fflush(stdout);
            }
            continue;
        }
        if (line.rfind("PREFILL ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR PREFILL unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(8));
            int pos0 = 0;
            std::string csv;
            if (!(iss >> pos0 >> csv) || pos0 < 0 || csv.empty()) {
                std::printf("ERR PREFILL requires <pos0> <id,id,...>\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> pids;
            std::string perr;
            if (!parse_csv_ids(csv, pids, perr)) {
                std::printf("ERR %s\n", perr.empty() ? "PREFILL had no ids" : perr.c_str());
                std::fflush(stdout);
                continue;
            }
            try {
                engine.prefill_tokens(pids.data(), static_cast<int>(pids.size()), pos0);
                std::printf("PREFILL_OK %d\n", pos0 + static_cast<int>(pids.size()));
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("ENC_IMG ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR ENC_IMG unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(8));
            int pos0 = 0;
            std::string ipath;
            if (!(iss >> pos0 >> ipath) || pos0 < 0 || ipath.empty()) {
                std::printf("ERR ENC_IMG requires <pos0> <image_path>\n");
                std::fflush(stdout);
                continue;
            }
            ipath = percent_decode(ipath);
            try {
                int n_tok = 0;
                std::string verr;
                if (!engine.encode_and_ingest_image(ipath, pos0, n_tok, verr)) {
                    std::printf("ERR %s\n", verr.c_str());
                } else {
                    std::printf("IMG_OK %d\n", n_tok);
                }
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("IMG ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR IMG unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            std::istringstream iss(line.substr(4));
            int pos0 = 0, n_tok = 0;
            std::string fpath;
            if (!(iss >> pos0 >> n_tok >> fpath) || pos0 < 0 || n_tok <= 0) {
                std::printf("ERR IMG requires <pos0> <n_tokens> <f32_path>\n");
                std::fflush(stdout);
                continue;
            }
            fpath = percent_decode(fpath);
            const size_t n_floats = static_cast<size_t>(n_tok) * cfg.n_embd;
            FILE* f = std::fopen(fpath.c_str(), "rb");
            if (!f) {
                std::printf("ERR cannot open image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<float> buf(n_floats);
            const size_t got = std::fread(buf.data(), sizeof(float), n_floats, f);
            std::fclose(f);
            if (got != n_floats) {
                std::printf("ERR short read on image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.ingest_embeddings(buf.data(), n_tok, pos0);
                std::printf("IMG_OK %d\n", n_tok);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unknown command (expected GEN, BGEN, BSTOP, STOP, PREFILL, ENC_IMG, IMG, or QUIT; got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
#if defined(STRATA_GLIMMER_HIP)
        pending_bco.clear();
        for (auto& a : bco_follower_acct) a = BcoFollowerAccounting{};
#endif
        if (engine.batch_active_count() > 0) {
            std::printf("ERR batch slots are active; use BGEN or wait for completion\n");
            std::fflush(stdout);
            continue;
        }

        ServeRequest r;
        std::string err;
        if (!parse_gen(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
#if defined(STRATA_GLIMMER_HIP)
        engine.set_next_ephemeral(0, r.ephemeral);
#endif
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        const int req_pos0 = (r.pos0_override >= 0) ? r.pos0_override : 0;
        if (static_cast<int64_t>(req_pos0) + static_cast<int64_t>(r.ids.size()) + r.max_new > capacity) {
            std::printf("ERR the prompt and its %d new tokens need %lld of %d context positions\n",
                        r.max_new,
                        static_cast<long long>(req_pos0) + static_cast<long long>(r.ids.size()) + r.max_new,
                        capacity);
            std::fflush(stdout);
            continue;
        }

        bool cancelled = false;
        long long produced = 0;
        bool hit_eos = false;
        auto control = [&]() -> bool {
            std::string ctl;
            bool stop = false;
            while (in->poll_control(ctl)) {
                stop = true;
            }
            if (stop) cancelled = true;
            return stop;
        };

        const auto t_req_start = std::chrono::steady_clock::now();
        auto req_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        };
        auto emit_pp = [&](int done, int total, int cached_n) {
            const double elapsed_ms = req_elapsed_ms();
            const int worked = std::max(0, done - cached_n);
            const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
            std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
            std::fflush(stdout);
        };
        auto finish_img_cancel = [&]() {
            engine.invalidate_cache();
            std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 0\n",
                        static_cast<int>(r.ids.size()), req_elapsed_ms());
            std::fflush(stdout);
        };

        RunStats stats;
        std::vector<int32_t> gen_ids = r.ids;
        std::vector<int32_t> text_hist;
        const std::vector<int32_t>* pen_prompt_ptr = nullptr;
        int gen_pos0 = r.pos0_override;
        int prior_pp_done = 0;
        int done_prompt_tokens = static_cast<int>(r.ids.size());
        double prep_ms = 0.0;
#if defined(STRATA_GLIMMER_HIP)
        bool use_mm_cache_gen = false;
        std::vector<int32_t> mm_full_cache_ids;
        int mm_reused_tokens = 0;
        bool mm_use_dflash = true;
#endif
        struct ReqInvalidateGuard {
            GlimmerEngine& eng;
            bool active = false;
            ~ReqInvalidateGuard() { if (active) eng.invalidate_cache(); }
            void arm() { active = true; }
            void disarm() { active = false; }
        } img_inv_guard{engine};
        try {
            if (!r.images.empty()) {
                if (!engine.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                constexpr int32_t kImgId = 200090;
                constexpr int32_t kPatchId = 200092;
                constexpr int32_t kImgStartId = 200080;
                constexpr int32_t kImgEndId = 200081;
                const size_t placeholders = static_cast<size_t>(
                    std::count_if(r.ids.begin(), r.ids.end(),
                                  [](int32_t id) { return id == kPatchId || id == kImgId; }));
                if (const char* image_error = image_placeholder_error(placeholders, r.images.size())) {
                    std::printf("ERR %s (%zu placeholders, %zu images)\n", image_error,
                                placeholders, r.images.size());
                    std::fflush(stdout);
                    continue;
                }
                text_hist.reserve(r.ids.size());
                for (int32_t id : r.ids) {
                    if (id != kPatchId && id != kImgId) text_hist.push_back(id);
                }
                pen_prompt_ptr = &text_hist;
#if defined(STRATA_GLIMMER_HIP)
                if (r.pos0_override < 0) {
                    struct MmSeg {
                        bool is_image = false;
                        std::vector<int32_t> tokens;
                        std::string image_path;
                        int start_pos = 0;
                        int n_tokens = 0;
                    };
                    std::vector<MmSeg> segs;
                    std::vector<int32_t> cur_text;
                    bool inspect_err = false;
                    std::string verr;
                    size_t img_idx = 0;
                    int total_mm_tokens = 0;
                    mm_full_cache_ids.reserve(r.ids.size() + r.images.size() * 1024u);

                    auto flush_text = [&]() {
                        if (cur_text.empty()) return;
                        MmSeg s;
                        s.is_image = false;
                        s.start_pos = total_mm_tokens;
                        s.n_tokens = static_cast<int>(cur_text.size());
                        mm_full_cache_ids.insert(mm_full_cache_ids.end(), cur_text.begin(), cur_text.end());
                        total_mm_tokens += s.n_tokens;
                        s.tokens = std::move(cur_text);
                        cur_text.clear();
                        segs.push_back(std::move(s));
                    };
                    auto push_image = [&](const std::string& ipath) -> bool {
                        uint64_t ihash = 0;
                        int n_img = 0;
                        if (!engine.inspect_image_for_cache(ipath, ihash, n_img, verr) || n_img <= 0) {
                            return false;
                        }
                        MmSeg s;
                        s.is_image = true;
                        s.image_path = ipath;
                        s.start_pos = total_mm_tokens;
                        s.n_tokens = n_img;
                        for (int j = 0; j < n_img; ++j) {
                            mm_full_cache_ids.push_back(engine.image_token_cache_id(ihash, j));
                        }
                        total_mm_tokens += n_img;
                        segs.push_back(std::move(s));
                        return true;
                    };

                    for (size_t i = 0; i < r.ids.size(); ++i) {
                        if ((r.ids[i] == kPatchId || r.ids[i] == kImgId) && img_idx < r.images.size()) {
                            if (cur_text.empty() || cur_text.back() != kImgStartId) {
                                cur_text.push_back(kImgStartId);
                            }
                            flush_text();
                            if (!push_image(r.images[img_idx++])) {
                                inspect_err = true;
                                break;
                            }
                            if (i + 1 >= r.ids.size() || r.ids[i + 1] != kImgEndId) {
                                cur_text.push_back(kImgEndId);
                            }
                        } else {
                            cur_text.push_back(r.ids[i]);
                        }
                    }
                    if (!inspect_err && img_idx == 0) {
                        // Fallback: no placeholder token present; prepend image 0 before prompt text.
                        std::vector<int32_t> raw_text = std::move(cur_text);
                        cur_text.clear();
                        cur_text.push_back(kImgStartId);
                        flush_text();
                        if (!push_image(r.images[0])) {
                            inspect_err = true;
                        } else {
                            cur_text.push_back(kImgEndId);
                            cur_text.insert(cur_text.end(), raw_text.begin(), raw_text.end());
                        }
                    }
                    if (inspect_err) {
                        std::printf("ERR %s\n", verr.empty() ? "failed to inspect image" : verr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (cur_text.empty()) {
                        cur_text.push_back(kImgEndId);
                    }
                    flush_text();

                    if (static_cast<int64_t>(total_mm_tokens) + r.max_new > capacity) {
                        std::printf("ERR the prompt with image tokens and its %d new tokens need %lld of %d context positions\n",
                                    r.max_new,
                                    static_cast<long long>(total_mm_tokens) + r.max_new,
                                    capacity);
                        std::fflush(stdout);
                        continue;
                    }

                    // Match & bind cached multimodal prefix (retained slot, Radix + SWA/DFlash snapshot + Tier-1 RAM swap,
                    // or solo cached_prompt) BEFORE encoding or prefilling any image!
                    mm_reused_tokens = engine.prepare_multimodal_prefix(
                        mm_full_cache_ids, r.max_new, r.cache_prompt, mm_use_dflash);
                    if (mm_reused_tokens > 0) {
                        std::printf("RESUME %d\n", mm_reused_tokens);
                        std::fflush(stdout);
                        emit_pp(mm_reused_tokens, total_mm_tokens, mm_reused_tokens);
                    }

                    bool img_err = false;
                    bool img_cancelled = false;
                    int cur_pos = mm_reused_tokens;
                    const size_t n_prefix_segs = segs.size() - 1; // Final segment is always text tail for generate_multimodal.
                    for (size_t si = 0; si < n_prefix_segs; ++si) {
                        const auto& seg = segs[si];
                        const int seg_end = seg.start_pos + seg.n_tokens;
                        if (seg_end <= mm_reused_tokens) continue; // Fully covered by cached KV prefix!
                        if (control()) { img_cancelled = true; break; }
                        const int skip = std::max(0, mm_reused_tokens - seg.start_pos);
                        const int run_pos0 = seg.start_pos + skip;
                        const int run_n = seg.n_tokens - skip;
                        img_inv_guard.arm();
                        if (!seg.is_image) {
                            engine.prefill_tokens_mm(
                                seg.tokens.data() + skip, run_n, run_pos0,
                                total_mm_tokens, mm_use_dflash,
                                [&](int cdone, int /*ctotal*/) -> bool {
                                    cur_pos = run_pos0 + cdone;
                                    if (control()) return false;
                                    emit_pp(cur_pos, total_mm_tokens, mm_reused_tokens);
                                    return !control();
                                });
                            if (cancelled) { img_cancelled = true; break; }
                            cur_pos = seg_end;
                        } else {
                            int actual_n_img = 0;
                            if (!engine.encode_and_ingest_image_slice(
                                    seg.image_path, run_pos0, skip, actual_n_img, verr,
                                    [&](int cdone, int /*ctotal*/) -> bool {
                                        cur_pos = run_pos0 + cdone;
                                        if (control()) return false;
                                        emit_pp(cur_pos, total_mm_tokens, mm_reused_tokens);
                                        return !control();
                                    },
                                    control, total_mm_tokens, mm_use_dflash)) {
                                if (cancelled) {
                                    img_cancelled = true;
                                    break;
                                }
                                std::printf("ERR %s\n", verr.c_str());
                                std::fflush(stdout);
                                img_err = true;
                                break;
                            }
                            if (cancelled) { img_cancelled = true; break; }
                            if (actual_n_img != seg.n_tokens) {
                                std::printf("ERR image token count changed during encode (%d vs %d)\n",
                                            actual_n_img, seg.n_tokens);
                                std::fflush(stdout);
                                img_err = true;
                                break;
                            }
                            cur_pos = seg_end;
                        }
                    }
                    if (img_cancelled) {
                        engine.preserve_multimodal_partial(mm_full_cache_ids, cur_pos);
                        img_inv_guard.disarm();
                        std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 %d\n",
                                    total_mm_tokens, req_elapsed_ms(), mm_reused_tokens);
                        std::fflush(stdout);
                        continue;
                    }
                    if (img_err) continue;

                    const auto& tail_seg = segs.back();
                    const int tail_skip = std::max(0, mm_reused_tokens - tail_seg.start_pos);
                    gen_ids.assign(tail_seg.tokens.begin() + tail_skip, tail_seg.tokens.end());
                    gen_pos0 = tail_seg.start_pos + tail_skip;
                    prior_pp_done = gen_pos0;
                    done_prompt_tokens = total_mm_tokens;
                    use_mm_cache_gen = true;
                    prep_ms = req_elapsed_ms();
                } else
#endif
                {
                int cur_pos = (r.pos0_override >= 0) ? r.pos0_override : 0;
                size_t img_idx = 0;
                std::vector<int32_t> seg;
                bool img_err = false;
                bool img_cancelled = false;
                for (size_t i = 0; i < r.ids.size(); ++i) {
                    if ((r.ids[i] == kPatchId || r.ids[i] == kImgId) && img_idx < r.images.size()) {
                        if (seg.empty() || seg.back() != kImgStartId) {
                            seg.push_back(kImgStartId);
                        }
                        if (control()) { img_cancelled = true; break; }
                        const int seg_n = static_cast<int>(seg.size());
                        const int rem_after_seg = std::max(1, static_cast<int>(r.ids.size() - i));
                        img_inv_guard.arm();
                        engine.prefill_tokens(seg.data(), seg_n, cur_pos, [&](int cdone, int /*ctotal*/) -> bool {
                            if (control()) return false;
                            const int cur_done = prior_pp_done + cdone;
                            const int cur_total = prior_pp_done + seg_n + rem_after_seg;
                            emit_pp(cur_done, cur_total, 0);
                            return !control();
                        });
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += seg_n;
                        prior_pp_done += seg_n;
                        seg.clear();

                        if (control()) { img_cancelled = true; break; }
                        int n_img = 0;
                        std::string verr;
                        const int rem_after_img = std::max(1, static_cast<int>(r.ids.size() - i));
                        if (!engine.encode_and_ingest_image(
                                r.images[img_idx++], cur_pos, n_img, verr,
                                [&](int cdone, int ctotal) -> bool {
                                    if (control()) return false;
                                    const int cur_done = prior_pp_done + cdone;
                                    const int cur_total = prior_pp_done + ctotal + rem_after_img;
                                    emit_pp(cur_done, cur_total, 0);
                                    return !control();
                                },
                                control)) {
                            if (cancelled) {
                                img_cancelled = true;
                                break;
                            }
                            std::printf("ERR %s\n", verr.c_str());
                            std::fflush(stdout);
                            img_err = true;
                            break;
                        }
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += n_img;
                        prior_pp_done += n_img;
                        if (i + 1 >= r.ids.size() || r.ids[i + 1] != kImgEndId) {
                            seg.push_back(kImgEndId);
                        }
                    } else {
                        seg.push_back(r.ids[i]);
                    }
                }
                if (img_cancelled) {
                    finish_img_cancel();
                    img_inv_guard.disarm();
                    continue;
                }
                if (img_err) continue;
                if (img_idx == 0) {
                    if (control()) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    const int rem_fallback = std::max(1, static_cast<int>(r.ids.size()) + 1);
                    const int32_t is_tok = kImgStartId;
                    img_inv_guard.arm();
                    engine.prefill_tokens(&is_tok, 1, cur_pos++);
                    prior_pp_done += 1;
                    if (control()) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    emit_pp(prior_pp_done, prior_pp_done + rem_fallback, 0);
                    int n_img = 0;
                    std::string verr;
                    if (!engine.encode_and_ingest_image(
                            r.images[0], cur_pos, n_img, verr,
                            [&](int cdone, int ctotal) -> bool {
                                if (control()) return false;
                                const int cur_done = prior_pp_done + cdone;
                                const int cur_total = prior_pp_done + ctotal + rem_fallback;
                                emit_pp(cur_done, cur_total, 0);
                                return !control();
                            },
                            control)) {
                        if (cancelled) {
                            finish_img_cancel();
                            img_inv_guard.disarm();
                            continue;
                        }
                        std::printf("ERR %s\n", verr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (cancelled) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    cur_pos += n_img;
                    prior_pp_done += n_img;
                    seg.insert(seg.begin(), kImgEndId);
                }
                gen_ids = std::move(seg);
                gen_pos0 = cur_pos;
                if (static_cast<int64_t>(gen_pos0) + static_cast<int64_t>(gen_ids.size()) + r.max_new > capacity) {
                    std::printf("ERR the prompt with image tokens and its %d new tokens need %lld of %d context positions\n",
                                r.max_new,
                                static_cast<long long>(gen_pos0) + static_cast<long long>(gen_ids.size()) + r.max_new,
                                capacity);
                    std::fflush(stdout);
                    continue;
                }
                prep_ms = req_elapsed_ms();
                }
            }
            bool emitted_resume = false;
#if defined(STRATA_GLIMMER_HIP)
            if (use_mm_cache_gen && mm_reused_tokens > 0) {
                emitted_resume = true;
            }
            auto on_delta_cb = [&](const std::vector<int32_t>& delta) -> bool {
                if (control()) return false;
                if (!emitted_resume && stats.cached_tokens > 0) {
                    std::printf("RESUME %d\n", stats.cached_tokens);
                    emitted_resume = true;
                }
                for (int32_t id : delta) {
                    std::printf("T %d\n", static_cast<int>(id));
                    ++produced;
                    if (!r.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id)) {
                        hit_eos = true;
                    }
                }
                std::fflush(stdout);
                return !control();
            };
            auto on_prefill_cb = [&](int done, int total, double /*elapsed_ms*/) -> bool {
                if (control()) return false;
                if (!emitted_resume && stats.cached_tokens > 0) {
                    std::printf("RESUME %d\n", stats.cached_tokens);
                    emitted_resume = true;
                }
                emit_pp(prior_pp_done + done, prior_pp_done + total, stats.cached_tokens);
                return !control();
            };
            if (use_mm_cache_gen) {
                // generate_multimodal has its own CacheInvalidateGuard and preserves partial prefill / decode retention.
                img_inv_guard.disarm();
                engine.generate_multimodal(
                    gen_ids, mm_full_cache_ids, gen_pos0, mm_reused_tokens, mm_use_dflash,
                    r.max_new, r.smp, stats, on_delta_cb, on_prefill_cb, pen_prompt_ptr);
            } else {
                engine.generate(gen_ids, r.max_new, r.smp, r.images.empty() && r.cache_prompt, stats,
                                on_delta_cb, gen_pos0, on_prefill_cb, pen_prompt_ptr);
            }
#else
            engine.generate(gen_ids, r.max_new, r.smp, r.images.empty() && r.cache_prompt, stats,
                [&](const std::vector<int32_t>& delta) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    for (int32_t id : delta) {
                        std::printf("T %d\n", static_cast<int>(id));
                        ++produced;
                        if (!r.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id)) {
                            hit_eos = true;
                        }
                    }
                    std::fflush(stdout);
                    return !control();
                }, gen_pos0,
                [&](int done, int total, double /*elapsed_ms*/) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    emit_pp(prior_pp_done + done, prior_pp_done + total, stats.cached_tokens);
                    return !control();
                }, pen_prompt_ptr);
#endif

            if (!cancelled) img_inv_guard.disarm();

            if (!emitted_resume && stats.cached_tokens > 0) {
                std::printf("RESUME %d\n", stats.cached_tokens);
                emitted_resume = true;
            }
            const char* finish = cancelled ? "cancel" : (hit_eos ? "stop" : "length");
            const double prompt_ms = !r.images.empty()
                                         ? (prep_ms + stats.pp_s * 1000.0)
                                         : (stats.pp_s * 1000.0);
            const double decode_ms = stats.decode_s * 1000.0;
            std::printf("DONE %lld %d %.1f %.1f %s %d %d %d\n",
                        produced, done_prompt_tokens, prompt_ms, decode_ms, finish,
                        stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

// ---- Minimal cleanroom JSON helpers (for --serve-stdio and --jobs) ----

bool parse_int_array_opt(const std::string& json, const std::string& key, std::vector<int32_t>& out, bool allow_empty) {
    out.clear();
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const size_t lb = json.find('[', col);
    if (lb == std::string::npos) return false;
    const size_t rb = json.find(']', lb);
    if (rb == std::string::npos) return false;
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        long v = std::strtol(p, &next, 10);
        if (next == p) return false;
        out.push_back(static_cast<int32_t>(v));
        p = next;
    }
    return allow_empty ? true : !out.empty();
}

bool parse_int_array(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    return parse_int_array_opt(json, key, out, false);
}

bool json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i < s.size();
}

bool json_parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const char ch = s[i++];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

void json_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_parse_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_parse_hex4(s, i, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    i += 2;
                    uint32_t low = 0;
                    if (!json_parse_hex4(s, i, low) || low < 0xDC00u || low > 0xDFFFu) return false;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return false;
                }
                json_append_utf8(out, cp);
                break;
            }
            default:
                return false;
            }
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& i) {
    if (!json_skip_ws(s, i)) return false;
    if (s[i] == '"') {
        std::string tmp;
        return json_parse_string(s, i, tmp);
    }
    if (s[i] == '{' || s[i] == '[') {
        const char open = s[i];
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') {
                std::string tmp;
                if (!json_parse_string(s, i, tmp)) return false;
            } else if (s[i] == '{' || s[i] == '[') {
                ++depth;
                ++i;
            } else if (s[i] == '}' || s[i] == ']') {
                --depth;
                ++i;
                if (depth == 0 && s[i - 1] != close) return false;
            } else {
                ++i;
            }
        }
        return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return true;
}

bool get_json_num_token(const std::string& json, const std::string& key, std::string& out, bool& bad_syntax) {
    bad_syntax = false;
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) { bad_syntax = true; return false; }
        if (!json_skip_ws(json, i) || json[i] != ':') { bad_syntax = true; return false; }
        ++i;
        if (!json_skip_ws(json, i)) { bad_syntax = true; return false; }
        const size_t val_start = i;
        if (!json_skip_value(json, i)) { bad_syntax = true; return false; }
        const size_t val_end = i;
        if (!json_skip_ws(json, i) || (json[i] != ',' && json[i] != '}')) {
            bad_syntax = true;
            return false;
        }
        if (k == key) {
            out = json.substr(val_start, val_end - val_start);
            if (!is_strict_json_number(out)) { bad_syntax = true; return false; }
            return true;
        }
        if (json[i] == '}') return false;
        ++i;
    }
    return false;
}

bool get_json_str(const std::string& json, const std::string& key, std::string& out) {
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) return false;
        if (!json_skip_ws(json, i) || json[i] != ':') return false;
        ++i;
        if (!json_skip_ws(json, i)) return false;
        if (k == key) {
            return json_parse_string(json, i, out);
        }
        if (!json_skip_value(json, i)) return false;
        if (!json_skip_ws(json, i)) return false;
        if (json[i] == '}') return false;
        if (json[i] == ',') ++i;
        else return false;
    }
    return false;
}

bool get_json_num(const std::string& json, const std::string& key, double& out) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (!*p || (*p != '-' && !std::isdigit(static_cast<unsigned char>(*p)))) return false;
    char* end = nullptr;
    out = std::strtod(p, &end);
    return end != p;
}

bool get_json_bool(const std::string& json, const std::string& key, bool def) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return def;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return def;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

// ---- Golden-36 Verification Mode (--jobs / --jobs-out) ----

bool write_tf_bin(const std::filesystem::path& path, int32_t P, int32_t K,
                  const std::vector<int32_t>& ids,
                  const std::vector<float>& logits,
                  const std::vector<float>& lse,
                  std::string& err) {
    const size_t pk = static_cast<size_t>(P) * static_cast<size_t>(K);
    if (ids.size() != pk || logits.size() != pk || lse.size() != static_cast<size_t>(P)) {
        err = "teacher-forced buffer size mismatch";
        return false;
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "cannot write " + path.string(); return false; }
    f.write(reinterpret_cast<const char*>(&P), sizeof(int32_t));
    f.write(reinterpret_cast<const char*>(&K), sizeof(int32_t));
    if (pk > 0) {
        f.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(pk * sizeof(int32_t)));
        f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(pk * sizeof(float)));
    }
    if (P > 0) {
        f.write(reinterpret_cast<const char*>(lse.data()), static_cast<std::streamsize>(static_cast<size_t>(P) * sizeof(float)));
    }
    if (!f) { err = "short write to " + path.string(); return false; }
    return true;
}

int run_jobs_mode(GlimmerEngine& engine, const std::string& jobs_path, const std::string& out_dir,
                  const std::string& eval_mode_str, const std::string& dump_logits_fmt) {
    if (out_dir.empty()) {
        std::cerr << "FAIL --jobs requires --jobs-out <dir>\n";
        return 2;
    }
    std::ifstream jf(jobs_path);
    if (!jf) {
        std::cerr << "FAIL cannot open --jobs file: " << jobs_path << "\n";
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::cerr << "FAIL cannot create --jobs-out dir " << out_dir << ": " << ec.message() << "\n";
        return 1;
    }

#if defined(STRATA_GLIMMER_HIP)
    GlimmerEngine::EvalMode eval_mode = GlimmerEngine::EvalMode::Decode1;
    if (!eval_mode_str.empty() && eval_mode_str != "decode1") {
        if (eval_mode_str == "verify16") eval_mode = GlimmerEngine::EvalMode::Verify16;
        else if (eval_mode_str == "prefill") eval_mode = GlimmerEngine::EvalMode::Prefill;
        else if (eval_mode_str == "batch4") eval_mode = GlimmerEngine::EvalMode::Batch4;
        else {
            std::cerr << "FAIL unknown --eval-mode: " << eval_mode_str
                      << " (expected decode1, verify16, prefill, or batch4)\n";
            return 2;
        }
    }
    const bool dump_f32 = (dump_logits_fmt == "f32" || dump_logits_fmt == "fp32");
    if (!dump_logits_fmt.empty() && !dump_f32) {
        std::cerr << "FAIL unknown --dump-logits format: " << dump_logits_fmt << " (expected f32)\n";
        return 2;
    }
#else
    if ((!eval_mode_str.empty() && eval_mode_str != "decode1") || !dump_logits_fmt.empty()) {
        std::cerr << "FAIL --eval-mode and --dump-logits are currently HIP-only\n";
        return 2;
    }
#endif

    const int32_t kTopK = 64;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    int total_jobs = 0;
    int ok_jobs = 0;
    int failed_jobs = 0;
    int nan_jobs = 0;
    std::string line;

    while (std::getline(jf, line)) {
        size_t first_ns = 0;
        while (first_ns < line.size() && std::isspace(static_cast<unsigned char>(line[first_ns]))) ++first_ns;
        if (first_ns >= line.size()) continue;
        ++total_jobs;

        std::string id;
        std::vector<int32_t> prompt_ids, cont_ids, companion_ids;
        if (!get_json_str(line, "id", id) || id.empty() ||
            !parse_int_array(line, "prompt_ids", prompt_ids)) {
            std::fprintf(stderr, "[jobs] line %d: malformed JSON (need id and prompt_ids)\n", total_jobs);
            ++failed_jobs;
            continue;
        }
        (void)parse_int_array_opt(line, "cont_ids", cont_ids, true);
        (void)parse_int_array_opt(line, "companion_ids", companion_ids, true);
        double dv = 0.0;
        const int gen_n = get_json_num(line, "gen", dv) ? std::max(0, static_cast<int>(dv)) : 128;
        const int tf_req = get_json_num(line, "tf", dv) ? std::max(0, static_cast<int>(dv)) : 64;
        const int tf_n = std::min(tf_req, static_cast<int>(cont_ids.size()));

        bool has_nan = false;
        std::string err;
        if (tf_n > 0) {
            std::vector<int32_t> top_ids;
            std::vector<float> top_logits, lse;
#if defined(STRATA_GLIMMER_HIP)
            const std::string f32_path = dump_f32
                ? (std::filesystem::path(out_dir) / (id + ".logits.f32.bin")).string()
                : std::string();
            const bool tf_ok =
                (eval_mode != GlimmerEngine::EvalMode::Decode1 || dump_f32)
                    ? engine.eval_teacher_forced_ext(
                          prompt_ids, cont_ids, tf_n, kTopK, eval_mode,
                          companion_ids.empty() ? nullptr : &companion_ids,
                          f32_path, top_ids, top_logits, lse)
                    : engine.eval_teacher_forced(
                          prompt_ids, cont_ids, tf_n, kTopK, top_ids, top_logits, lse);
#else
            const bool tf_ok = engine.eval_teacher_forced(
                prompt_ids, cont_ids, tf_n, kTopK, top_ids, top_logits, lse);
#endif
            if (!tf_ok) {
                std::fprintf(stderr, "[jobs] %s: eval_teacher_forced failed\n", id.c_str());
                ++failed_jobs;
                continue;
            }
            for (float v : top_logits) {
                if (!std::isfinite(v)) { has_nan = true; break; }
            }
            if (!has_nan) {
                for (float v : lse) {
                    if (!std::isfinite(v)) { has_nan = true; break; }
                }
            }
            const auto tf_path = std::filesystem::path(out_dir) / (id + ".tf.bin");
            if (!write_tf_bin(tf_path, static_cast<int32_t>(tf_n), kTopK, top_ids, top_logits, lse, err)) {
                std::fprintf(stderr, "[jobs] %s: %s\n", id.c_str(), err.c_str());
                ++failed_jobs;
                continue;
            }
        }

        RunStats stats;
        std::vector<int32_t> gen_ids;
        if (gen_n > 0) {
            gen_ids = engine.generate(prompt_ids, gen_n, greedy, /*reuse_prefix=*/false, stats);
        }
        const double pp_tok_s = (stats.pp_s > 0.0) ? (static_cast<double>(stats.prompt_tokens) / stats.pp_s) : 0.0;
        const double decode_tok_s = (stats.tok_s > 0.0)
                                        ? stats.tok_s
                                        : ((stats.decode_s > 0.0)
                                               ? (static_cast<double>(stats.generated_tokens) / stats.decode_s)
                                               : 0.0);

        std::ostringstream js;
        js << "{\"id\":" << json_str(id)
           << ",\"gen_ids\":[";
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i) js << ',';
            js << gen_ids[i];
        }
        js << "],\"nan\":" << (has_nan ? "true" : "false")
           << ",\"decode_tok_s\":" << decode_tok_s
           << ",\"pp_tok_s\":" << pp_tok_s
           << ",\"rounds\":" << stats.rounds
           << ",\"drafts_accepted\":" << stats.drafts_accepted
           << ",\"drafts_offered\":" << stats.drafts_offered
           << "}\n";

        const auto gen_path = std::filesystem::path(out_dir) / (id + ".gen.json");
        if (!write_text_file(gen_path.string(), js.str(), err)) {
            std::fprintf(stderr, "[jobs] %s: %s\n", id.c_str(), err.c_str());
            ++failed_jobs;
            continue;
        }
        if (has_nan) ++nan_jobs;
        ++ok_jobs;
        std::printf("[jobs] %d %s tf=%d gen=%zu pp=%.1ftok/s dec=%.1ftok/s draft=%d/%d%s\n",
                    ok_jobs, id.c_str(), tf_n, gen_ids.size(), pp_tok_s, decode_tok_s,
                    stats.drafts_accepted, stats.drafts_offered, has_nan ? " NAN" : "");
        std::fflush(stdout);
    }

    std::printf("[jobs] summary: total=%d ok=%d failed=%d nan=%d out=%s\n",
                total_jobs, ok_jobs, failed_jobs, nan_jobs, out_dir.c_str());
    return (failed_jobs == 0 && nan_jobs == 0) ? 0 : 1;
}

// ---- --ids CSV or file loader ----

bool load_ids_arg(const std::string& arg, std::vector<std::vector<int32_t>>& out_prompts, std::string& err) {
    out_prompts.clear();
    std::error_code ec;
    if (std::filesystem::exists(arg, ec) && std::filesystem::is_regular_file(arg, ec)) {
        std::ifstream f(arg);
        if (!f) { err = "cannot open --ids file: " + arg; return false; }
        std::string line;
        while (std::getline(f, line)) {
            std::vector<int32_t> row;
            size_t i = 0;
            while (i < line.size()) {
                while (i < line.size() && (std::isspace(static_cast<unsigned char>(line[i])) || line[i] == ',')) ++i;
                if (i >= line.size()) break;
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(line.c_str() + i, &end, 10);
                if (errno != 0 || end == line.c_str() + i || v < 0 || v > 0x7fffffffLL) {
                    err = "invalid token id in --ids file: " + arg;
                    return false;
                }
                row.push_back(static_cast<int32_t>(v));
                i = static_cast<size_t>(end - line.c_str());
            }
            if (!row.empty()) out_prompts.push_back(std::move(row));
        }
        if (out_prompts.empty()) { err = "--ids file contained no token ids: " + arg; return false; }
        return true;
    }
    std::vector<int32_t> single;
    if (!parse_csv_ids(arg, single, err)) {
        if (err.empty()) err = "--ids contained no token ids";
        return false;
    }
    out_prompts.push_back(std::move(single));
    return true;
}

// ---- --bench-batch C1..C64 mode ----

int run_bench_batch_mode(GlimmerEngine& engine, int C,
                         const std::vector<std::vector<int32_t>>& seed_prompts,
                         int max_tokens, const SampleOptions& smp) {
    if (C < 1 || C > 64) {
        std::cerr << "FAIL --bench-batch must be in 1..64\n";
        return 2;
    }
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<size_t>(C));
    if (seed_prompts.empty()) {
        prompts.assign(static_cast<size_t>(C), {engine.config().bos_id});
    } else {
        for (int i = 0; i < C; ++i) {
            prompts.push_back(seed_prompts[static_cast<size_t>(i) % seed_prompts.size()]);
        }
    }

    std::vector<std::vector<int32_t>> out_gens;
    double prefill_s = 0.0, decode_s = 0.0, agg_tok_s = 0.0, p95_step_ms = 0.0;
    const bool ok = engine.run_batch_benchmark(
        prompts, max_tokens, smp, out_gens, prefill_s, decode_s, agg_tok_s, p95_step_ms);
    if (!ok) {
        std::cerr << "FAIL run_batch_benchmark returned false for C=" << C << "\n";
        return 1;
    }
    bool all_identical = !out_gens.empty();
    for (size_t i = 1; i < out_gens.size(); ++i) {
        if (out_gens[i] != out_gens[0]) {
            all_identical = false;
            break;
        }
    }
    const double per_slot_tok_s = (C > 0) ? (agg_tok_s / static_cast<double>(C)) : 0.0;
    std::printf("{\"C\":%d,\"prefill_s\":%.6f,\"decode_s\":%.6f,\"agg_tok_s\":%.2f,"
                "\"per_slot_tok_s\":%.2f,\"p95_step_ms\":%.3f,\"all_slots_identical_to_slot0\":%s}\n",
                C, prefill_s, decode_s, agg_tok_s, per_slot_tok_s, p95_step_ms,
                all_identical ? "true" : "false");
    std::fprintf(stderr,
                 "[bench-batch] C=%d prefill=%.3fs decode=%.3fs agg=%.2f tok/s per_slot=%.2f tok/s "
                 "p95_step=%.2f ms identical_to_slot0=%s\n",
                 C, prefill_s, decode_s, agg_tok_s, per_slot_tok_s, p95_step_ms,
                 all_identical ? "YES" : "NO");
    return 0;
}

// ---- CLI enum parsers ----

bool parse_kv_mode(const std::string& v, KvMode& out, bool swa_only) {
    if (v == "auto" || v == "AUTO") { out = KvMode::Auto; return true; }
    if (v == "fp16" || v == "f16" || v == "FP16" || v == "F16") { out = KvMode::Fp16; return true; }
    if (v == "q8_0" || v == "q8" || v == "Q8_0" || v == "Q8") { out = KvMode::Q8_0; return true; }
    if (swa_only) return false;
    if (v == "q5_0" || v == "q5" || v == "Q5_0" || v == "Q5") { out = KvMode::Q5_0; return true; }
    if (v == "q4_0" || v == "q4" || v == "Q4_0" || v == "Q4") { out = KvMode::Q4_0; return true; }
    if (v == "q4_1" || v == "Q4_1") { out = KvMode::Q4_1; return true; }
    if (v == "nvfp4" || v == "NVFP4" || v == "fp4" || v == "FP4") { out = KvMode::NvFp4; return true; }
    return false;
}

bool parse_tri_mode(const std::string& v, int& out) {
    if (v == "auto" || v == "AUTO") { out = -1; return true; }
    if (v == "0" || v == "off" || v == "false") { out = 0; return true; }
    if (v == "1" || v == "on" || v == "true") { out = 1; return true; }
    return false;
}

bool parse_vision_mode(const std::string& v, VisionDeviceMode& out) {
    if (v == "auto" || v == "AUTO") { out = VisionDeviceMode::Auto; return true; }
    if (v == "cpu" || v == "CPU") { out = VisionDeviceMode::Cpu; return true; }
    if (v == "gpu" || v == "GPU") { out = VisionDeviceMode::Gpu; return true; }
    return false;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  strata-glimmer --version\n"
              << "  strata-glimmer --info MODEL.gguf [--kv]\n"
              << "  strata-glimmer --export-tokenizer MODEL.gguf DIR\n"
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--mmproj PATH]\n"
              << "                 [--gpus 1|2] [--capacity|--ctx N] [--split-layer N]\n"
              << "                 [--kv auto|fp16|q8_0|q5_0|q4_0|q4_1|nvfp4]\n"
              << "                 [--kv-swa auto|fp16|q8_0] [--elastic 0|1] [--kv-init N]\n"
              << "                 [--parallel|--batch N] [--prefill-chunk N]\n"
              << "                 [--host-selector auto|0|1] [--cpu-ffn auto|N] [--suffix auto|0|1]\n"
              << "                 [--draft-k 4|8|15] [--prefill-fp8 auto|0|1]\n"
              << "                 [--vision-mode auto|cpu|gpu] [--mmproj-ram 0|1]\n"
              << "                 [--kv-spill-dir DIR] [--fast-exp2] [--no-tc16]\n"
              << "                 [--profile-ops] [--profile]\n"
              << "                 [--ids CSV_OR_FILE] [--max-tokens N] [--temp T]\n"
              << "                 [--jobs JOBS.jsonl --jobs-out DIR [--eval-mode decode1|verify16|prefill|batch4] [--dump-logits f32]]\n"
              << "                 [--dump-spec-trace PATH]\n"
              << "                 [--bench-batch C]\n"
              << "                 [--serve] [--serve-stdio]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool serve_line_proto = false;
        bool serve_stdio = false;
        bool info_mode = false;
        bool info_kv = false;
        std::string info_path;
        std::string jobs_path;
        std::string jobs_out_dir;
        std::string eval_mode_str = "decode1";
        std::string dump_logits_fmt;
        int bench_batch = 0;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--serve") serve_line_proto = true;
            if (a == "--info") info_mode = true;
            if (a == "--kv" && info_mode && (i + 1 >= argc || argv[i + 1][0] == '-')) info_kv = true;
        }

        GlimmerEngineOptions opts;
        int max_tokens = 128;
        std::string ids_arg;
        SampleOptions cli_opts;
        std::vector<std::string> unknown_args;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--version") {
                std::printf("strata-glimmer %s (muse-glimmer)\n", kStrataGlimmerVersion);
                return 0;
            } else if (a == "--info" && i + 1 < argc) {
                info_mode = true;
                info_path = argv[++i];
            } else if (a == "--export-tokenizer" && i + 2 < argc) {
                return export_tokenizer(argv[i + 1], argv[i + 2]);
            } else if (a == "--model" && i + 1 < argc) {
                opts.target_gguf = argv[++i];
            } else if (a == "--draft" && i + 1 < argc) {
                opts.draft_gguf = argv[++i];
            } else if (a == "--mmproj" && i + 1 < argc) {
                opts.mmproj_path = argv[++i];
            } else if (a == "--mmproj-ram" && i + 1 < argc) {
                opts.mmproj_keep_ram = (std::stoi(argv[++i]) != 0);
            } else if (a == "--image-cache-mib" && i + 1 < argc) {
                opts.image_cache_mib = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--image-cache-dir" && i + 1 < argc) {
                opts.image_cache_dir = argv[++i];
            } else if (a == "--image-cache-disk-mib" && i + 1 < argc) {
                opts.image_cache_disk_mib = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--image-cache-disk-days" && i + 1 < argc) {
                opts.image_cache_disk_days = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--vision-mode" && i + 1 < argc) {
                if (!parse_vision_mode(argv[++i], opts.vision_mode)) {
                    std::cerr << "Unknown --vision-mode value (expected auto, cpu, or gpu)\n";
                    return 2;
                }
            } else if (a == "--kv-spill-dir" && i + 1 < argc) {
                opts.kv_spill_dir = argv[++i];
            } else if (a == "--gpus" && i + 1 < argc) {
                opts.gpus = std::stoi(argv[++i]);
            } else if ((a == "--capacity" || a == "--ctx" || a == "--max-context") && i + 1 < argc) {
                opts.max_context = std::stoi(argv[++i]);
            } else if (a == "--split-layer" && i + 1 < argc) {
                opts.split_layer = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--kv") {
                if (info_mode && (i + 1 >= argc || argv[i + 1][0] == '-')) {
                    info_kv = true;
                } else if (i + 1 < argc) {
                    const std::string v = argv[++i];
                    if (!parse_kv_mode(v, opts.kv_mode, false)) {
                        std::cerr << "Unknown --kv value: " << v
                                  << " (expected auto, fp16, q8_0, q5_0, q4_0, q4_1, or nvfp4)\n";
                        return 2;
                    }
                } else {
                    std::cerr << "--kv requires a value\n";
                    return 2;
                }
            } else if (a == "--kv-swa" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_kv_mode(v, opts.swa_kv_mode, true)) {
                    std::cerr << "Unknown --kv-swa value: " << v << " (expected auto, fp16, or q8_0)\n";
                    return 2;
                }
            } else if (a == "--elastic" && i + 1 < argc) {
                const std::string v = argv[++i];
                opts.elastic = (v == "1" || v == "on" || v == "true");
            } else if (a == "--kv-init" && i + 1 < argc) {
                opts.kv_init_tokens = std::max(256, std::stoi(argv[++i]));
            } else if ((a == "--parallel" || a == "--batch") && i + 1 < argc) {
                opts.parallel_slots = std::stoi(argv[++i]);
                if (opts.parallel_slots < 1 || opts.parallel_slots > 64) {
                    std::cerr << a << " must be in 1..64\n";
                    return 2;
                }
            } else if (a == "--prefill-chunk" && i + 1 < argc) {
                opts.prefill_chunk = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--host-selector" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.host_selector)) {
                    std::cerr << "Unknown --host-selector value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--cpu-ffn" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "auto" || v == "AUTO") {
                    opts.cpu_ffn_groups = -1;
                } else {
                    int n = 0;
                    if (!parse_strict_int(v, n) || n < 0 || n > 78) {
                        std::cerr << "Invalid --cpu-ffn value: " << v << " (expected auto or 0..78)\n";
                        return 2;
                    }
                    opts.cpu_ffn_groups = n;
                }
            } else if (a == "--suffix" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.suffix_mode)) {
                    std::cerr << "Unknown --suffix value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--draft-k" && i + 1 < argc) {
                const int dk = std::stoi(argv[++i]);
                if (dk != 4 && dk != 8 && dk != 15) {
                    std::cerr << "Invalid --draft-k value: " << dk << " (expected 4, 8, or 15)\n";
                    return 2;
                }
                opts.draft_offer_k = dk;
            } else if (a == "--prefill-fp8" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.prefill_fp8)) {
                    std::cerr << "Unknown --prefill-fp8 value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--fast-exp2") {
                opts.fast_exp2 = true;
            } else if (a == "--no-tc16") {
                opts.disable_tc16 = true;
            } else if (a == "--profile-ops") {
                opts.profile_ops = true;
            } else if (a == "--profile") {
                opts.profile_rounds = true;
            } else if (a == "--max-tokens" && i + 1 < argc) {
                max_tokens = std::stoi(argv[++i]);
            } else if (a == "--temp" && i + 1 < argc) {
                cli_opts.temperature = std::stof(argv[++i]);
            } else if (a == "--top-k" && i + 1 < argc) {
                cli_opts.top_k = std::stoi(argv[++i]);
            } else if (a == "--top-p" && i + 1 < argc) {
                cli_opts.top_p = std::stof(argv[++i]);
            } else if (a == "--min-p" && i + 1 < argc) {
                cli_opts.min_p = std::stof(argv[++i]);
            } else if (a == "--seed" && i + 1 < argc) {
                cli_opts.seed = std::strtoull(argv[++i], nullptr, 10);
            } else if (a == "--ids" && i + 1 < argc) {
                ids_arg = argv[++i];
            } else if (a == "--jobs" && i + 1 < argc) {
                jobs_path = argv[++i];
            } else if (a == "--jobs-out" && i + 1 < argc) {
                jobs_out_dir = argv[++i];
            } else if (a == "--eval-mode" && i + 1 < argc) {
                eval_mode_str = argv[++i];
            } else if (a == "--dump-logits" && i + 1 < argc) {
                dump_logits_fmt = argv[++i];
            } else if (a == "--dump-spec-trace" && i + 1 < argc) {
#if defined(STRATA_GLIMMER_HIP)
                opts.spec_trace_path = argv[++i];
#else
                (void)argv[++i];
                std::cerr << "--dump-spec-trace is currently HIP-only\n";
                return 2;
#endif
            } else if (a == "--bench-batch" && i + 1 < argc) {
                bench_batch = std::stoi(argv[++i]);
                if (bench_batch < 1 || bench_batch > 64) {
                    std::cerr << "--bench-batch must be in 1..64\n";
                    return 2;
                }
            } else if (a == "--serve") {
                serve_line_proto = true;
            } else if (a == "--serve-stdio") {
                serve_stdio = true;
            } else if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            } else {
                if (serve_line_proto) {
                    unknown_args.push_back(a);
                } else {
                    std::cerr << "Unknown argument: " << a << "\n";
                    print_usage();
                    return 2;
                }
            }
        }

        if (info_mode) {
            if (info_path.empty()) {
                std::cerr << "--info requires a model.gguf path\n";
                return 2;
            }
            return print_model_info(info_path, info_kv);
        }

        for (const auto& ua : unknown_args) {
            std::fprintf(stderr, "[glimmer] ignoring unknown argument in --serve mode: %s\n", ua.c_str());
        }

        if (opts.target_gguf.empty()) {
            print_usage();
            return 2;
        }
        if (!jobs_path.empty()) {
#if defined(STRATA_GLIMMER_HIP)
            if (!eval_mode_str.empty() && eval_mode_str != "decode1" && eval_mode_str != "verify16" &&
                eval_mode_str != "prefill" && eval_mode_str != "batch4") {
                std::cerr << "FAIL unknown --eval-mode: " << eval_mode_str
                          << " (expected decode1, verify16, prefill, or batch4)\n";
                return 2;
            }
            if (!dump_logits_fmt.empty() && dump_logits_fmt != "f32" && dump_logits_fmt != "fp32") {
                std::cerr << "FAIL unknown --dump-logits format: " << dump_logits_fmt << " (expected f32)\n";
                return 2;
            }
            if (eval_mode_str == "batch4" && opts.parallel_slots < 4) {
                opts.parallel_slots = 4;
            }
#else
            if ((!eval_mode_str.empty() && eval_mode_str != "decode1") || !dump_logits_fmt.empty()) {
                std::cerr << "FAIL --eval-mode and --dump-logits are currently HIP-only\n";
                return 2;
            }
#endif
        }
        if (bench_batch > 0 && opts.parallel_slots < bench_batch) {
            opts.parallel_slots = bench_batch;
        }

        std::vector<std::vector<int32_t>> seed_prompts;
        if (!ids_arg.empty()) {
            std::string perr;
            if (!load_ids_arg(ids_arg, seed_prompts, perr)) {
                std::cerr << "FAIL " << perr << "\n";
                return 2;
            }
        }

        GlimmerEngine engine(opts);
        for (int d = 0; d < opts.gpus; ++d) {
            std::fprintf(stderr, "rank %d device bytes %zu (%.2f GiB)\n",
                         d, engine.device_bytes(d), engine.device_bytes(d) / (1024.0 * 1024.0 * 1024.0));
        }

        if (!jobs_path.empty()) {
            return run_jobs_mode(engine, jobs_path, jobs_out_dir, eval_mode_str, dump_logits_fmt);
        }

        if (bench_batch > 0) {
            return run_bench_batch_mode(engine, bench_batch, seed_prompts, max_tokens, cli_opts);
        }

        if (serve_line_proto) {
            return run_serve_line_proto(engine, opts.max_context, opts.gpus);
        }

        if (serve_stdio) {
            std::cout << "{\"ready\":true,\"capacity\":" << opts.max_context << "}" << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                std::vector<int32_t> ids;
                if (!parse_int_array(line, "ids", ids)) {
                    std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
                    continue;
                }
                double v = 0.0;
                int lim = max_tokens;
                if (get_json_num(line, "max_tokens", v)) lim = static_cast<int>(v);
                SampleOptions sopts;
                if (get_json_num(line, "temperature", v)) sopts.temperature = static_cast<float>(v);
                if (get_json_num(line, "top_k", v)) sopts.top_k = static_cast<int>(v);
                if (get_json_num(line, "top_p", v)) sopts.top_p = static_cast<float>(v);
                if (get_json_num(line, "min_p", v)) sopts.min_p = static_cast<float>(v);
                std::string raw_tok;
                bool bad_json = false;
                const bool has_pr = get_json_num_token(line, "penalty_repeat", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl; continue; }
                if (has_pr) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv) || fv <= 0.0f) {
                        std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_repeat = fv;
                }
                const bool has_pf = get_json_num_token(line, "penalty_freq", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl; continue; }
                if (has_pf) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_freq = fv;
                }
                const bool has_pp = get_json_num_token(line, "penalty_present", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl; continue; }
                if (has_pp) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_present = fv;
                }
                const bool has_pln = get_json_num_token(line, "penalty_last_n", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl; continue; }
                if (has_pln) {
                    int iv = 0;
                    if (!parse_strict_int(raw_tok, iv)) {
                        std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_last_n = iv;
                }
                if (get_json_num(line, "seed", v)) sopts.seed = static_cast<uint64_t>(v);
                const bool stream = get_json_bool(line, "stream", false);
                const bool feedback = get_json_bool(line, "feedback", false);
                const bool reuse = get_json_bool(line, "reuse", true);

                RunStats stats;
                auto gen = engine.generate(ids, lim, sopts, reuse, stats,
                    [&](const std::vector<int32_t>& delta) -> bool {
                        if (!stream) return true;
                        std::cout << "{\"delta\":[";
                        for (size_t i = 0; i < delta.size(); ++i) {
                            if (i) std::cout << ",";
                            std::cout << delta[i];
                        }
                        std::cout << "]}" << std::endl;
                        if (feedback) {
                            std::string fb;
                            if (!std::getline(std::cin, fb) || fb == "stop") return false;
                        }
                        return true;
                    });

                std::cout << "{\"ids\":[";
                for (size_t i = 0; i < gen.size(); ++i) {
                    if (i) std::cout << ",";
                    std::cout << gen[i];
                }
                std::cout << "],\"n\":" << stats.prompt_tokens
                          << ",\"cached_tokens\":" << stats.cached_tokens
                          << ",\"setup_s\":" << stats.setup_s
                          << ",\"pp_s\":" << stats.pp_s
                          << ",\"seconds\":" << stats.decode_s
                          << ",\"rounds\":" << stats.rounds
                          << ",\"ms\":" << (stats.rounds > 0 ? stats.decode_s * 1000.0 / stats.rounds : 0.0)
                          << ",\"tok_s\":" << stats.tok_s
                          << ",\"wall_s\":" << stats.wall_s << "}" << std::endl;
            }
            return 0;
        }

        const std::vector<int32_t> cli_ids = seed_prompts.empty()
                                                 ? std::vector<int32_t>{engine.config().bos_id}
                                                 : seed_prompts.front();
        RunStats stats;
        auto gen = engine.generate(cli_ids, max_tokens, cli_opts, false, stats);
        std::printf("prompt=%d generated=%d pp_s=%.4f decode_s=%.4f tok_s=%.2f wall_s=%.4f\nids:",
                    stats.prompt_tokens, stats.generated_tokens, stats.pp_s, stats.decode_s,
                    stats.tok_s, stats.wall_s);
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
