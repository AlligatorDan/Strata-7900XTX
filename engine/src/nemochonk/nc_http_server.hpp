// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_tekken.hpp"
#include "nc_sampling.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s != INVALID_SOCKET) ::shutdown(s, SD_BOTH); }
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s >= 0) ::shutdown(s, SHUT_RDWR); }
#endif

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string default_reasoning_effort = "low";
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    bool has_default_seed = false;
    int default_max_tokens = 2048;
};

using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }

    static void append_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        os << buf;
                    } else {
                        os << (char)c;
                    }
            }
        }
        os << '"';
    }

    void dump_to(std::ostringstream& os) const {
        switch (type) {
            case Null: os << "null"; break;
            case Bool: os << (b ? "true" : "false"); break;
            case Num: {
                double iv = 0.0;
                if (std::isfinite(n) && std::modf(n, &iv) == 0.0 && std::fabs(n) < 9e15) {
                    os << (long long)iv;
                } else {
                    os << n;
                }
                break;
            }
            case Str: append_escaped(os, s); break;
            case Arr:
                os << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) os << ',';
                    arr[i].dump_to(os);
                }
                os << ']';
                break;
            case Obj:
                os << '{';
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) os << ',';
                    first = false;
                    append_escaped(os, kv.first);
                    os << ':';
                    kv.second.dump_to(os);
                }
                os << '}';
                break;
        }
    }

    std::string dump() const {
        std::ostringstream os;
        dump_to(os);
        return os.str();
    }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            const size_t saved_pos = pos;
                            bool combined = false;
                            if (pos + 6 <= src.size() && src[pos] == '\\' && src[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    combined = true;
                                } else {
                                    // Unpaired high surrogate followed by a non-low \uXXXX: preserve the second escape!
                                    pos = saved_pos;
                                }
                            }
                            if (!combined) cp = 0xFFFDu;
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFDu; // unpaired low surrogate
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false; // RFC 8259: reject unknown escape sequences
                }
            } else {
                if ((unsigned char)c < 0x20u) return false; // RFC 8259: reject unescaped control characters
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            // Strict RFC 8259 number grammar (rejects NaN, Inf, hex 0x..., leading zeros, overflow).
            size_t p = pos;
            if (src[p] == '-') {
                ++p;
                if (p >= src.size()) return false;
            }
            if (src[p] == '0') {
                ++p;
                if (p < src.size() && src[p] >= '0' && src[p] <= '9') return false;
            } else if (src[p] >= '1' && src[p] <= '9') {
                while (p < src.size() && src[p] >= '0' && src[p] <= '9') ++p;
            } else {
                return false;
            }
            if (p < src.size() && src[p] == '.') {
                ++p;
                if (p >= src.size() || src[p] < '0' || src[p] > '9') return false;
                while (p < src.size() && src[p] >= '0' && src[p] <= '9') ++p;
            }
            if (p < src.size() && (src[p] == 'e' || src[p] == 'E')) {
                ++p;
                if (p < src.size() && (src[p] == '+' || src[p] == '-')) ++p;
                if (p >= src.size() || src[p] < '0' || src[p] > '9') return false;
                while (p < src.size() && src[p] >= '0' && src[p] <= '9') ++p;
            }
            std::string num_s = src.substr(pos, p - pos);
            char* endp = nullptr;
            double v = std::strtod(num_s.c_str(), &endp);
            if (endp != num_s.c_str() + num_s.size() || !std::isfinite(v)) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = p;
            return true;
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

// Sanitize any invalid or truncated UTF-8 bytes by replacing them with U+FFFD.
static inline std::string sanitize_utf8_final(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    size_t i = 0, n = in.size();
    while (i < n) {
        const unsigned char b0 = (unsigned char)in[i];
        if (b0 < 0x80u) {
            out.push_back((char)b0);
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && i + 1 < n &&
                   (((unsigned char)in[i + 1] & 0xC0u) == 0x80u)) {
            out.append(in, i, 2);
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n &&
                   (((unsigned char)in[i + 1] & 0xC0u) == 0x80u) &&
                   (((unsigned char)in[i + 2] & 0xC0u) == 0x80u) &&
                   !(b0 == 0xE0u && (unsigned char)in[i + 1] < 0xA0u) &&
                   !(b0 == 0xEDu && (unsigned char)in[i + 1] >= 0xA0u)) {
            out.append(in, i, 3);
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && i + 3 < n &&
                   (((unsigned char)in[i + 1] & 0xC0u) == 0x80u) &&
                   (((unsigned char)in[i + 2] & 0xC0u) == 0x80u) &&
                   (((unsigned char)in[i + 3] & 0xC0u) == 0x80u) &&
                   !(b0 == 0xF0u && (unsigned char)in[i + 1] < 0x90u) &&
                   !(b0 == 0xF4u && (unsigned char)in[i + 1] >= 0x90u)) {
            out.append(in, i, 4);
            i += 4;
        } else {
            out.append("\xEF\xBF\xBD", 3); // U+FFFD replacement character
            ++i;
        }
    }
    return out;
}

// Hold back any incomplete trailing UTF-8 multibyte sequence in `pending` across token boundaries,
// and sanitize any invalid interior bytes in the ready prefix so JSON output is ALWAYS valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return sanitize_utf8_final(ready);
}

// Non-blocking peer disconnect probe (works during queued, prefill, and non-streaming waits; uses poll() on POSIX).
static inline bool is_socket_disconnected(nc_sock_t fd) {
#ifdef _WIN32
    fd_set rfds, efds;
    FD_ZERO(&rfds);
    FD_ZERO(&efds);
    FD_SET(fd, &rfds);
    FD_SET(fd, &efds);
    timeval tv{0, 0};
    int sel = ::select(0, &rfds, nullptr, &efds, &tv);
    if (sel < 0) return true;
    if (sel == 0) return false;
    if (FD_ISSET(fd, &efds)) return true;
    if (FD_ISSET(fd, &rfds)) {
        char probe = 0;
        int rc = ::recv(fd, &probe, 1, MSG_PEEK);
        if (rc == 0) return true;
        if (rc < 0) {
            int we = WSAGetLastError();
            return (we != WSAEWOULDBLOCK && we != WSAEINTR);
        }
    }
    return false;
#else
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    int sel = ::poll(&pfd, 1, 0);
    if (sel < 0) return (errno != EINTR);
    if (sel == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char probe = 0;
        ssize_t rc = ::recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
        if (rc == 0) return true;
        if (rc < 0) return (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR);
    }
    return false;
#endif
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#elif defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline bool is_loopback_host(const std::string& host_hdr) {
    if (host_hdr.empty() || host_hdr.size() > 256) return false;
    std::string h;
    h.reserve(host_hdr.size());
    for (unsigned char uc : host_hdr) {
        if (uc < 0x20 || uc == 0x7F) return false;
        if (uc >= 'A' && uc <= 'Z') h.push_back((char)(uc - 'A' + 'a'));
        else h.push_back((char)uc);
    }
    if (h == "::1") return true;
    if (h.size() >= 5 && h.compare(0, 5, "[::1]") == 0) {
        if (h.size() == 5) return true;
        if (h[5] != ':') return false;
        size_t i = 6;
        if (i >= h.size()) return false;
        while (i < h.size() && h[i] >= '0' && h[i] <= '9') ++i;
        return i == h.size();
    }
    const size_t colon = h.find(':');
    std::string base = (colon == std::string::npos) ? h : h.substr(0, colon);
    if (colon != std::string::npos) {
        size_t i = colon + 1;
        if (i >= h.size()) return false;
        while (i < h.size() && h[i] >= '0' && h[i] <= '9') ++i;
        if (i != h.size()) return false;
    }
    if (base == "localhost") return true;
    if (base.empty() || base == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, base.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    std::string lo;
    lo.reserve(origin.size());
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
        if (c >= 'A' && c <= 'Z') lo.push_back((char)(c - 'A' + 'a'));
        else lo.push_back((char)c);
    }
    static const char* const kPrefixes[] = {
        "http://localhost",  "https://localhost",
        "http://127.0.0.1",  "https://127.0.0.1",
        "http://[::1]",      "https://[::1]",
        "tauri://localhost", "https://tauri.localhost",
        "app://localhost",
    };
    for (const char* pref : kPrefixes) {
        const size_t n = std::strlen(pref);
        if (lo.size() >= n && lo.compare(0, n, pref) == 0) {
            if (lo.size() == n) return true;
            const char next = lo[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= lo.size()) return false;
                while (i < lo.size() && lo[i] >= '0' && lo[i] <= '9') ++i;
                return i == lo.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    (void)bind_loopback;
    // Reflect only validated loopback / local desktop-app origins (never wildcard '*').
    // Combined with loopback Origin/Host 403 enforcement in handle_connection, this blocks both
    // cross-origin simple POSTs and DNS rebinding from untrusted browser pages.
    if (is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    return "Vary: Origin\r\n";
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text,
                                      const std::string& body, const std::string& cors_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

enum class ChunkedStatus { Incomplete, Complete, Error, TooLarge };

// Strictly O(N) incremental RFC 9112 chunked transfer decoder (no quadratic re-parsing on large bodies).
struct ChunkedDecoder {
    static constexpr size_t kMaxBody = 64ULL * 1024ULL * 1024ULL;
    enum class State { SizeLine, Data, DataCrlf, Trailer, Done, Err, OverLimit };
    State state = State::SizeLine;
    std::string buf;
    size_t pos = 0;
    size_t rem_data = 0;
    std::string out;

    ChunkedStatus feed(const char* data, size_t n) {
        if (n > 0) buf.append(data, n);
        for (;;) {
            if (state == State::Done) return ChunkedStatus::Complete;
            if (state == State::Err) return ChunkedStatus::Error;
            if (state == State::OverLimit) return ChunkedStatus::TooLarge;

            if (state == State::SizeLine) {
                size_t crlf = buf.find("\r\n", pos);
                if (crlf == std::string::npos) {
                    if (buf.size() - pos > 1024u) { state = State::Err; return ChunkedStatus::Error; }
                    compact();
                    return ChunkedStatus::Incomplete;
                }
                std::string hex = buf.substr(pos, crlf - pos);
                size_t semi = hex.find(';');
                if (semi != std::string::npos) hex.resize(semi);
                size_t b0 = hex.find_first_not_of(" \t");
                if (b0 == std::string::npos) { state = State::Err; return ChunkedStatus::Error; }
                size_t b1 = hex.find_last_not_of(" \t");
                hex = hex.substr(b0, b1 - b0 + 1);
                if (hex.empty() || hex.size() > 16) { state = State::Err; return ChunkedStatus::Error; }
                size_t sz = 0;
                bool overflowed = false;
                for (char ch : hex) {
                    size_t d = 0;
                    if (ch >= '0' && ch <= '9') d = (size_t)(ch - '0');
                    else if (ch >= 'a' && ch <= 'f') d = (size_t)(ch - 'a' + 10);
                    else if (ch >= 'A' && ch <= 'F') d = (size_t)(ch - 'A' + 10);
                    else { state = State::Err; return ChunkedStatus::Error; }
                    if (sz > (kMaxBody >> 4)) overflowed = true;
                    else sz = (sz << 4) | d;
                }
                if (overflowed || sz > kMaxBody || out.size() + sz > kMaxBody) {
                    state = State::OverLimit;
                    return ChunkedStatus::TooLarge;
                }
                pos = crlf + 2;
                if (sz == 0) {
                    state = State::Trailer;
                } else {
                    rem_data = sz;
                    state = State::Data;
                }
            } else if (state == State::Data) {
                const size_t avail = buf.size() - pos;
                if (avail == 0) { compact(); return ChunkedStatus::Incomplete; }
                const size_t take = std::min(avail, rem_data);
                out.append(buf, pos, take);
                pos += take;
                rem_data -= take;
                if (rem_data == 0) state = State::DataCrlf;
                else { compact(); return ChunkedStatus::Incomplete; }
            } else if (state == State::DataCrlf) {
                if (buf.size() - pos < 2) { compact(); return ChunkedStatus::Incomplete; }
                if (buf[pos] != '\r' || buf[pos + 1] != '\n') { state = State::Err; return ChunkedStatus::Error; }
                pos += 2;
                state = State::SizeLine;
            } else if (state == State::Trailer) {
                const size_t avail = buf.size() - pos;
                if (avail < 2) { compact(); return ChunkedStatus::Incomplete; }
                if (buf[pos] == '\r' && buf[pos + 1] == '\n') {
                    pos += 2;
                    state = State::Done;
                    return ChunkedStatus::Complete;
                }
                size_t tend = buf.find("\r\n\r\n", pos);
                if (tend != std::string::npos) {
                    pos = tend + 4;
                    state = State::Done;
                    return ChunkedStatus::Complete;
                }
                if (avail > 65536u) { state = State::Err; return ChunkedStatus::Error; }
                compact();
                return ChunkedStatus::Incomplete;
            }
        }
    }

    void compact() {
        if (pos >= 65536u) {
            buf.erase(0, pos);
            pos = 0;
        }
    }
};

static inline ChunkedStatus decode_chunked_body_checked(const std::string& raw, std::string& out) {
    ChunkedDecoder dec;
    ChunkedStatus st = dec.feed(raw.data(), raw.size());
    out = std::move(dec.out);
    return st;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out) {
    return decode_chunked_body_checked(raw, out) == ChunkedStatus::Complete;
}

static inline int nc_recv_interruptible(nc_sock_t fd, char* buf, size_t len,
                                        const std::atomic<bool>* stop_flag = nullptr,
                                        int total_timeout_ms = 30000) {
    int waited_ms = 0;
    constexpr int kSliceMs = 100;
    while (waited_ms < total_timeout_ms) {
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) return -1;
#ifdef _WIN32
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(fd, &rfds);
        timeval tv{0, kSliceMs * 1000};
        int r = ::select(0, &rfds, nullptr, nullptr, &tv);
        if (r < 0) return -1;
        if (r == 0) { waited_ms += kSliceMs; continue; }
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) return -1;
        return ::recv(fd, buf, (int)len, 0);
#else
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int r = ::poll(&pfd, 1, kSliceMs);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) { waited_ms += kSliceMs; continue; }
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) return -1;
        ssize_t n = ::recv(fd, buf, len, 0);
        return (int)n;
#endif
    }
    return -1;
}

static inline bool read_http_request(nc_sock_t fd, HttpRequest& req, int* err_status = nullptr,
                                     const std::atomic<bool>* stop_flag = nullptr) {
    if (err_status) *err_status = 0;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        int n = nc_recv_interruptible(fd, tmp, sizeof(tmp), stop_flag);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        if (buf.size() > 64 * 1024 * 1024) return false;
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    std::string rest = buf.substr(hdr_end + 4);
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        ChunkedDecoder dec;
        ChunkedStatus st = dec.feed(rest.data(), rest.size());
        for (;;) {
            if (st == ChunkedStatus::Complete) { req.body = std::move(dec.out); return true; }
            if (st == ChunkedStatus::Error) { if (err_status) *err_status = 400; return false; }
            if (st == ChunkedStatus::TooLarge) { if (err_status) *err_status = 413; return false; }
            int n = nc_recv_interruptible(fd, tmp, sizeof(tmp), stop_flag);
            if (n <= 0) return false;
            st = dec.feed(tmp, (size_t)n);
        }
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '\0' || *cs == '-') { if (err_status) *err_status = 400; return false; }
        char* endp = nullptr;
        unsigned long long v = std::strtoull(cs, &endp, 10);
        if (endp == cs) { if (err_status) *err_status = 400; return false; }
        while (*endp == ' ' || *endp == '\t') ++endp;
        if (*endp != '\0') { if (err_status) *err_status = 400; return false; }
        content_len = (size_t)v;
        if (content_len > 64 * 1024 * 1024) { if (err_status) *err_status = 413; return false; }
    }
    while (rest.size() < content_len) {
        int n = nc_recv_interruptible(fd, tmp, sizeof(tmp), stop_flag);
        if (n <= 0) return false;
        rest.append(tmp, (size_t)n);
        if (rest.size() > 64 * 1024 * 1024) return false;
    }
    if (rest.size() > content_len) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline void extract_message_content(const JVal& content_val,
                                           std::vector<TekkenTokenizer::ContentPart>& out_parts,
                                           std::string& out_plain) {
    out_parts.clear();
    out_plain.clear();
    if (content_val.type == JVal::Str) {
        out_plain = content_val.s;
        return;
    }
    if (content_val.type != JVal::Arr) return;
    bool has_image = false;
    bool prev_was_text = false;
    for (const auto& part : content_val.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* t = part.get("type");
        const std::string tp = t ? t->as_str() : "";
        if (tp.empty() || tp == "text" || tp == "input_text") {
            const auto* txt = part.get("text");
            if (txt && txt->type == JVal::Str && !txt->s.empty()) {
                if (!out_plain.empty()) out_plain.push_back('\n');
                out_plain += txt->s;
                if (prev_was_text && !out_parts.empty() && !out_parts.back().is_image) {
                    out_parts.back().text.push_back('\n');
                    out_parts.back().text += txt->s;
                } else {
                    out_parts.push_back(TekkenTokenizer::ContentPart{false, txt->s, {}});
                }
                prev_was_text = true;
            }
        } else if (tp == "image_url" || tp == "input_image") {
            std::string url;
            const auto* iu = part.get("image_url");
            if (iu && iu->type == JVal::Obj) {
                if (const auto* u = iu->get("url"); u && u->type == JVal::Str) url = u->s;
            } else if (iu && iu->type == JVal::Str) {
                url = iu->s;
            }
            if (!url.empty()) {
                out_parts.push_back(TekkenTokenizer::ContentPart{true, {}, std::move(url)});
                has_image = true;
                prev_was_text = false;
            }
        } else if (tp == "image") {
            std::string url;
            if (const auto* src = part.get("source"); src && src->type == JVal::Obj) {
                const auto* st = src->get("type");
                if (st && st->type == JVal::Str && st->s == "base64") {
                    const auto* mt = src->get("media_type");
                    const auto* dt = src->get("data");
                    if (dt && dt->type == JVal::Str && !dt->s.empty()) {
                        const std::string mime = (mt && mt->type == JVal::Str && !mt->s.empty()) ? mt->s : "image/png";
                        url = "data:" + mime + ";base64," + dt->s;
                    }
                } else if (const auto* u = src->get("url"); u && u->type == JVal::Str) {
                    url = u->s;
                }
            } else if (const auto* u = part.get("url"); u && u->type == JVal::Str) {
                url = u->s;
            }
            if (!url.empty()) {
                out_parts.push_back(TekkenTokenizer::ContentPart{true, {}, std::move(url)});
                has_image = true;
                prev_was_text = false;
            }
        }
    }
    if (!has_image) {
        out_parts.clear();
    }
}

struct HttpGenJob {
    uint64_t req_id = 0;
    bool is_text_completion = false;
    bool stream = false;
    std::vector<int> prompt_ids;
    std::vector<std::string> image_urls;
    NcSamplingParams sp{};
    uint64_t seed = 42;
    int max_tokens = 2048;
    std::vector<std::string> stop_seqs;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> token_queue;
    bool prefill_done = false;
    bool finished = false;
    bool failed = false;
    std::string error_msg;
    std::atomic<bool> cancelled{false};

    int cache_n = 0;
    int prompt_tok_count = 0;
    int assigned_slot = -1;
    double pp_ms = 0.0;
    double tg_ms = 0.0;
    double hit_pct = 0.0;
    double mtp_pct = 0.0;
    bool hit_rate_shared = false;
    std::chrono::steady_clock::time_point tg_t0{};
};

class HttpContinuousScheduler {
public:
    HttpContinuousScheduler(NcEngine& eng, const NcEngineOpts& opts)
        : eng_(eng), opts_(opts), num_slots_(std::max(1, eng.num_slots())) {
        slots_.resize((size_t)num_slots_);
        slot_lru_ts_.assign((size_t)num_slots_, 0);
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~HttpContinuousScheduler() {
        stop();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_flag_.load(std::memory_order_acquire)) return;
            stop_flag_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    bool enqueue(const std::shared_ptr<HttpGenJob>& job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_flag_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->failed = true;
                job->error_msg = "server shutting down";
                job->finished = true;
                job->cv.notify_all();
                return false;
            }
            pending_.push_back(job);
            queue_depth_.store((int)pending_.size(), std::memory_order_relaxed);
        }
        cv_.notify_one();
        return true;
    }

    void wake() { cv_.notify_one(); }

    struct StepTelemetry {
        struct Bucket {
            uint64_t steps = 0;
            uint64_t tokens = 0;
            double wall_ms = 0.0;
        };
        // dec[0] = B=1 (MTP/Lookup), dec[1] = B=1 (base), dec[2..6] = B=2..6
        Bucket dec[7];
        uint64_t pf_slices = 0;
        uint64_t pf_tokens = 0;
        double pf_wall_ms = 0.0;
    };

    int total_slots() const { return num_slots_; }
    int slots_processing() const { return slots_busy_.load(std::memory_order_relaxed); }
    int slots_idle() const { return std::max(0, num_slots_ - slots_processing()); }
    int queue_depth() const { return queue_depth_.load(std::memory_order_relaxed); }
    StepTelemetry telemetry_snapshot() const {
        std::lock_guard<std::mutex> lk(telem_mu_);
        return telem_;
    }

private:
    struct SlotState {
        std::shared_ptr<HttpGenJob> job;
        bool prefill_started = false;
        bool prefill_done = false;
        bool slot_done = false;
        bool sys_cp_pending = false;
        int sys_cp_pos = 0;
        bool had_concurrent_batch = false;
        int prefill_off = 0;
        std::vector<int> split_points;
        size_t split_idx = 0;
        int cur_tok = 0;
        int gen_emitted = 0;
        std::mt19937_64 rng;
        std::chrono::steady_clock::time_point admit_t0{};
        std::chrono::steady_clock::time_point pp_t0{};
        uint64_t stat_lookups_0 = 0;
        uint64_t stat_hits_0 = 0;
        uint64_t mtp_acc = 0;
        uint64_t mtp_drf = 0;
    };

    void cancel_slot(int s) {
        auto& sl = slots_[(size_t)s];
        eng_.release_prefill_scratch_now();
        // Client cancelled cleanly between completed chunks: preserve valid partial KV progress & checkpoint!
        if (eng_.slot_pos(s) >= 16) {
            eng_.save_prefix_checkpoint_slot(s);
        }
        slot_lru_ts_[(size_t)s] = ++lru_clock_;
        if (!sl.job) return;
        {
            std::lock_guard<std::mutex> jlk(sl.job->mu);
            sl.job->finished = true;
        }
        sl.job->cv.notify_all();
        sl.job.reset();
        sl.prefill_started = sl.prefill_done = sl.slot_done = sl.sys_cp_pending = sl.had_concurrent_batch = false;
    }

    void fail_slot(int s, const std::string& err) {
        auto& sl = slots_[(size_t)s];
        eng_.release_prefill_scratch_now();
        // Destructively invalidate engine slot state (wipes checkpoints + KV tracker) on failure!
        eng_.invalidate_slot(s);
        if (!sl.job) return;
        {
            std::lock_guard<std::mutex> jlk(sl.job->mu);
            sl.job->failed = true;
            sl.job->error_msg = err;
            sl.job->finished = true;
        }
        sl.job->cv.notify_all();
        sl.job.reset();
        sl.prefill_started = sl.prefill_done = sl.slot_done = sl.sys_cp_pending = sl.had_concurrent_batch = false;
    }

    void record_decode_step(int bucket, int n_toks, double dt_ms) {
        if (bucket < 0 || bucket >= 7 || n_toks <= 0 || dt_ms <= 0.0) return;
        std::lock_guard<std::mutex> lk(telem_mu_);
        auto& b = telem_.dec[bucket];
        b.steps += 1;
        b.tokens += (uint64_t)n_toks;
        b.wall_ms += dt_ms;
        telem_dirty_ = true;
    }

    void record_prefill_slice(int n_toks, double dt_ms) {
        if (n_toks <= 0 || dt_ms <= 0.0) return;
        std::lock_guard<std::mutex> lk(telem_mu_);
        telem_.pf_slices += 1;
        telem_.pf_tokens += (uint64_t)n_toks;
        telem_.pf_wall_ms += dt_ms;
        telem_dirty_ = true;
    }

    void maybe_log_telemetry() {
        StepTelemetry snap{};
        {
            std::lock_guard<std::mutex> lk(telem_mu_);
            if (!telem_dirty_) return;
            telem_dirty_ = false;
            snap = telem_;
        }
        char line[640];
        int off = std::snprintf(line, sizeof(line), "[nc-http] telemetry:");
        const char* names[7] = {"b1_mtp", "b1_base", "b2", "b3", "b4", "b5", "b6"};
        const int streams[7] = {1, 1, 2, 3, 4, 5, 6};
        for (int i = 0; i < 7; ++i) {
            const auto& b = snap.dec[i];
            if (b.steps == 0 || b.wall_ms <= 0.0) continue;
            const double agg = 1000.0 * (double)b.tokens / b.wall_ms;
            if (off < (int)sizeof(line) - 1) {
                if (streams[i] > 1) {
                    off += std::snprintf(line + off, sizeof(line) - (size_t)off,
                                         " %s=%.1f(%.1f/s,%llut/%llust)", names[i], agg,
                                         agg / (double)streams[i],
                                         (unsigned long long)b.tokens, (unsigned long long)b.steps);
                } else {
                    off += std::snprintf(line + off, sizeof(line) - (size_t)off,
                                         " %s=%.1f(%llut/%llust)", names[i], agg,
                                         (unsigned long long)b.tokens, (unsigned long long)b.steps);
                }
            }
        }
        if (snap.pf_slices > 0 && snap.pf_wall_ms > 0.0 && off < (int)sizeof(line) - 1) {
            const double pf_tps = 1000.0 * (double)snap.pf_tokens / snap.pf_wall_ms;
            off += std::snprintf(line + off, sizeof(line) - (size_t)off,
                                 " pp_gpu=%.1f(%llut/%llusl)", pf_tps,
                                 (unsigned long long)snap.pf_tokens, (unsigned long long)snap.pf_slices);
        }
        std::fprintf(stderr, "%s\n", line);
        std::fflush(stderr);
    }

    void finish_slot(int s, const int* final_toks = nullptr, int n_final_toks = 0, bool allow_checkpoint = true) {
        auto& sl = slots_[(size_t)s];
        if (!sl.job) return;
        const auto now = std::chrono::steady_clock::now();
        if (!sl.prefill_done) {
            eng_.release_prefill_scratch_now();
        } else if (allow_checkpoint && sl.gen_emitted > 0 && eng_.slot_pos(s) >= 16) {
            eng_.save_prefix_checkpoint_slot(s);
        }
        slot_lru_ts_[(size_t)s] = ++lru_clock_;
        const auto& st = eng_.stats();
        const uint64_t d_look = (st.total_expert_lookups >= sl.stat_lookups_0) ? (st.total_expert_lookups - sl.stat_lookups_0) : 0;
        const uint64_t tot_hits = st.vram_expert_hits + st.peer_expert_hits;
        const uint64_t d_hits = (tot_hits >= sl.stat_hits_0) ? (tot_hits - sl.stat_hits_0) : 0;
        const uint64_t d_macc = sl.mtp_acc;
        const uint64_t d_mdrf = sl.mtp_drf;
        auto done_job = sl.job;
        {
            std::lock_guard<std::mutex> jlk(done_job->mu);
            for (int i = 0; i < n_final_toks; ++i) {
                done_job->token_queue.push_back(final_toks[i]);
            }
            if (sl.prefill_done) {
                done_job->tg_ms = std::chrono::duration<double, std::milli>(now - done_job->tg_t0).count();
            }
            done_job->hit_pct = (d_look > 0) ? (100.0 * (double)d_hits / (double)d_look) : 0.0;
            done_job->mtp_pct = (d_mdrf > 0) ? (100.0 * (double)d_macc / (double)d_mdrf) : 0.0;
            done_job->hit_rate_shared = sl.had_concurrent_batch;
            done_job->finished = true;
        }
        done_job->cv.notify_all();
        sl.job.reset();
        sl.prefill_started = sl.prefill_done = sl.slot_done = sl.sys_cp_pending = sl.had_concurrent_batch = false;
        completed_jobs_++;
        if (completed_jobs_ % 25 == 0) maybe_log_telemetry();
    }

    void update_busy_count() {
        int busy = 0;
        for (int s = 0; s < num_slots_; ++s) {
            if (slots_[(size_t)s].job) ++busy;
        }
        slots_busy_.store(busy, std::memory_order_relaxed);
    }

    void run_loop() {
        eng_.pin_host_thread();
        const auto& pl = eng_.placement();
        for (;;) {
            if (stop_flag_.load(std::memory_order_acquire)) break;
            // 1. Reap finished / cancelled slots
            for (int s = 0; s < num_slots_; ++s) {
                auto& sl = slots_[(size_t)s];
                if (!sl.job) continue;
                if (sl.slot_done || sl.job->cancelled.load(std::memory_order_acquire) ||
                    (sl.prefill_done && (sl.gen_emitted >= sl.job->max_tokens || eng_.slot_pos(s) >= opts_.max_ctx))) {
                    finish_slot(s);
                }
            }

            // 2. Admit pending jobs into free slots (wait if totally idle)
            {
                std::unique_lock<std::mutex> lk(mu_);
                int busy_now = 0;
                for (int s = 0; s < num_slots_; ++s) if (slots_[(size_t)s].job) ++busy_now;
                slots_busy_.store(busy_now, std::memory_order_relaxed);
                if (busy_now == 0 && pending_.empty()) {
                    lk.unlock();
                    maybe_log_telemetry();
                    lk.lock();
                }
                if (busy_now == 0 && pending_.empty()) {
                    cv_.wait(lk, [&]() { return stop_flag_.load(std::memory_order_acquire) || !pending_.empty(); });
                    if (stop_flag_.load(std::memory_order_acquire)) break;
                }
                if (stop_flag_.load(std::memory_order_acquire)) break;
                bool slot_busy[6] = {};
                int free_cnt = 0;
                for (int s = 0; s < num_slots_; ++s) {
                    slot_busy[s] = (slots_[(size_t)s].job != nullptr);
                    if (!slot_busy[s]) ++free_cnt;
                }
                for (auto it = pending_.begin(); it != pending_.end(); ) {
                    auto job = *it;
                    if (job->cancelled.load(std::memory_order_acquire)) {
                        {
                            std::lock_guard<std::mutex> jlk(job->mu);
                            job->finished = true;
                        }
                        job->cv.notify_all();
                        it = pending_.erase(it);
                        continue;
                    }
                    if (free_cnt == 0) {
                        ++it;
                        continue;
                    }
                    const bool needs_slot0 = (!job->image_urls.empty() && eng_.has_mmproj());
                    int chosen = -1;
                    if (needs_slot0) {
                        if (!slot_busy[0]) chosen = 0;
                    } else {
                        // Non-clobbering prefix-aware admission:
                        // 1) Exact live continuation (mlen == slot_pos): assign directly (zero copy, zero rewind).
                        // 2) Deep same-conversation checkpoint rewind (e.g. OpenCode/OpenAI client stripped prior
                        //    [THINK]...[/THINK] block so mlen matches past [/SYSTEM_PROMPT], or >=75% of a
                        //    system-less slot): reclaim match_slot in place instead of cloning onto another slot!
                        // 3) Shorter shared tools/system prefix (mlen <= [/SYSTEM_PROMPT]): preserve that idle
                        //    chat's long context by picking an empty (or LRU) slot and cloning the prefix into it.
                        // 4) No match: prefer empty slot 0 if MTP is loaded (so solo chats get MTP), else empty, else LRU.
                        int match_slot = -1;
                        bool exact_live = false;
                        const int mlen = eng_.find_best_free_slot_prefix_match(
                            job->prompt_ids.data(), (int)job->prompt_ids.size(), slot_busy, match_slot, &exact_live);
                        int sys_end_pos = 0;
                        const int p_sz = (int)job->prompt_ids.size();
                        for (int pi = 0; pi < p_sz - 1; ++pi) {
                            if (job->prompt_ids[(size_t)pi] == TekkenTokenizer::ID_SYS_END) {
                                sys_end_pos = pi + 1;
                                break;
                            }
                        }
                        const int match_slot_pos = (match_slot >= 0) ? eng_.slot_pos(match_slot) : 0;
                        const bool same_conv_rewind =
                            (mlen > 0 && match_slot >= 0 && !slot_busy[match_slot]) &&
                            (exact_live ||
                             (sys_end_pos > 0 && mlen > sys_end_pos) ||
                             (sys_end_pos == 0 && mlen >= 256 && mlen * 4 >= match_slot_pos * 3));
                        if (same_conv_rewind) {
                            chosen = match_slot;
                        } else {
                            // Prefer empty free slot (preferring slot 0 if MTP loaded & no prefix match), else oldest LRU.
                            int empty_slot = -1;
                            if (mlen == 0 && pl.mtp_loaded && !slot_busy[0] && eng_.slot_pos(0) == 0) {
                                empty_slot = 0;
                            } else {
                                for (int s = 0; s < num_slots_; ++s) {
                                    if (!slot_busy[s] && s != match_slot && eng_.slot_pos(s) == 0) {
                                        empty_slot = s;
                                        break;
                                    }
                                }
                            }
                            if (empty_slot >= 0) {
                                chosen = empty_slot;
                            } else {
                                uint64_t best_lru = UINT64_MAX;
                                for (int s = 0; s < num_slots_; ++s) {
                                    if (!slot_busy[s] && slot_lru_ts_[(size_t)s] < best_lru) {
                                        best_lru = slot_lru_ts_[(size_t)s];
                                        chosen = s;
                                    }
                                }
                            }
                        }
                    }
                    if (chosen < 0) {
                        ++it;
                        continue;
                    }
                    slot_busy[chosen] = true;
                    --free_cnt;
                    auto& sl = slots_[(size_t)chosen];
                    sl = SlotState{};
                    sl.job = job;
                    sl.rng.seed(job->seed);
                    sl.admit_t0 = std::chrono::steady_clock::now();
                    {
                        std::lock_guard<std::mutex> jlk(job->mu);
                        job->assigned_slot = chosen;
                    }
                    it = pending_.erase(it);
                }
                queue_depth_.store((int)pending_.size(), std::memory_order_relaxed);
            }
            update_busy_count();

            // Partition active slots into decode-ready and prefilling.
            // Anti-HOL + starvation-free SRPT aging: finish any in-flight [/SYSTEM_PROMPT] checkpoint first so peers
            // can clone it, then pick lowest aged remaining tokens (rem - age_ms * 10) so long prompts never starve!
            const auto sched_now = std::chrono::steady_clock::now();
            int dec_slots[6] = {};
            int n_dec = 0;
            int pf_slot = -1;
            int64_t pf_best_prio = INT64_MAX;
            bool pf_best_syscp = false;
            int active_total = 0;
            for (int s = 0; s < num_slots_; ++s) {
                auto& sl = slots_[(size_t)s];
                if (!sl.job || sl.job->cancelled.load(std::memory_order_acquire)) continue;
                ++active_total;
                if (sl.prefill_done) {
                    if (n_dec < 6) dec_slots[n_dec++] = s;
                } else {
                    const int64_t rem = (int64_t)std::max(0, (int)sl.job->prompt_ids.size() - sl.prefill_off);
                    const double age_ms = std::chrono::duration<double, std::milli>(sched_now - sl.admit_t0).count();
                    const int64_t prio = rem - (int64_t)(age_ms * 10.0);
                    const bool syscp = sl.prefill_started && sl.sys_cp_pending;
                    if (pf_slot < 0 || (syscp && !pf_best_syscp) || (syscp == pf_best_syscp && prio < pf_best_prio)) {
                        pf_slot = s;
                        pf_best_prio = prio;
                        pf_best_syscp = syscp;
                    }
                }
            }
            if (active_total > 1) {
                for (int s = 0; s < num_slots_; ++s) {
                    if (slots_[(size_t)s].job) slots_[(size_t)s].had_concurrent_batch = true;
                }
            }

            if (n_dec == 0 && pf_slot < 0) {
                if (stop_flag_.load(std::memory_order_acquire)) break;
                continue;
            }

            // 3. Execute ONE batched decode step across all decode-ready slots
            if (n_dec > 0) {
                eng_.release_prefill_scratch_now();
                std::string err;
                const int solo_s = (n_dec == 1) ? dec_slots[0] : -1;
                if (solo_s >= 0 && eng_.mtp_loaded() && !eng_.mtp_valid_for_slot(solo_s)) {
                    // Phase 11: dynamic any-slot Solo-MTP handoff (works both solo and while a peer prefills!)
                    eng_.claim_mtp_for_slot(solo_s);
                }
                const bool solo_mtp =
                    (solo_s >= 0 &&
                     (eng_.mtp_valid_for_slot(solo_s) || opts_.lookup_min_match > 0) &&
                     (slots_[(size_t)solo_s].job->sp.temp <= 0.0f || opts_.mtp_sample));
                if (solo_mtp) {
                    auto& sl = slots_[(size_t)solo_s];
                    std::vector<int> step_toks;
                    const uint64_t ma0 = eng_.stats().mtp_accepted;
                    const uint64_t md0 = eng_.stats().mtp_drafted;
                    const auto dec_t0 = std::chrono::steady_clock::now();
                    const bool ok = (sl.job->sp.temp <= 0.0f)
                        ? eng_.step_mtp_greedy_slot(solo_s, sl.cur_tok, opts_.mtp_depth, step_toks, err)
                        : eng_.step_mtp_sample_slot(solo_s, sl.cur_tok, opts_.mtp_depth, sl.job->sp, sl.rng, step_toks, err);
                    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec_t0).count();
                    const auto& st_after = eng_.stats();
                    if (st_after.mtp_accepted >= ma0) sl.mtp_acc += (st_after.mtp_accepted - ma0);
                    if (st_after.mtp_drafted  >= md0) sl.mtp_drf += (st_after.mtp_drafted  - md0);
                    if (!ok) {
                        fail_slot(solo_s, err);
                    } else if (!step_toks.empty()) {
                        std::vector<int> emit_toks;
                        emit_toks.reserve(step_toks.size());
                        for (int tid : step_toks) {
                            emit_toks.push_back(tid);
                            sl.cur_tok = tid;
                            sl.gen_emitted++;
                            if (tid == TekkenTokenizer::ID_EOS || sl.gen_emitted >= sl.job->max_tokens) {
                                sl.slot_done = true;
                                break;
                            }
                        }
                        record_decode_step(0, (int)emit_toks.size(), dec_ms);
                        if (sl.slot_done) {
                            const bool exact_end = (emit_toks.size() == step_toks.size());
                            finish_slot(solo_s, emit_toks.data(), (int)emit_toks.size(), exact_end);
                        } else {
                            {
                                std::lock_guard<std::mutex> jlk(sl.job->mu);
                                for (int tid : emit_toks) sl.job->token_queue.push_back(tid);
                            }
                            sl.job->cv.notify_one();
                        }
                    }
                } else if (n_dec >= 2 && n_dec <= 4 && eng_.batch_spec_enabled() &&
                           [&]() {
                               for (int b = 0; b < n_dec; ++b) {
                                   if (slots_[(size_t)dec_slots[b]].job->sp.temp > 0.0f && !opts_.mtp_sample) return false;
                               }
                               return true;
                           }()) {
                    // Phase 12C: Batched B=2..4 speculative decoding (per-slot Suffix Lookup + batched GPU-only MTP)
                    int in_toks[4] = {};
                    NcSamplingParams sp_arr[4] = {};
                    std::mt19937_64* rng_ptrs[4] = {};
                    std::vector<int> step_toks[4];
                    for (int b = 0; b < n_dec; ++b) {
                        const int s = dec_slots[b];
                        auto& sl = slots_[(size_t)s];
                        sl.had_concurrent_batch = true;
                        if (eng_.mtp_loaded() && !eng_.mtp_valid_for_slot(s)) {
                            eng_.claim_mtp_for_slot(s);
                        }
                        in_toks[b]  = sl.cur_tok;
                        sp_arr[b]   = sl.job->sp;
                        rng_ptrs[b] = &sl.rng;
                    }
                    const uint64_t ma0 = eng_.stats().mtp_accepted;
                    const uint64_t md0 = eng_.stats().mtp_drafted;
                    const auto dec_t0 = std::chrono::steady_clock::now();
                    const bool ok = eng_.step_batch_spec_slots_sample(dec_slots, in_toks, n_dec, opts_.mtp_depth,
                                                                      sp_arr, rng_ptrs, step_toks, err);
                    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec_t0).count();
                    const auto& st_after = eng_.stats();
                    const uint64_t d_ma = (st_after.mtp_accepted >= ma0) ? (st_after.mtp_accepted - ma0) : 0;
                    const uint64_t d_md = (st_after.mtp_drafted  >= md0) ? (st_after.mtp_drafted  - md0) : 0;
                    if (!ok) {
                        for (int b = 0; b < n_dec; ++b) fail_slot(dec_slots[b], err);
                    } else {
                        int total_emitted = 0;
                        for (int b = 0; b < n_dec; ++b) {
                            auto& sl = slots_[(size_t)dec_slots[b]];
                            if (d_md > 0) {
                                sl.mtp_drf += d_md / (uint64_t)n_dec;
                                sl.mtp_acc += (uint64_t)std::max<int>(0, (int)step_toks[b].size() - 1);
                            }
                            if (step_toks[b].empty()) continue;
                            std::vector<int> emit_toks;
                            emit_toks.reserve(step_toks[b].size());
                            for (int tid : step_toks[b]) {
                                emit_toks.push_back(tid);
                                sl.cur_tok = tid;
                                sl.gen_emitted++;
                                if (tid == TekkenTokenizer::ID_EOS || sl.gen_emitted >= sl.job->max_tokens) {
                                    sl.slot_done = true;
                                    break;
                                }
                            }
                            total_emitted += (int)emit_toks.size();
                            if (sl.slot_done) {
                                const bool exact_end = (emit_toks.size() == step_toks[b].size());
                                finish_slot(dec_slots[b], emit_toks.data(), (int)emit_toks.size(), exact_end);
                            } else {
                                {
                                    std::lock_guard<std::mutex> jlk(sl.job->mu);
                                    for (int tid : emit_toks) sl.job->token_queue.push_back(tid);
                                }
                                sl.job->cv.notify_one();
                            }
                        }
                        if (total_emitted > 0) {
                            record_decode_step(n_dec, total_emitted, dec_ms);
                        }
                        (void)d_ma;
                    }
                } else {
                    int in_toks[6] = {};
                    NcSamplingParams sp_arr[6] = {};
                    uint64_t seeds[6] = {};
                    int out_toks[6] = {};
                    for (int b = 0; b < n_dec; ++b) {
                        auto& sl = slots_[(size_t)dec_slots[b]];
                        if (n_dec > 1) sl.had_concurrent_batch = true;
                        in_toks[b] = sl.cur_tok;
                        sp_arr[b] = sl.job->sp;
                        seeds[b] = sl.rng();
                    }
                    const auto dec_t0 = std::chrono::steady_clock::now();
                    const bool ok = eng_.forward_batch_slots_sample(dec_slots, in_toks, n_dec, sp_arr, seeds, out_toks, err);
                    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec_t0).count();
                    if (!ok) {
                        for (int b = 0; b < n_dec; ++b) fail_slot(dec_slots[b], err);
                    } else {
                        record_decode_step(n_dec, n_dec, dec_ms);
                        for (int b = 0; b < n_dec; ++b) {
                            auto& sl = slots_[(size_t)dec_slots[b]];
                            const int tid = out_toks[b];
                            sl.cur_tok = tid;
                            sl.gen_emitted++;
                            if (tid == TekkenTokenizer::ID_EOS || sl.gen_emitted >= sl.job->max_tokens) {
                                sl.slot_done = true;
                            }
                            if (sl.slot_done) {
                                finish_slot(dec_slots[b], &tid, 1);
                            } else {
                                {
                                    std::lock_guard<std::mutex> jlk(sl.job->mu);
                                    sl.job->token_queue.push_back(tid);
                                }
                                sl.job->cv.notify_one();
                            }
                        }
                    }
                }
            }

            // 4. Advance ONE bounded prefill chunk on pf_slot with adaptive cadence pacing!
            // Short follow-ups (<=4K) stay responsive (<=512 tok every 4 decode steps); large prefills (>4K, e.g.
            // multi-agent cold startups or 35K tool reads) use 2048-4096 tok slices every 8-16 decode steps so
            // prefill stays near ~2,000-2,600 tok/s instead of collapsing 10x from tiny borrow/refill slices!
            bool run_pf_now = (pf_slot >= 0 && slots_[(size_t)pf_slot].job &&
                               !slots_[(size_t)pf_slot].job->cancelled.load(std::memory_order_acquire) &&
                               !stop_flag_.load(std::memory_order_acquire));
            if (run_pf_now && n_dec > 0) {
                const auto& psl = slots_[(size_t)pf_slot];
                const int pf_rem = std::max(0, (int)psl.job->prompt_ids.size() - psl.prefill_off);
                const bool urgent = (!psl.prefill_started) || psl.sys_cp_pending || (pf_rem <= 64);
                const int dec_cadence = (pf_rem >= 16384) ? 16 : (pf_rem > 1024 ? 8 : 4);
                if (!urgent && dec_steps_since_pf_ < dec_cadence) {
                    dec_steps_since_pf_++;
                    run_pf_now = false;
                } else {
                    dec_steps_since_pf_ = 0;
                }
            } else if (n_dec == 0) {
                dec_steps_since_pf_ = 0;
            }
            if (run_pf_now) {
                auto& sl = slots_[(size_t)pf_slot];
                auto& job = *sl.job;
                const int n = (int)job.prompt_ids.size();
                std::string err;

                // Multi-turn & tool-result multimodal prefill with LRU image embedding cache + KV prefix reuse
                if (!job.image_urls.empty()) {
                    if (!eng_.has_mmproj()) {
                        fail_slot(pf_slot, "Image inputs require --mmproj");
                        continue;
                    }
                    sl.pp_t0 = std::chrono::steady_clock::now();
                    sl.prefill_started = true;

                    std::vector<std::shared_ptr<const CachedImageEmb>> resolved_imgs;
                    resolved_imgs.reserve(job.image_urls.size());
                    bool img_ok = true;
                    bool was_cancelled = false;
                    for (const auto& u : job.image_urls) {
                        if (job.cancelled.load(std::memory_order_acquire) || stop_flag_.load(std::memory_order_acquire)) {
                            was_cancelled = true;
                            img_ok = false;
                            break;
                        }
                        std::shared_ptr<const CachedImageEmb> entry;
                        if (!get_or_encode_image(u, entry, err)) {
                            img_ok = false;
                            break;
                        }
                        resolved_imgs.push_back(std::move(entry));
                    }

                    struct ImgSpan {
                        int pos_start = 0;
                        int n_tokens = 0;
                        std::shared_ptr<const CachedImageEmb> emb;
                    };
                    std::vector<int> canonical_ids;
                    std::vector<ImgSpan> spans;
                    if (img_ok) {
                        size_t est = job.prompt_ids.size();
                        for (const auto& e : resolved_imgs) est += (size_t)e->n_tokens + 1;
                        canonical_ids.reserve(est);
                        spans.reserve(resolved_imgs.size());
                        size_t img_cursor = 0;
                        for (int id : job.prompt_ids) {
                            if (id == TekkenTokenizer::ID_IMG) {
                                if (img_cursor >= resolved_imgs.size()) {
                                    err = "Internal error: multimodal image placeholder count mismatch";
                                    img_ok = false;
                                    break;
                                }
                                auto& e = resolved_imgs[img_cursor++];
                                const int p0 = (int)canonical_ids.size();
                                spans.push_back(ImgSpan{p0, e->n_tokens, e});
                                for (int k = 0; k < e->n_tokens; ++k) {
                                    const int key = (e->img_id > 0 && k < 4096)
                                        ? (int)(0x40000000u | ((e->img_id & 0x3FFFFu) << 12) | (uint32_t)k)
                                        : -1;
                                    canonical_ids.push_back(key);
                                }
                                canonical_ids.push_back(TekkenTokenizer::ID_IMG_END);
                            } else {
                                canonical_ids.push_back(id);
                            }
                        }
                        if (img_ok && img_cursor != resolved_imgs.size()) {
                            err = "Internal error: unresolved multimodal images";
                            img_ok = false;
                        }
                    }

                    const int total_n = (int)canonical_ids.size();
                    if (img_ok && (total_n <= 0 || total_n >= opts_.max_ctx)) {
                        err = "Prompt + encoded image tokens exceed configured max_ctx";
                        img_ok = false;
                    }

                    int cache_n = 0;
                    if (img_ok) {
                        cache_n = eng_.reuse_prefix_slot(pf_slot, canonical_ids.data(), total_n, err);
                        if (cache_n < 0) {
                            img_ok = false;
                        } else if (num_slots_ > 1) {
                            int src_slot = -1;
                            int mlen = eng_.find_best_slot_prefix_match(canonical_ids.data(), total_n, pf_slot, src_slot);
                            if (mlen > cache_n && mlen >= 32 && src_slot >= 0) {
                                std::string cerr;
                                if (eng_.clone_slot_prefix(pf_slot, src_slot, mlen, cerr)) {
                                    cache_n = mlen;
                                } else {
                                    eng_.invalidate_slot(pf_slot);
                                    cache_n = 0;
                                }
                            }
                        }
                    }

                    if (img_ok) {
                        if (n_dec == 0 && eng_.mtp_loaded() && !eng_.mtp_valid_for_slot(pf_slot)) {
                            eng_.claim_mtp_for_slot(pf_slot);
                        }
                        const int rem_room = opts_.max_ctx - total_n;
                        if (rem_room < 1) {
                            err = "No context room left after multimodal prefill";
                            img_ok = false;
                        } else {
                            job.max_tokens = std::min(job.max_tokens, rem_room);
                            std::lock_guard<std::mutex> jlk(job.mu);
                            job.cache_n = cache_n;
                            job.prompt_tok_count = total_n;
                        }
                    }

                    int first_tok = 0;
                    if (img_ok) {
                        // Compute system & turn checkpoint boundaries on the expanded sequence
                        std::vector<int> cp_splits;
                        int sys_pos = 0;
                        for (int i = cache_n; i < total_n - 1; ++i) {
                            if (canonical_ids[(size_t)i] == TekkenTokenizer::ID_SYS_END) { sys_pos = i + 1; break; }
                        }
                        if (sys_pos > cache_n && sys_pos < total_n) cp_splits.push_back(sys_pos);
                        int turn_pos = 0;
                        const int turn_hi = (total_n >= 64) ? (total_n - 2) : (total_n - 16);
                        for (int i = turn_hi; i > cache_n; --i) {
                            const int tid = canonical_ids[(size_t)i];
                            if (tid == TekkenTokenizer::ID_EOS ||
                                tid == TekkenTokenizer::ID_INST_END ||
                                tid == TekkenTokenizer::ID_TOOL_RESULTS_END) {
                                turn_pos = i + 1;
                                break;
                            }
                        }
                        if (turn_pos > cache_n && turn_pos < total_n &&
                            (cp_splits.empty() || turn_pos > cp_splits.back())) {
                            cp_splits.push_back(turn_pos);
                        }
                        size_t cp_idx = 0;
                        const int pf_step_cap = std::max(eng_.max_chunk() * 4, 4096);
                        auto forward_text_range = [&](int from, int to) -> bool {
                            int pos = from;
                            while (pos < to) {
                                if (job.cancelled.load(std::memory_order_acquire) || stop_flag_.load(std::memory_order_acquire)) {
                                    was_cancelled = true;
                                    return false;
                                }
                                while (cp_idx < cp_splits.size() && cp_splits[cp_idx] <= pos) ++cp_idx;
                                const int next_cp = (cp_idx < cp_splits.size() && cp_splits[cp_idx] <= to) ? cp_splits[cp_idx] : to;
                                const int step_end = std::min(next_cp, pos + pf_step_cap);
                                const auto pf_t0 = std::chrono::steady_clock::now();
                                eng_.set_defer_prefill_release(n_dec == 0);
                                if (!eng_.forward_tokens_slot(pf_slot, canonical_ids.data() + pos, step_end - pos,
                                                              false, nullptr, nullptr, err)) {
                                    eng_.release_prefill_scratch_now();
                                    return false;
                                }
                                record_prefill_slice(step_end - pos,
                                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t0).count());
                                pos = step_end;
                                if (cp_idx < cp_splits.size() && pos == cp_splits[cp_idx]) {
                                    eng_.save_prefix_checkpoint_slot(pf_slot);
                                    ++cp_idx;
                                }
                            }
                            return true;
                        };

                        const int H_dim = eng_.config().dim;
                        int cur = cache_n;
                        for (const auto& sp : spans) {
                            if (!img_ok) break;
                            if (sp.pos_start + sp.n_tokens <= cur) continue;
                            if (cur < sp.pos_start) {
                                img_ok = forward_text_range(cur, sp.pos_start);
                                if (!img_ok) break;
                                cur = sp.pos_start;
                            }
                            if (job.cancelled.load(std::memory_order_acquire) || stop_flag_.load(std::memory_order_acquire)) {
                                was_cancelled = true;
                                img_ok = false;
                                break;
                            }
                            const int skip = cur - sp.pos_start;
                            const int take = sp.n_tokens - skip;
                            const auto pf_t0 = std::chrono::steady_clock::now();
                            eng_.set_defer_prefill_release(n_dec == 0);
                            img_ok = eng_.forward_embeddings_bf16_slot(
                                pf_slot,
                                sp.emb->bf16.data() + (size_t)skip * (size_t)H_dim,
                                take,
                                canonical_ids.data() + cur,
                                false, nullptr, nullptr, err);
                            if (img_ok) {
                                record_prefill_slice(take,
                                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t0).count());
                            }
                            cur += take;
                        }
                        if (img_ok) {
                            if (cur >= total_n) {
                                err = "Multimodal prompt missing trailing text token";
                                img_ok = false;
                            } else {
                                while (cp_idx < cp_splits.size() && cp_splits[cp_idx] <= cur) ++cp_idx;
                                while (cp_idx < cp_splits.size() && cp_splits[cp_idx] < total_n) {
                                    const int cp_end = cp_splits[cp_idx];
                                    img_ok = forward_text_range(cur, cp_end);
                                    if (!img_ok) break;
                                    cur = cp_end;
                                }
                                if (img_ok && total_n - cur > pf_step_cap) {
                                    img_ok = forward_text_range(cur, total_n - 1);
                                    if (img_ok) cur = total_n - 1;
                                }
                                if (img_ok) {
                                    if (job.cancelled.load(std::memory_order_acquire) || stop_flag_.load(std::memory_order_acquire)) {
                                        was_cancelled = true;
                                        img_ok = false;
                                    } else {
                                        const auto pf_t0 = std::chrono::steady_clock::now();
                                        eng_.set_defer_prefill_release(false);
                                        img_ok = eng_.forward_and_sample_slot(
                                            pf_slot, canonical_ids.data() + cur, total_n - cur,
                                            job.sp.temp, job.sp.top_p, job.sp.min_p, job.sp.top_k,
                                            sl.rng(), &first_tok, err);
                                        if (img_ok) {
                                            record_prefill_slice(total_n - cur,
                                                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t0).count());
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (!img_ok) {
                        eng_.release_prefill_scratch_now();
                        if (was_cancelled) cancel_slot(pf_slot);
                        else fail_slot(pf_slot, err);
                        continue;
                    }
                    if (total_n >= 16) eng_.save_prefix_checkpoint_slot(pf_slot);
                    const auto now = std::chrono::steady_clock::now();
                    const auto& st = eng_.stats();
                    sl.stat_lookups_0 = st.total_expert_lookups;
                    sl.stat_hits_0 = st.vram_expert_hits + st.peer_expert_hits;
                    sl.mtp_acc = 0;
                    sl.mtp_drf = 0;
                    sl.prefill_off = n;
                    sl.prefill_done = true;
                    sl.cur_tok = first_tok;
                    sl.gen_emitted = 1;
                    if (first_tok == TekkenTokenizer::ID_EOS || sl.gen_emitted >= job.max_tokens) sl.slot_done = true;
                    if (sl.slot_done) {
                        {
                            std::lock_guard<std::mutex> jlk(job.mu);
                            job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                            job.tg_t0 = now;
                            job.prefill_done = true;
                        }
                        finish_slot(pf_slot, &first_tok, 1);
                    } else {
                        {
                            std::lock_guard<std::mutex> jlk(job.mu);
                            job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                            job.tg_t0 = now;
                            job.prefill_done = true;
                            job.token_queue.push_back(first_tok);
                        }
                        job.cv.notify_one();
                    }
                    continue;
                }

                if (!sl.prefill_started) {
                    sl.pp_t0 = std::chrono::steady_clock::now();
                    int cache_n = eng_.reuse_prefix_slot(pf_slot, job.prompt_ids.data(), n, err);
                    if (cache_n < 0) {
                        fail_slot(pf_slot, err);
                        continue;
                    }
                    // Cross-slot shared prefix cloning whenever another slot holds a strictly longer shared prefix!
                    if (num_slots_ > 1) {
                        int src_slot = -1;
                        int mlen = eng_.find_best_slot_prefix_match(job.prompt_ids.data(), n, pf_slot, src_slot);
                        if (mlen > cache_n && mlen >= 32 && src_slot >= 0) {
                            std::string cerr;
                            if (eng_.clone_slot_prefix(pf_slot, src_slot, mlen, cerr)) {
                                cache_n = mlen;
                            } else {
                                // clone_slot_prefix destructively invalidated pf_slot on mid-copy error; restart clean from 0!
                                eng_.invalidate_slot(pf_slot);
                                cache_n = 0;
                            }
                        }
                    }
                    {
                        std::lock_guard<std::mutex> jlk(job.mu);
                        job.cache_n = cache_n;
                    }
                    // When no peer is actively decoding, claim Solo-MTP on pf_slot before prefill so
                    // run_mtp_batch warms up the last <=4K tokens of this prompt into the MTP KV ring!
                    if (n_dec == 0 && eng_.mtp_loaded() && !eng_.mtp_valid_for_slot(pf_slot)) {
                        eng_.claim_mtp_for_slot(pf_slot);
                    }
                    sl.prefill_off = cache_n;
                    sl.split_points.clear();
                    sl.split_idx = 0;
                    sl.sys_cp_pending = false;
                    sl.sys_cp_pos = 0;
                    // Checkpoint 0: end of tool definitions ([/AVAILABLE_TOOLS]) for cross-subagent prefix sharing
                    // even when per-subagent system prompts diverge later inside [SYSTEM_PROMPT].
                    int tools_end = 0;
                    for (int i = cache_n; i < n - 1; ++i) {
                        if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_AVAIL_TOOLS_END) { tools_end = i + 1; break; }
                    }
                    // Checkpoint 1: end of system prompt ([/SYSTEM_PROMPT]) for instant cross-slot/subagent reuse
                    int sys_pos = 0;
                    for (int i = cache_n; i < n - 1; ++i) {
                        if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_SYS_END) { sys_pos = i + 1; break; }
                    }
                    if (tools_end > cache_n && tools_end < n && tools_end >= 256 &&
                        (sys_pos == 0 || tools_end + 64 < sys_pos)) {
                        sl.split_points.push_back(tools_end);
                    }
                    // Optional chunk-aligned mid-system checkpoint (zero extra chunk splits!) when system prompt is large
                    const int pf_chunk = std::max(1, eng_.max_chunk());
                    const int sys_base = sl.split_points.empty() ? cache_n : sl.split_points.back();
                    if (sys_pos > sys_base + pf_chunk + 256 && sys_pos < n) {
                        const int mid_cp = sys_base + pf_chunk;
                        if (mid_cp < sys_pos - 256) sl.split_points.push_back(mid_cp);
                    }
                    if (sys_pos > cache_n && sys_pos < n &&
                        (sl.split_points.empty() || sys_pos > sl.split_points.back())) {
                        sl.split_points.push_back(sys_pos);
                        sl.sys_cp_pending = true;
                        sl.sys_cp_pos = sys_pos;
                    }
                    // Checkpoint 2: last turn boundary (EOS, [/INST], or [/TOOL_RESULTS]) for multi-turn reuse.
                    // Only split right before trailing tokens when the prompt ends with [THINK][/THINK]
                    // (reasoning_effort="none"); otherwise the post-prefill checkpoint at `n` already sits
                    // right on the turn boundary, avoiding a redundant 1-token tail split + extra 24 MB D2H copy!
                    int turn_pos = 0;
                    const bool ends_empty_think = (n >= 2 && job.prompt_ids.back() == TekkenTokenizer::ID_THINK_END);
                    const int turn_hi = ends_empty_think ? (n - 2) : (n - 16);
                    for (int i = turn_hi; i > cache_n; --i) {
                        const int tid = job.prompt_ids[(size_t)i];
                        if (tid == TekkenTokenizer::ID_EOS ||
                            tid == TekkenTokenizer::ID_INST_END ||
                            tid == TekkenTokenizer::ID_TOOL_RESULTS_END) {
                            turn_pos = i + 1;
                            break;
                        }
                    }
                    if (turn_pos > cache_n && turn_pos < n &&
                        (sl.split_points.empty() || turn_pos > sl.split_points.back())) {
                        sl.split_points.push_back(turn_pos);
                    }
                    sl.prefill_started = true;
                }

                // Phase 11 adaptive prefill slice when n_dec > 0:
                // Avoids the Phase 10 EWMA death spiral that collapsed <=4K tool-result turns to 64-tok slices
                // (28+ arena borrow/refill cycles per turn!). Instead, run <=1024 in one shot, 1025..16383 in
                // 2048-tok slices, and >=16384 in 4096-tok slices.
                const int full_chunk = std::max(1, eng_.max_chunk());
                const int pf_rem_now = std::max(0, n - sl.prefill_off);
                int slice_max = full_chunk;
                if (n_dec > 0) {
                    if (pf_rem_now >= 16384) {
                        slice_max = std::min(full_chunk, 4096);
                    } else if (pf_rem_now > 1024) {
                        slice_max = std::min(full_chunk, 2048);
                    } else {
                        slice_max = std::min(full_chunk, 1024);
                    }
                }
                while (sl.split_idx < sl.split_points.size() && sl.split_points[sl.split_idx] <= sl.prefill_off) {
                    sl.split_idx++;
                }
                const int next_split = (sl.split_idx < sl.split_points.size()) ? sl.split_points[sl.split_idx] : 0;
                const auto chunk_t0 = std::chrono::steady_clock::now();
                if (next_split > sl.prefill_off && next_split < n) {
                    const int take = std::min(next_split - sl.prefill_off, slice_max);
                    // Defer blocking arena expert refill between consecutive solo prefill slices (n_dec == 0)
                    eng_.set_defer_prefill_release(n_dec == 0);
                    if (!eng_.forward_tokens_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, take,
                                                  false, nullptr, nullptr, err)) {
                        fail_slot(pf_slot, err);
                        continue;
                    }
                    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_t0).count();
                    record_prefill_slice(take, dt_s * 1000.0);
                    if (take >= 512 && dt_s > 1e-4) {
                        ewma_pp_tps_ = 0.7 * ewma_pp_tps_ + 0.3 * std::clamp((double)take / dt_s, 200.0, 4000.0);
                    }
                    sl.prefill_off += take;
                    if (sl.prefill_off == next_split) {
                        eng_.save_prefix_checkpoint_slot(pf_slot);
                        if (sl.sys_cp_pending && sl.prefill_off >= sl.sys_cp_pos) sl.sys_cp_pending = false;
                        sl.split_idx++;
                    }
                } else {
                    const int rem = n - sl.prefill_off;
                    if (rem > slice_max) {
                        eng_.set_defer_prefill_release(n_dec == 0);
                        if (!eng_.forward_tokens_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, slice_max,
                                                      false, nullptr, nullptr, err)) {
                            fail_slot(pf_slot, err);
                            continue;
                        }
                        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_t0).count();
                        record_prefill_slice(slice_max, dt_s * 1000.0);
                        if (slice_max >= 512 && dt_s > 1e-4) {
                            ewma_pp_tps_ = 0.7 * ewma_pp_tps_ + 0.3 * std::clamp((double)slice_max / dt_s, 200.0, 4000.0);
                        }
                        sl.prefill_off += slice_max;
                    } else {
                        int first_tok = 0;
                        eng_.set_defer_prefill_release(false);
                        if (!eng_.forward_and_sample_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, rem,
                                                          job.sp.temp, job.sp.top_p, job.sp.min_p, job.sp.top_k,
                                                          sl.rng(), &first_tok, err)) {
                            fail_slot(pf_slot, err);
                            continue;
                        }
                        const auto now = std::chrono::steady_clock::now();
                        record_prefill_slice(rem, std::chrono::duration<double, std::milli>(now - chunk_t0).count());
                        if (n >= 16) eng_.save_prefix_checkpoint_slot(pf_slot);
                        const auto& st = eng_.stats();
                        sl.stat_lookups_0 = st.total_expert_lookups;
                        sl.stat_hits_0 = st.vram_expert_hits + st.peer_expert_hits;
                        sl.mtp_acc = 0;
                        sl.mtp_drf = 0;
                        sl.prefill_off = n;
                        sl.prefill_done = true;
                        sl.cur_tok = first_tok;
                        sl.gen_emitted = 1;
                        if (first_tok == TekkenTokenizer::ID_EOS || sl.gen_emitted >= job.max_tokens) sl.slot_done = true;
                        if (sl.slot_done) {
                            {
                                std::lock_guard<std::mutex> jlk(job.mu);
                                job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                                job.tg_t0 = now;
                                job.prefill_done = true;
                            }
                            finish_slot(pf_slot, &first_tok, 1);
                        } else {
                            {
                                std::lock_guard<std::mutex> jlk(job.mu);
                                job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                                job.tg_t0 = now;
                                job.prefill_done = true;
                                job.token_queue.push_back(first_tok);
                            }
                            job.cv.notify_one();
                        }
                    }
                }
            }
        }
        // Fail any remaining jobs on shutdown
        for (int s = 0; s < num_slots_; ++s) {
            if (slots_[(size_t)s].job) fail_slot(s, "server shutting down");
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& j : pending_) {
            std::lock_guard<std::mutex> jlk(j->mu);
            j->failed = true;
            j->error_msg = "server shutting down";
            j->finished = true;
            j->cv.notify_all();
        }
        pending_.clear();
    }

    struct CachedImageEmb {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        std::string url;
        uint32_t img_id = 0;
        int n_tokens = 0;
        std::vector<uint16_t> bf16;
        uint64_t last_use = 0;
    };

    struct StableImgKey {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t len = 0;
        bool operator==(const StableImgKey& o) const noexcept { return h1 == o.h1 && h2 == o.h2 && len == o.len; }
    };

    static void hash_url_128(const std::string& s, uint64_t& h1, uint64_t& h2) noexcept {
        uint64_t a = 14695981039346656037ULL;
        uint64_t b = 0x9E3779B185EBCA87ULL ^ (uint64_t)s.size();
        for (unsigned char c : s) {
            a ^= (uint64_t)c;
            a *= 1099511628211ULL;
            b = ((b << 7) | (b >> 57)) ^ ((uint64_t)c * 0xBF58476D1CE4E5B9ULL);
        }
        h1 = a;
        h2 = b ^ (b >> 31);
    }

    uint32_t stable_img_id_for(uint64_t h1, uint64_t h2, size_t len) {
        const StableImgKey key{h1, h2, len};
        for (const auto& kv : stable_img_ids_) {
            if (kv.first == key) return kv.second;
        }
        const uint32_t id = (next_img_id_ <= 0x3FFFFu) ? next_img_id_++ : 0u;
        if (id > 0 && stable_img_ids_.size() < 4096) {
            stable_img_ids_.push_back({key, id});
        }
        return id;
    }

    bool get_or_encode_image(const std::string& url, std::shared_ptr<const CachedImageEmb>& out, std::string& err) {
        uint64_t h1 = 0, h2 = 0;
        hash_url_128(url, h1, h2);
        for (auto& e : img_cache_) {
            if (e->h1 == h1 && e->h2 == h2 && e->url == url) {
                e->last_use = ++img_cache_clock_;
                out = e;
                return true;
            }
        }
        std::vector<uint16_t> bf16;
        int n_toks = 0;
        if (!eng_.encode_image_url(url, bf16, n_toks, err)) return false;

        auto entry = std::make_shared<CachedImageEmb>();
        entry->h1 = h1;
        entry->h2 = h2;
        entry->url = url;
        entry->img_id = stable_img_id_for(h1, h2, url.size());
        entry->n_tokens = n_toks;
        entry->bf16 = std::move(bf16);
        entry->last_use = ++img_cache_clock_;

        // Hold up to 256 images / 2 GiB in host RAM (0 VRAM) to prevent LRU thrashing in long multi-screenshot sessions.
        constexpr size_t kMaxCachedImages = 256;
        constexpr size_t kMaxCachedImgBytes = 2048ULL << 20;
        const size_t entry_bytes = entry->bf16.size() * sizeof(uint16_t) + entry->url.size();
        if (entry_bytes <= kMaxCachedImgBytes) {
            auto total_bytes = [&]() {
                size_t sum = 0;
                for (const auto& e : img_cache_) sum += e->bf16.size() * sizeof(uint16_t) + e->url.size();
                return sum;
            };
            while (!img_cache_.empty() &&
                   (img_cache_.size() >= kMaxCachedImages || total_bytes() + entry_bytes > kMaxCachedImgBytes)) {
                auto victim = std::min_element(img_cache_.begin(), img_cache_.end(),
                    [](const auto& a, const auto& b) { return a->last_use < b->last_use; });
                img_cache_.erase(victim);
            }
            img_cache_.push_back(entry);
        }
        out = std::move(entry);
        return true;
    }

    NcEngine& eng_;
    const NcEngineOpts& opts_;
    int num_slots_ = 1;
    std::vector<SlotState> slots_;
    std::vector<uint64_t> slot_lru_ts_;
    uint64_t lru_clock_ = 0;
    std::vector<std::shared_ptr<CachedImageEmb>> img_cache_;
    std::vector<std::pair<StableImgKey, uint32_t>> stable_img_ids_;
    uint64_t img_cache_clock_ = 0;
    uint32_t next_img_id_ = 1;
    double ewma_pp_tps_ = 1200.0;
    int dec_steps_since_pf_ = 0;
    uint64_t completed_jobs_ = 0;
    mutable std::mutex telem_mu_;
    StepTelemetry telem_{};
    bool telem_dirty_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<HttpGenJob>> pending_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<int> slots_busy_{0};
    std::atomic<int> queue_depth_{0};
    std::thread worker_;
};

static std::atomic<bool> g_nc_http_stop_requested{false};
static inline void nc_http_signal_handler(int) {
    g_nc_http_stop_requested.store(true, std::memory_order_release);
}
#ifdef _WIN32
static BOOL WINAPI nc_win_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_nc_http_stop_requested.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}
#endif

} // namespace http_detail

inline bool nc_http_should_reuse_prefix(bool has_images) {
    // Pictures are not represented in prompt_ids, so reusing a cached text prefix would skip them (#11017).
    return !has_images;
}

inline bool nc_http_should_split_prefix(bool has_images, int split_pos, int cache_n, int prompt_len) {
    // Requests with images must enter the image encoding branch rather than the text-only prefix-checkpoint branch,
    // even when reasoning_effort=none appends [THINK][/THINK] after [/INST] (#11017).
    return !has_images && split_pos > cache_n && split_pos < prompt_len;
}

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn) {
    using namespace http_detail;
    (void)sample_fn;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
#ifdef _WIN32
    // Prevent another process on Windows from hijacking the listening port via SO_REUSEADDR.
    ::setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    const std::string bind_ip = (scfg.host == "localhost") ? "127.0.0.1" : scfg.host;
    if (bind_ip == "0.0.0.0" || bind_ip.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    const bool bind_loopback = is_loopback_host(scfg.host);
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible continuous-batching HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] model=%s gpus=%d slots=%d peer=%d mtp=%d (depth=%d) max_ctx=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, eng.num_slots(), opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    auto sched = std::make_shared<HttpContinuousScheduler>(eng, opts);
    std::atomic<uint64_t> req_counter{0};
    std::atomic<int> active_conns{0};
    constexpr int kMaxConns = 64;

    // Owned connection tracker: tracks live client sockets so shutdown immediately unblocks
    // any recv()/send() via shutdown(SD_BOTH/SHUT_RDWR) and joins EVERY worker thread before exit!
    std::mutex conn_mu;
    bool shutting_down = false;
    std::vector<nc_sock_t> open_socks;
    struct WorkerEntry {
        std::shared_ptr<std::atomic<bool>> done;
        std::thread th;
    };
    std::vector<WorkerEntry> workers;

    auto register_sock = [&](nc_sock_t s) {
        std::lock_guard<std::mutex> lk(conn_mu);
        open_socks.push_back(s);
        if (shutting_down) nc_shutdown_sock(s);
    };
    auto unregister_sock = [&](nc_sock_t s) {
        std::lock_guard<std::mutex> lk(conn_mu);
        auto it = std::find(open_socks.begin(), open_socks.end(), s);
        if (it != open_socks.end()) open_socks.erase(it);
    };
    auto reap_finished_workers = [&]() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(conn_mu);
            for (auto it = workers.begin(); it != workers.end(); ) {
                if (it->done->load(std::memory_order_acquire)) {
                    if (it->th.joinable()) to_join.push_back(std::move(it->th));
                    it = workers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& t : to_join) t.join();
    };

    auto handle_connection = [&](nc_sock_t cli) {
        struct ConnGuard {
            std::atomic<int>& cnt;
            nc_sock_t sock;
            std::function<void(nc_sock_t)> unreg;
            ~ConnGuard() {
                unreg(sock);
                nc_close_sock(sock);
                cnt.fetch_sub(1, std::memory_order_acq_rel);
            }
        } guard{active_conns, cli, unregister_sock};

        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        int req_err_status = 0;
        if (!read_http_request(cli, req, &req_err_status, &g_nc_http_stop_requested)) {
            if (req_err_status == 400) {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Malformed HTTP framing or body\",\"type\":\"invalid_request_error\"}}");
            } else if (req_err_status == 413) {
                send_json_response(cli, 413, "Payload Too Large",
                                   "{\"error\":{\"message\":\"Request body exceeds 64 MiB limit\",\"type\":\"invalid_request_error\"}}");
            }
            return;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        std::string req_host;
        if (auto hit = req.headers.find("host"); hit != req.headers.end()) req_host = hit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        // Enforce loopback Origin and Host validation to block cross-origin simple POSTs and DNS rebinding!
        if (bind_loopback) {
            if (!req_host.empty() && !is_loopback_host(req_host)) {
                send_json_response(cli, 403, "Forbidden",
                                   "{\"error\":{\"message\":\"Forbidden Host header for loopback server\",\"type\":\"invalid_request_error\"}}",
                                   cors_hdrs);
                return;
            }
            if (!req_origin.empty() && !is_loopback_origin(req_origin)) {
                send_json_response(cli, 403, "Forbidden",
                                   "{\"error\":{\"message\":\"Forbidden cross-origin request\",\"type\":\"invalid_request_error\"}}",
                                   cors_hdrs);
                return;
            }
        }

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            const auto telem = sched->telemetry_snapshot();
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"total_slots\":" << sched->total_slots()
                << ",\"slots_processing\":" << sched->slots_processing()
                << ",\"slots_idle\":" << sched->slots_idle()
                << ",\"queue_depth\":" << sched->queue_depth()
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter.load(std::memory_order_relaxed)
                << std::fixed << std::setprecision(1)
                << ",\"decode_buckets\":{";
            const char* bnames[7] = {"b1_mtp", "b1_base", "b2", "b3", "b4", "b5", "b6"};
            const int bstreams[7] = {1, 1, 2, 3, 4, 5, 6};
            const int max_b = std::min(6, std::max(1, sched->total_slots()));
            for (int bi = 0; bi <= max_b; ++bi) {
                const auto& bk = telem.dec[bi];
                const double agg = (bk.wall_ms > 0.0) ? (1000.0 * (double)bk.tokens / bk.wall_ms) : 0.0;
                const double per = agg / (double)bstreams[bi];
                if (bi > 0) oss << ",";
                oss << "\"" << bnames[bi] << "\":{\"steps\":" << bk.steps
                    << ",\"tokens\":" << bk.tokens
                    << ",\"wall_ms\":" << bk.wall_ms
                    << ",\"agg_tok_s\":" << agg
                    << ",\"per_stream_tok_s\":" << per << "}";
            }
            const double pf_tps = (telem.pf_wall_ms > 0.0) ? (1000.0 * (double)telem.pf_tokens / telem.pf_wall_ms) : 0.0;
            oss << "},\"prefill_gpu\":{\"slices\":" << telem.pf_slices
                << ",\"tokens\":" << telem.pf_tokens
                << ",\"wall_ms\":" << telem.pf_wall_ms
                << ",\"tok_s\":" << pf_tps << "}}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":" << sched->total_slots()
                << ",\"slots_processing\":" << sched->slots_processing()
                << ",\"slots_idle\":" << sched->slots_idle()
                << ",\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            return;
        }

        const bool is_chat = (req.path == "/v1/chat/completions" || req.path == "/chat/completions");
        const bool is_text = (req.path == "/v1/completions" || req.path == "/completions");
        if (req.method != "POST" || (!is_chat && !is_text)) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            return;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        const bool json_ok = parser.parse_value(jreq);
        parser.skip_ws();
        if (!json_ok || jreq.type != JVal::Obj || parser.pos != req.body.size()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            return;
        }

        auto job = std::make_shared<HttpGenJob>();
        job->is_text_completion = is_text;
        job->stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;

        int max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) max_tokens = mt->as_int(max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) max_tokens = mt2->as_int(max_tokens);
        if (max_tokens < 1) max_tokens = 1;

        job->sp.temp  = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        job->sp.top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        job->sp.min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        job->sp.top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        const auto* jseed = jreq.get("seed");
        job->seed = (jseed && jseed->type == JVal::Num)
            ? (uint64_t)std::llround(jseed->as_num(0.0))
            : (scfg.has_default_seed ? scfg.default_seed : nc_random_seed());

        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) job->stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) job->stop_seqs.push_back(it.s);
                }
            }
        }

        if (is_chat) {
            const JVal* jmsgs = jreq.get("messages");
            if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                return;
            }
            std::vector<TekkenTokenizer::ChatMessage> msgs;
            msgs.reserve(jmsgs->arr.size());
            for (size_t mi = 0; mi < jmsgs->arr.size(); ++mi) {
                const auto& jm = jmsgs->arr[mi];
                if (jm.type != JVal::Obj) continue;
                TekkenTokenizer::ChatMessage m;
                if (const auto* r = jm.get("role")) m.role = r->as_str("user");
                if (const auto* c = jm.get("content")) extract_message_content(*c, m.parts, m.content);
                if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
                if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                    for (const auto& jtc : tcs->arr) {
                        if (jtc.type != JVal::Obj) continue;
                        const JVal* jfn = jtc.get("function");
                        const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                        TekkenTokenizer::ToolCall tc;
                        if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                        if (const auto* ar = src->get("arguments")) {
                            tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                        }
                        if (tc.arguments.empty()) tc.arguments = "{}";
                        if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                    }
                }
                msgs.push_back(std::move(m));
            }
            std::string tools_json;
            const JVal* jtc_choice = jreq.get("tool_choice");
            const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
            if (!tools_disabled) {
                if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                    tools_json = jtools->dump();
                }
            }
            std::string reasoning_effort = scfg.default_reasoning_effort;
            if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
            if (const auto* ctk = jreq.get("chat_template_kwargs")) {
                if (const auto* et = ctk->get("enable_thinking")) {
                    if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
                }
                if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
            }
            job->prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json, &job->image_urls);
            if (!job->image_urls.empty() && !eng.has_mmproj()) {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Image inputs require --mmproj to be loaded\",\"type\":\"invalid_request_error\"}}",
                                   cors_hdrs);
                return;
            }
        } else {
            const JVal* jp = jreq.get("prompt");
            if (!jp || jp->type != JVal::Str) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing prompt string\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                return;
            }
            job->prompt_ids.push_back(TekkenTokenizer::ID_BOS);
            auto enc = tok.encode_plain(jp->s);
            job->prompt_ids.insert(job->prompt_ids.end(), enc.begin(), enc.end());
        }

        if ((int)job->prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            return;
        }
        int room = opts.max_ctx - (int)job->prompt_ids.size();
        job->max_tokens = std::min(max_tokens, room);

        const uint64_t my_req_id = req_counter.fetch_add(1, std::memory_order_acq_rel) + 1;
        job->req_id = my_req_id;
        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string comp_id = (is_text ? "cmpl-nc-" : "chatcmpl-nc-") +
                                    std::to_string(created_ts) + "-" + std::to_string(my_req_id);

        if (!sched->enqueue(job)) {
            send_json_response(cli, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"Server is shutting down\",\"type\":\"server_error\"}}",
                               cors_hdrs);
            return;
        }

        bool client_alive = true;
        bool sse_headers_sent = false;
        bool sse_started = false;
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name;
        std::string cur_call_args;
        struct OutToolCall { std::string id, name, arguments; };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;
        auto last_keepalive = std::chrono::steady_clock::now();

        auto ensure_sse_headers = [&]() -> bool {
            if (!job->stream || sse_headers_sent) return true;
            sse_headers_sent = true;
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n"
                ": keep-alive\n\n";
            last_keepalive = std::chrono::steady_clock::now();
            return send_str(cli, sse_hdr);
        };

        auto ensure_sse_started = [&]() -> bool {
            if (!job->stream || sse_started) return true;
            if (!ensure_sse_headers()) return false;
            sse_started = true;
            if (!is_text) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                if (!send_str(cli, c0.str())) return false;
            }
            return true;
        };

        // Immediately send SSE 200 OK headers + initial keep-alive comment so HTTP clients (OpenCode/Bun/undici)
        // never hit headersTimeout while waiting on long 512K prefills or multi-image encoding!
        if (job->stream) {
            if (!ensure_sse_headers()) {
                client_alive = false;
                job->cancelled.store(true, std::memory_order_release);
                sched->wake();
            }
        }

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) { cur_call_args.clear(); return true; }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(my_req_id) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!job->stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!job->stream) return true;
            std::ostringstream ev;
            if (is_text) {
                ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece)
                   << "\",\"finish_reason\":null}]}\n\n";
            } else {
                ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\""
                   << (is_reasoning ? "reasoning_content" : "content") << "\":\""
                   << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            }
            return send_str(cli, ev.str());
        };

        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (job->stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : job->stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) earliest = p;
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : job->stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) { hold = k; break; }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) --emit_len;
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (!is_text && tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    std::string clean_p = sanitize_utf8_final(utf8_pending);
                    utf8_pending.clear();
                    bool ok_p = in_think ? emit_piece(clean_p, true) : feed_visible_piece(clean_p);
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    std::string clean_p = sanitize_utf8_final(utf8_pending);
                    utf8_pending.clear();
                    if (!emit_piece(clean_p, in_think)) { client_alive = false; return false; }
                }
                in_think = false;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && !in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    std::string clean_p = sanitize_utf8_final(utf8_pending);
                    utf8_pending.clear();
                    if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += clean_p;
                    else if (!feed_visible_piece(clean_p)) return false;
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && !in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) { cur_call_name += sanitize_utf8_final(utf8_pending); utf8_pending.clear(); }
                in_tool_args = true;
                return gen_cnt < job->max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < job->max_tokens;
        };

        // Drain token stream from the continuous-batching GPU scheduler with active disconnect polling
        bool keep_going = true;
        bool job_failed = false;
        std::string job_err;
        while (keep_going && client_alive) {
            std::vector<int> batch_toks;
            bool is_done = false;
            {
                std::unique_lock<std::mutex> jlk(job->mu);
                job->cv.wait_for(jlk, std::chrono::milliseconds(50),
                                 [&]() { return !job->token_queue.empty() || job->finished || job->failed; });
                while (!job->token_queue.empty()) {
                    batch_toks.push_back(job->token_queue.front());
                    job->token_queue.pop_front();
                }
                is_done = job->finished;
                job_failed = job->failed;
                if (job_failed) job_err = job->error_msg;
            }
            if (g_nc_http_stop_requested.load(std::memory_order_acquire)) {
                client_alive = false;
                job->cancelled.store(true, std::memory_order_release);
                sched->wake();
                break;
            }
            if (!is_done && !job_failed && (batch_toks.empty() || !job->stream)) {
                // Probe peer socket so disconnects while queued, prefilling, or non-streaming release GPU slots immediately.
                if (is_socket_disconnected(cli)) {
                    client_alive = false;
                    job->cancelled.store(true, std::memory_order_release);
                    sched->wake();
                    break;
                }
                if (batch_toks.empty()) {
                    if (job->stream && sse_headers_sent) {
                        const auto now_ka = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double>(now_ka - last_keepalive).count() >= 5.0) {
                            last_keepalive = now_ka;
                            if (!send_str(cli, ": keep-alive\n\n")) {
                                client_alive = false;
                                job->cancelled.store(true, std::memory_order_release);
                                sched->wake();
                                break;
                            }
                        }
                    }
                    continue;
                }
            }
            if (!batch_toks.empty() && job->stream && !sse_started) {
                if (!ensure_sse_started()) {
                    client_alive = false;
                    job->cancelled.store(true, std::memory_order_release);
                    sched->wake();
                    break;
                }
            }
            for (int tid : batch_toks) {
                if (!consume_token(tid)) {
                    keep_going = false;
                    job->cancelled.store(true, std::memory_order_release);
                    sched->wake();
                    break;
                }
            }
            if (job_failed || is_done) break;
        }

        if (job_failed) {
            if (!sse_headers_sent) {
                send_json_response(cli, 500, "Internal Server Error",
                                   "{\"error\":{\"message\":\"" + json_escape(job_err) + "\",\"type\":\"server_error\"}}",
                                   cors_hdrs);
            } else if (client_alive) {
                std::string sse_err =
                    "data: {\"error\":{\"message\":\"" + json_escape(job_err) +
                    "\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
                send_str(cli, sse_err);
            }
            return;
        }

        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                std::string clean_tail = sanitize_utf8_final(utf8_pending);
                utf8_pending.clear();
                if (!clean_tail.empty()) {
                    if (in_think) emit_piece(clean_tail, true);
                    else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += clean_tail;
                    else feed_visible_piece(clean_tail);
                }
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) flush_stop_pending();
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        // Snapshot final telemetry
        double pp_ms = 0.0, tg_ms = 0.0, hit_pct = 0.0, mtp_pct = 0.0;
        bool hit_shared = false;
        int cache_n = 0, assigned_slot = -1, pp_total_n = (int)job->prompt_ids.size();
        {
            std::lock_guard<std::mutex> jlk(job->mu);
            pp_ms = job->pp_ms;
            tg_ms = (job->tg_ms > 0.0) ? job->tg_ms
                  : (job->prefill_done ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->tg_t0).count() : 0.0);
            hit_pct = job->hit_pct;
            mtp_pct = job->mtp_pct;
            hit_shared = job->hit_rate_shared;
            cache_n = job->cache_n;
            if (job->prompt_tok_count > 0) pp_total_n = job->prompt_tok_count;
            assigned_slot = job->assigned_slot;
        }
        const int pp_n = std::max(0, pp_total_n - cache_n);
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (pp_ms > 0.01 && pp_n > 0) ? (1000.0 * (double)pp_n / pp_ms) : 0.0;
        const double tg_tps = (tg_ms > 0.01 && pred_n > 0) ? (1000.0 * (double)pred_n / tg_ms) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"slot\":" << assigned_slot
             << ",\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"hit_rate_shared\":" << (hit_shared ? "true" : "false")
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        if (job->stream) {
            if (client_alive && sse_headers_sent) {
                if (!sse_started) ensure_sse_started();
                std::ostringstream fin;
                if (is_text) {
                    fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                        << created_ts << ",\"model\":\"" << json_escape(model_id)
                        << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << finish_reason << "\"}],"
                        << tail.str() << "}\n\ndata: [DONE]\n\n";
                } else {
                    fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        << created_ts << ",\"model\":\"" << json_escape(model_id)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                        << tail.str() << "}\n\ndata: [DONE]\n\n";
                }
                send_str(cli, fin.str());
            }
        } else if (client_alive) {
            std::ostringstream body;
            if (is_text) {
                body << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                     << created_ts << ",\"model\":\"" << json_escape(model_id)
                     << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(content_acc)
                     << "\",\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            } else {
                body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                     << created_ts << ",\"model\":\"" << json_escape(model_id)
                     << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
                if (content_acc.empty() && !tool_calls_acc.empty()) {
                    body << "null";
                } else {
                    body << "\"" << json_escape(content_acc) << "\"";
                }
                if (!reasoning_acc.empty()) {
                    body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
                }
                if (!tool_calls_acc.empty()) {
                    body << ",\"tool_calls\":[";
                    for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                        if (i > 0) body << ',';
                        body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                             << "\",\"type\":\"function\",\"function\":{\"name\":\""
                             << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                             << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                    }
                    body << "]";
                }
                body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            }
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        std::fprintf(stderr,
            "[nc-http] #%llu slot=%d %s pp=%d(cache=%d %.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% finish=%s\n",
            (unsigned long long)my_req_id, assigned_slot, job->stream ? "SSE" : "JSON",
            pp_n, cache_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
    };

    g_nc_http_stop_requested.store(false, std::memory_order_release);
    std::signal(SIGINT, nc_http_signal_handler);
    std::signal(SIGTERM, nc_http_signal_handler);
#ifdef _WIN32
    std::signal(SIGBREAK, nc_http_signal_handler);
    ::SetConsoleCtrlHandler(nc_win_ctrl_handler, TRUE);
#endif

    while (!g_nc_http_stop_requested.load(std::memory_order_acquire)) {
        reap_finished_workers();
#ifdef _WIN32
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 200000}; // 200 ms poll for clean Ctrl+C / SIGTERM shutdown
        int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0 || !FD_ISSET(srv, &rfds)) continue;
#else
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        int sel = ::poll(&pfd, 1, 200);
        if (sel <= 0 || !(pfd.revents & POLLIN)) continue;
#endif

        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        if (active_conns.fetch_add(1, std::memory_order_acq_rel) >= kMaxConns) {
            active_conns.fetch_sub(1, std::memory_order_acq_rel);
            send_json_response(cli, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"Too many concurrent connections\",\"type\":\"server_error\"}}");
            nc_close_sock(cli);
            continue;
        }
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        register_sock(cli); // register synchronously BEFORE spawning thread so shutdown never misses cli!
        std::thread th([&handle_connection, cli, done_flag]() {
            try {
                handle_connection(cli);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[nc-http] connection exception: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "[nc-http] connection unknown exception\n");
            }
            done_flag->store(true, std::memory_order_release);
        });
        std::lock_guard<std::mutex> lk(conn_mu);
        workers.push_back(WorkerEntry{done_flag, std::move(th)});
    }

    // Prompt, lifetime-safe shutdown:
    // 1) Stop accepting new connections, 2) stop scheduler (waking active/queued jobs),
    // 3) shutdown() all live client sockets to immediately interrupt blocking recv()/send(),
    // 4) unconditionally join EVERY owned connection thread before destroying stack locals or WSACleanup()!
    nc_close_sock(srv);
    sched->stop();
    {
        std::lock_guard<std::mutex> lk(conn_mu);
        shutting_down = true;
        for (nc_sock_t s : open_socks) nc_shutdown_sock(s);
    }
    for (auto& w : workers) {
        if (w.th.joinable()) w.th.join();
    }
    workers.clear();
    {
        const auto& st = eng.stats();
        const double mean_cands = st.sample_filter_calls > 0
            ? (double)st.sample_filter_cands_sum / (double)st.sample_filter_calls : 0.0;
        std::fprintf(stderr,
            "[nc-http] shutdown clean | requests=%llu | gpu_filter calls=%llu overflows=%llu full_fallbacks=%llu mean_cands=%.1f\n",
            (unsigned long long)req_counter.load(std::memory_order_relaxed),
            (unsigned long long)st.sample_filter_calls,
            (unsigned long long)st.sample_filter_overflows,
            (unsigned long long)st.sample_full_vocab_fallbacks,
            mean_cands);
        std::fflush(stderr);
    }
#ifdef _WIN32
    ::SetConsoleCtrlHandler(nc_win_ctrl_handler, FALSE);
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
