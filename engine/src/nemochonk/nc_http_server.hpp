// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_tekken.hpp"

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
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <sys/select.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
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
                    default: out.push_back(e); break;
                }
            } else {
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
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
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

// Hold back any incomplete trailing UTF-8 multibyte sequence in `pending` across token boundaries.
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
    return ready;
}

// Sanitize any invalid or truncated UTF-8 bytes at end-of-stream by replacing them with U+FFFD.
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

// Non-blocking peer disconnect probe (works during queued, prefill, and non-streaming waits!).
static inline bool is_socket_disconnected(nc_sock_t fd) {
    fd_set rfds, efds;
    FD_ZERO(&rfds);
    FD_ZERO(&efds);
    FD_SET(fd, &rfds);
    FD_SET(fd, &efds);
    timeval tv{0, 0};
#ifdef _WIN32
    int sel = ::select(0, &rfds, nullptr, &efds, &tv);
#else
    int sel = ::select(fd + 1, &rfds, nullptr, &efds, &tv);
#endif
    if (sel < 0) return true;
    if (sel == 0) return false;
    if (FD_ISSET(fd, &efds)) return true;
    if (FD_ISSET(fd, &rfds)) {
        char probe = 0;
#ifdef _WIN32
        int rc = ::recv(fd, &probe, 1, MSG_PEEK);
        if (rc == 0) return true;
        if (rc < 0) {
            int we = WSAGetLastError();
            return (we != WSAEWOULDBLOCK && we != WSAEINTR);
        }
#else
        ssize_t rc = ::recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
        if (rc == 0) return true;
        if (rc < 0) {
            return (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR);
        }
#endif
    }
    return false;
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

static inline bool is_loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.empty() || host == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, host.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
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
        if (origin.size() >= n && origin.compare(0, n, pref) == 0) {
            if (origin.size() == n) return true;
            const char next = origin[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= origin.size()) return false;
                while (i < origin.size() && origin[i] >= '0' && origin[i] <= '9') ++i;
                return i == origin.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    (void)bind_loopback;
    // Reflect only validated loopback / local desktop-app origins; never emit wildcard '*' so arbitrary remote
    // web pages opened in the user's browser cannot invoke the local inference server cross-origin.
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

enum class ChunkedStatus { Incomplete, Complete, Error };

static inline ChunkedStatus decode_chunked_body_checked(const std::string& raw, std::string& out) {
    out.clear();
    size_t p = 0;
    constexpr size_t kMaxBody = 64ULL * 1024ULL * 1024ULL;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) return ChunkedStatus::Incomplete;
        std::string hex = raw.substr(p, crlf - p);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        // Trim optional whitespace around chunk-size hex
        size_t b0 = hex.find_first_not_of(" \t");
        if (b0 == std::string::npos) return ChunkedStatus::Error;
        size_t b1 = hex.find_last_not_of(" \t");
        hex = hex.substr(b0, b1 - b0 + 1);
        if (hex.empty() || hex.size() > 16) return ChunkedStatus::Error;
        size_t sz = 0;
        for (char ch : hex) {
            size_t d = 0;
            if (ch >= '0' && ch <= '9') d = (size_t)(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = (size_t)(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') d = (size_t)(ch - 'A' + 10);
            else return ChunkedStatus::Error;
            if (sz > (kMaxBody >> 4)) return ChunkedStatus::Error;
            sz = (sz << 4) | d;
        }
        p = crlf + 2;
        if (sz == 0) {
            // Require terminating CRLF (empty trailer) or trailer section ending in CRLFCRLF
            if (p + 2 <= raw.size() && raw[p] == '\r' && raw[p + 1] == '\n') return ChunkedStatus::Complete;
            size_t tend = raw.find("\r\n\r\n", p);
            if (tend != std::string::npos) return ChunkedStatus::Complete;
            return ChunkedStatus::Incomplete;
        }
        if (out.size() + sz > kMaxBody) return ChunkedStatus::Error;
        if (raw.size() - p < sz + 2) return ChunkedStatus::Incomplete;
        if (raw[p + sz] != '\r' || raw[p + sz + 1] != '\n') return ChunkedStatus::Error;
        out.append(raw, p, sz);
        p += sz + 2;
    }
    return ChunkedStatus::Incomplete;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out) {
    return decode_chunked_body_checked(raw, out) == ChunkedStatus::Complete;
}

static inline bool read_http_request(nc_sock_t fd, HttpRequest& req, int* err_status = nullptr) {
    if (err_status) *err_status = 0;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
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
        for (;;) {
            ChunkedStatus st = decode_chunked_body_checked(rest, req.body);
            if (st == ChunkedStatus::Complete) return true;
            if (st == ChunkedStatus::Error) { if (err_status) *err_status = 400; return false; }
#ifdef _WIN32
            int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
            if (n <= 0) return false;
            rest.append(tmp, (size_t)n);
            if (rest.size() > 64 * 1024 * 1024) { if (err_status) *err_status = 413; return false; }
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
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        rest.append(tmp, (size_t)n);
        if (rest.size() > 64 * 1024 * 1024) return false;
    }
    if (rest.size() > content_len) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline std::string extract_message_text(const JVal& content_val, std::vector<std::string>* out_image_urls = nullptr) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if (tp.empty() || tp == "text" || tp == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
                const auto* iu = part.get("image_url");
                if (iu && iu->type == JVal::Obj) {
                    if (const auto* u = iu->get("url"); u && u->type == JVal::Str && !u->s.empty()) {
                        out_image_urls->push_back(u->s);
                    }
                } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
                    out_image_urls->push_back(iu->s);
                }
            }
        }
        return out;
    }
    return {};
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

    void enqueue(const std::shared_ptr<HttpGenJob>& job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.push_back(job);
            queue_depth_.store((int)pending_.size(), std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    void wake() { cv_.notify_one(); }

    int total_slots() const { return num_slots_; }
    int slots_processing() const { return slots_busy_.load(std::memory_order_relaxed); }
    int slots_idle() const { return std::max(0, num_slots_ - slots_processing()); }
    int queue_depth() const { return queue_depth_.load(std::memory_order_relaxed); }

private:
    struct SlotState {
        std::shared_ptr<HttpGenJob> job;
        bool prefill_started = false;
        bool prefill_done = false;
        bool slot_done = false;
        bool sys_cp_pending = false;
        bool had_concurrent_batch = false;
        int prefill_off = 0;
        std::vector<int> split_points;
        size_t split_idx = 0;
        int cur_tok = 0;
        int gen_emitted = 0;
        std::mt19937_64 rng;
        std::chrono::steady_clock::time_point pp_t0{};
        uint64_t stat_lookups_0 = 0;
        uint64_t stat_hits_0 = 0;
        uint64_t stat_mtp_acc_0 = 0;
        uint64_t stat_mtp_drf_0 = 0;
    };

    void fail_slot(int s, const std::string& err) {
        auto& sl = slots_[(size_t)s];
        // Always invalidate engine slot state on failure so poisoned GDP/KV state is never reused!
        eng_.reset_slot(s);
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

    void finish_slot(int s) {
        auto& sl = slots_[(size_t)s];
        if (!sl.job) return;
        const auto now = std::chrono::steady_clock::now();
        if (sl.prefill_done && sl.gen_emitted > 0 && eng_.slot_pos(s) >= 16) {
            eng_.save_prefix_checkpoint_slot(s);
        }
        slot_lru_ts_[(size_t)s] = ++lru_clock_;
        const auto& st = eng_.stats();
        const uint64_t d_look = (st.total_expert_lookups >= sl.stat_lookups_0) ? (st.total_expert_lookups - sl.stat_lookups_0) : 0;
        const uint64_t tot_hits = st.vram_expert_hits + st.peer_expert_hits;
        const uint64_t d_hits = (tot_hits >= sl.stat_hits_0) ? (tot_hits - sl.stat_hits_0) : 0;
        const uint64_t d_macc = (st.mtp_accepted >= sl.stat_mtp_acc_0) ? (st.mtp_accepted - sl.stat_mtp_acc_0) : 0;
        const uint64_t d_mdrf = (st.mtp_drafted >= sl.stat_mtp_drf_0) ? (st.mtp_drafted - sl.stat_mtp_drf_0) : 0;
        {
            std::lock_guard<std::mutex> jlk(sl.job->mu);
            if (sl.prefill_done) {
                sl.job->tg_ms = std::chrono::duration<double, std::milli>(now - sl.job->tg_t0).count();
            }
            sl.job->hit_pct = (d_look > 0) ? (100.0 * (double)d_hits / (double)d_look) : 0.0;
            sl.job->mtp_pct = (d_mdrf > 0) ? (100.0 * (double)d_macc / (double)d_mdrf) : 0.0;
            sl.job->hit_rate_shared = sl.had_concurrent_batch;
            sl.job->finished = true;
        }
        sl.job->cv.notify_all();
        sl.job.reset();
        sl.prefill_started = sl.prefill_done = sl.slot_done = sl.sys_cp_pending = sl.had_concurrent_batch = false;
    }

    void update_busy_count() {
        int busy = 0;
        for (int s = 0; s < num_slots_; ++s) {
            if (slots_[(size_t)s].job) ++busy;
        }
        slots_busy_.store(busy, std::memory_order_relaxed);
    }

    void run_loop() {
        const auto& pl = eng_.placement();
        for (;;) {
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
                    cv_.wait(lk, [&]() { return stop_flag_.load(std::memory_order_acquire) || !pending_.empty(); });
                    if (stop_flag_.load(std::memory_order_acquire) && pending_.empty()) break;
                }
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
                        // Prefer a FREE slot holding the longest reusable prefix (respecting slot-0 MTP consistency);
                        // otherwise pick the least-recently-used free slot to preserve hot prefixes on recent slots.
                        int match_slot = -1;
                        const int mlen = eng_.find_best_free_slot_prefix_match(
                            job->prompt_ids.data(), (int)job->prompt_ids.size(), slot_busy, match_slot);
                        if (mlen > 0 && match_slot >= 0 && !slot_busy[match_slot]) {
                            chosen = match_slot;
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
            // Anti-HOL policy: finish any in-flight [/SYSTEM_PROMPT] checkpoint first so peers can clone it,
            // then pick shortest-remaining-prefill-first (SRPT) so short requests aren't starved behind 512K prompts!
            int dec_slots[6] = {};
            int n_dec = 0;
            int pf_slot = -1;
            int pf_best_rem = INT32_MAX;
            bool pf_best_syscp = false;
            for (int s = 0; s < num_slots_; ++s) {
                auto& sl = slots_[(size_t)s];
                if (!sl.job || sl.job->cancelled.load(std::memory_order_acquire)) continue;
                if (sl.prefill_done) {
                    if (n_dec < 6) dec_slots[n_dec++] = s;
                } else {
                    const int rem = std::max(0, (int)sl.job->prompt_ids.size() - sl.prefill_off);
                    const bool syscp = sl.prefill_started && sl.sys_cp_pending;
                    if (pf_slot < 0 || (syscp && !pf_best_syscp) || (syscp == pf_best_syscp && rem < pf_best_rem)) {
                        pf_slot = s;
                        pf_best_rem = rem;
                        pf_best_syscp = syscp;
                    }
                }
            }

            if (n_dec == 0 && pf_slot < 0) {
                if (stop_flag_.load(std::memory_order_acquire)) break;
                continue;
            }

            // 3. Execute ONE batched decode step across all decode-ready slots
            if (n_dec > 0) {
                std::string err;
                const bool solo_slot0_mtp =
                    (n_dec == 1 && dec_slots[0] == 0 && pf_slot < 0 &&
                     (eng_.mtp_valid_for_slot0() || opts_.lookup_min_match > 0) &&
                     (slots_[0].job->sp.temp <= 0.0f || opts_.mtp_sample));
                if (solo_slot0_mtp) {
                    auto& sl = slots_[0];
                    std::vector<int> step_toks;
                    const bool ok = (sl.job->sp.temp <= 0.0f)
                        ? eng_.step_mtp_greedy(sl.cur_tok, opts_.mtp_depth, step_toks, err)
                        : eng_.step_mtp_sample(sl.cur_tok, opts_.mtp_depth, sl.job->sp, sl.rng, step_toks, err);
                    if (!ok) {
                        fail_slot(0, err);
                    } else if (!step_toks.empty()) {
                        {
                            std::lock_guard<std::mutex> jlk(sl.job->mu);
                            for (int tid : step_toks) {
                                sl.job->token_queue.push_back(tid);
                                sl.cur_tok = tid;
                                sl.gen_emitted++;
                                if (tid == TekkenTokenizer::ID_EOS || sl.gen_emitted >= sl.job->max_tokens) {
                                    sl.slot_done = true;
                                    break;
                                }
                            }
                        }
                        if (sl.slot_done) finish_slot(0);
                        else sl.job->cv.notify_one();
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
                    if (!eng_.forward_batch_slots_sample(dec_slots, in_toks, n_dec, sp_arr, seeds, out_toks, err)) {
                        for (int b = 0; b < n_dec; ++b) fail_slot(dec_slots[b], err);
                    } else {
                        for (int b = 0; b < n_dec; ++b) {
                            auto& sl = slots_[(size_t)dec_slots[b]];
                            const int tid = out_toks[b];
                            sl.cur_tok = tid;
                            sl.gen_emitted++;
                            if (tid == TekkenTokenizer::ID_EOS || sl.gen_emitted >= sl.job->max_tokens) {
                                sl.slot_done = true;
                            }
                            {
                                std::lock_guard<std::mutex> jlk(sl.job->mu);
                                sl.job->token_queue.push_back(tid);
                            }
                            if (sl.slot_done) finish_slot(dec_slots[b]);
                            else sl.job->cv.notify_one();
                        }
                    }
                }
            }

            // 4. Advance ONE bounded prefill chunk on pf_slot (chunked prefill interleaving!)
            if (pf_slot >= 0 && slots_[(size_t)pf_slot].job &&
                !slots_[(size_t)pf_slot].job->cancelled.load(std::memory_order_acquire)) {
                auto& sl = slots_[(size_t)pf_slot];
                auto& job = *sl.job;
                const int n = (int)job.prompt_ids.size();
                std::string err;

                if (!sl.prefill_started) {
                    sl.pp_t0 = std::chrono::steady_clock::now();
                    int cache_n = 0;
                    if (!job.image_urls.empty()) {
                        // Never reuse text-only KV cache for multimodal requests (would silently drop image embeddings!)
                        eng_.reset_slot(pf_slot);
                    } else {
                        cache_n = eng_.reuse_prefix_slot(pf_slot, job.prompt_ids.data(), n, err);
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
                                }
                            }
                        }
                    }
                    {
                        std::lock_guard<std::mutex> jlk(job.mu);
                        job.cache_n = cache_n;
                    }
                    sl.prefill_off = cache_n;
                    sl.split_points.clear();
                    sl.split_idx = 0;
                    sl.sys_cp_pending = false;
                    // Checkpoint 1: end of system prompt ([/SYSTEM_PROMPT]) for instant cross-slot cloning
                    int sys_pos = 0;
                    for (int i = cache_n; i < n - 1; ++i) {
                        if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_SYS_END) { sys_pos = i + 1; break; }
                    }
                    if (sys_pos > cache_n && sys_pos < n) {
                        sl.split_points.push_back(sys_pos);
                        sl.sys_cp_pending = true;
                    }
                    // Checkpoint 2: last turn boundary (EOS or [/INST]) for multi-turn reuse
                    int turn_pos = 0;
                    for (int i = n - 2; i > cache_n; --i) {
                        if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_EOS) { turn_pos = i + 1; break; }
                    }
                    if (turn_pos == 0) {
                        for (int i = n - 2; i > cache_n; --i) {
                            if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_INST_END) { turn_pos = i + 1; break; }
                        }
                    }
                    if (turn_pos > cache_n && turn_pos < n &&
                        (sl.split_points.empty() || turn_pos > sl.split_points.back())) {
                        sl.split_points.push_back(turn_pos);
                    }
                    sl.prefill_started = true;
                }

                // Multimodal path on slot 0 (guaranteed prefill_off == 0 because image jobs skip text reuse)
                if (pf_slot == 0 && !job.image_urls.empty()) {
                    if (!eng_.has_mmproj()) {
                        fail_slot(0, "Image inputs require --mmproj");
                        continue;
                    }
                    int inst_split = 1;
                    for (int i = n - 1; i >= 0; --i) {
                        if (job.prompt_ids[(size_t)i] == TekkenTokenizer::ID_INST) { inst_split = i + 1; break; }
                    }
                    if (inst_split >= n) {
                        fail_slot(0, "Multimodal prompt missing trailing tokens after [INST]");
                        continue;
                    }
                    int first_tok = 0;
                    bool img_ok = eng_.forward_tokens_slot(0, job.prompt_ids.data(), inst_split, false, nullptr, nullptr, err);
                    for (const auto& u : job.image_urls) {
                        if (!img_ok) break;
                        std::vector<uint16_t> img_bf16;
                        int img_toks = 0;
                        img_ok = eng_.encode_image_url(u, img_bf16, img_toks, err);
                        if (img_ok && eng_.slot_pos(0) + img_toks + 1 + (n - inst_split) >= opts_.max_ctx) {
                            err = "Prompt + encoded image tokens exceed configured max_ctx";
                            img_ok = false;
                            break;
                        }
                        if (img_ok) {
                            img_ok = eng_.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err);
                        }
                        if (img_ok) {
                            const int img_end_id = 13; // [IMG_END]
                            img_ok = eng_.forward_tokens_slot(0, &img_end_id, 1, false, nullptr, nullptr, err);
                        }
                    }
                    if (img_ok) {
                        const int rem_room = opts_.max_ctx - (eng_.slot_pos(0) + (n - inst_split));
                        if (rem_room < 1) {
                            err = "No context room left after multimodal prefill";
                            img_ok = false;
                        } else {
                            job.max_tokens = std::min(job.max_tokens, rem_room);
                            img_ok = eng_.forward_and_sample_slot(0, job.prompt_ids.data() + inst_split, n - inst_split,
                                                                  job.sp.temp, job.sp.top_p, job.sp.min_p, job.sp.top_k,
                                                                  sl.rng(), &first_tok, err);
                        }
                    }
                    if (!img_ok) {
                        fail_slot(0, err);
                        continue;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    const auto& st = eng_.stats();
                    sl.stat_lookups_0 = st.total_expert_lookups;
                    sl.stat_hits_0 = st.vram_expert_hits + st.peer_expert_hits;
                    sl.stat_mtp_acc_0 = st.mtp_accepted;
                    sl.stat_mtp_drf_0 = st.mtp_drafted;
                    sl.prefill_off = n;
                    sl.prefill_done = true;
                    sl.cur_tok = first_tok;
                    sl.gen_emitted = 1;
                    if (first_tok == TekkenTokenizer::ID_EOS || sl.gen_emitted >= job.max_tokens) sl.slot_done = true;
                    {
                        std::lock_guard<std::mutex> jlk(job.mu);
                        job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                        job.tg_t0 = now;
                        job.prefill_done = true;
                        job.token_queue.push_back(first_tok);
                    }
                    if (sl.slot_done) finish_slot(0);
                    else job.cv.notify_one();
                    continue;
                }

                // Adaptive time-budgeted prefill slice (~50 ms max ITL budget) when active decode streams exist,
                // full max_chunk when solo prefilling for maximum TTFT throughput.
                const int full_chunk = std::max(1, eng_.max_chunk());
                const int budget_toks = std::clamp((int)std::lround(ewma_pp_tps_ * 0.050), 32, std::min(full_chunk, 128));
                const int slice_max = (n_dec > 0) ? budget_toks : full_chunk;
                while (sl.split_idx < sl.split_points.size() && sl.split_points[sl.split_idx] <= sl.prefill_off) {
                    sl.split_idx++;
                }
                const int next_split = (sl.split_idx < sl.split_points.size()) ? sl.split_points[sl.split_idx] : 0;
                const auto chunk_t0 = std::chrono::steady_clock::now();
                if (next_split > sl.prefill_off && next_split < n) {
                    const int take = std::min(next_split - sl.prefill_off, slice_max);
                    if (!eng_.forward_tokens_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, take,
                                                  false, nullptr, nullptr, err)) {
                        fail_slot(pf_slot, err);
                        continue;
                    }
                    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_t0).count();
                    if (take >= 32 && dt_s > 1e-4) {
                        ewma_pp_tps_ = 0.7 * ewma_pp_tps_ + 0.3 * std::clamp((double)take / dt_s, 200.0, 4000.0);
                    }
                    sl.prefill_off += take;
                    if (sl.prefill_off == next_split) {
                        eng_.save_prefix_checkpoint_slot(pf_slot);
                        if (sl.split_idx == 0) sl.sys_cp_pending = false;
                        sl.split_idx++;
                    }
                } else {
                    const int rem = n - sl.prefill_off;
                    if (rem > slice_max) {
                        if (!eng_.forward_tokens_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, slice_max,
                                                      false, nullptr, nullptr, err)) {
                            fail_slot(pf_slot, err);
                            continue;
                        }
                        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_t0).count();
                        if (slice_max >= 32 && dt_s > 1e-4) {
                            ewma_pp_tps_ = 0.7 * ewma_pp_tps_ + 0.3 * std::clamp((double)slice_max / dt_s, 200.0, 4000.0);
                        }
                        sl.prefill_off += slice_max;
                    } else {
                        int first_tok = 0;
                        if (!eng_.forward_and_sample_slot(pf_slot, job.prompt_ids.data() + sl.prefill_off, rem,
                                                          job.sp.temp, job.sp.top_p, job.sp.min_p, job.sp.top_k,
                                                          sl.rng(), &first_tok, err)) {
                            fail_slot(pf_slot, err);
                            continue;
                        }
                        const auto now = std::chrono::steady_clock::now();
                        if (n >= 16) eng_.save_prefix_checkpoint_slot(pf_slot);
                        const auto& st = eng_.stats();
                        sl.stat_lookups_0 = st.total_expert_lookups;
                        sl.stat_hits_0 = st.vram_expert_hits + st.peer_expert_hits;
                        sl.stat_mtp_acc_0 = st.mtp_accepted;
                        sl.stat_mtp_drf_0 = st.mtp_drafted;
                        sl.prefill_off = n;
                        sl.prefill_done = true;
                        sl.cur_tok = first_tok;
                        sl.gen_emitted = 1;
                        if (first_tok == TekkenTokenizer::ID_EOS || sl.gen_emitted >= job.max_tokens) sl.slot_done = true;
                        {
                            std::lock_guard<std::mutex> jlk(job.mu);
                            job.pp_ms = std::chrono::duration<double, std::milli>(now - sl.pp_t0).count();
                            job.tg_t0 = now;
                            job.prefill_done = true;
                            job.token_queue.push_back(first_tok);
                        }
                        if (sl.slot_done) finish_slot(pf_slot);
                        else job.cv.notify_one();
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

    NcEngine& eng_;
    const NcEngineOpts& opts_;
    int num_slots_ = 1;
    std::vector<SlotState> slots_;
    std::vector<uint64_t> slot_lru_ts_;
    uint64_t lru_clock_ = 0;
    double ewma_pp_tps_ = 1200.0;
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

} // namespace http_detail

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

    auto handle_connection = [&](nc_sock_t cli) {
        struct ConnGuard {
            std::atomic<int>& cnt;
            nc_sock_t sock;
            ~ConnGuard() {
                nc_close_sock(sock);
                cnt.fetch_sub(1, std::memory_order_acq_rel);
            }
        } guard{active_conns, cli};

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
        if (!read_http_request(cli, req, &req_err_status)) {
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
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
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
                << ",\"requests_served\":" << req_counter.load(std::memory_order_relaxed) << "}";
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
        job->seed     = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;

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
            for (const auto& jm : jmsgs->arr) {
                if (jm.type != JVal::Obj) continue;
                TekkenTokenizer::ChatMessage m;
                if (const auto* r = jm.get("role")) m.role = r->as_str("user");
                if (const auto* c = jm.get("content")) m.content = extract_message_text(*c, &job->image_urls);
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
            if (!job->image_urls.empty() && !eng.has_mmproj()) {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Image inputs require --mmproj to be loaded\",\"type\":\"invalid_request_error\"}}",
                                   cors_hdrs);
                return;
            }
            job->prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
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

        sched->enqueue(job);

        bool client_alive = true;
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

        auto ensure_sse_started = [&]() -> bool {
            if (!job->stream || sse_started) return true;
            sse_started = true;
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            if (!send_str(cli, sse_hdr)) return false;
            if (!is_text) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                if (!send_str(cli, c0.str())) return false;
            }
            return true;
        };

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
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && !in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    else if (!feed_visible_piece(utf8_pending)) return false;
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < job->max_tokens;
            }
            if (!is_text && !in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) { cur_call_name += utf8_pending; utf8_pending.clear(); }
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
            if (!is_done && !job_failed && (batch_toks.empty() || !job->stream)) {
                // Probe peer socket so disconnects while queued, prefilling, or non-streaming release GPU slots immediately.
                if (is_socket_disconnected(cli) || g_nc_http_stop_requested.load(std::memory_order_acquire)) {
                    client_alive = false;
                    job->cancelled.store(true, std::memory_order_release);
                    sched->wake();
                    break;
                }
                if (batch_toks.empty()) continue;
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
            if (!sse_started) {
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
        int cache_n = 0, assigned_slot = -1;
        {
            std::lock_guard<std::mutex> jlk(job->mu);
            pp_ms = job->pp_ms;
            tg_ms = (job->tg_ms > 0.0) ? job->tg_ms
                  : (job->prefill_done ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->tg_t0).count() : 0.0);
            hit_pct = job->hit_pct;
            mtp_pct = job->mtp_pct;
            hit_shared = job->hit_rate_shared;
            cache_n = job->cache_n;
            assigned_slot = job->assigned_slot;
        }
        const int pp_total_n = (int)job->prompt_ids.size();
        const int pp_n = std::max(0, pp_total_n - cache_n);
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);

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
            if (client_alive && sse_started) {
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
        } else {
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

    while (!g_nc_http_stop_requested.load(std::memory_order_acquire)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 200000}; // 200 ms poll for clean Ctrl+C / SIGTERM shutdown
#ifdef _WIN32
        int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
#else
        int sel = ::select(srv + 1, &rfds, nullptr, nullptr, &tv);
#endif
        if (sel <= 0 || !FD_ISSET(srv, &rfds)) continue;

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
        std::thread([&handle_connection, cli]() {
            try {
                handle_connection(cli);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[nc-http] connection exception: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "[nc-http] connection unknown exception\n");
            }
        }).detach();
    }

    // Drain scheduler and active connection handlers before destroying stack locals!
    sched->stop();
    nc_close_sock(srv);
    for (int wait_ms = 0; wait_ms < 5000 && active_conns.load(std::memory_order_acquire) > 0; wait_ms += 10) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
