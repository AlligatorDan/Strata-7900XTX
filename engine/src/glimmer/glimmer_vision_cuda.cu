// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_cuda.cu - Cleanroom zero-cuBLAS/zero-rocBLAS Vision encoder kernels
// DXGI-headroom-aware BF16 weight cache + transient streaming buffer (zero WDDM spill) +
// Wave32 BF16 WMMA GEMM (HIP gfx11/gfx12) with scalar tiled fallback +
// 16-key LDS-tiled 1-pass online-softmax ViT multi-head attention, with strict OOM fallback to CPU.

#include "glimmer_vision_cuda.hpp"

#ifdef STRATA_USE_HIP
#include "hip/glimmer_hip_compat.hpp"
#include "hip/glimmer_hip_wmma.cuh"
#else
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::glimmer::vision_cuda {

namespace {

std::mutex g_vis_mu;
std::unordered_map<const void*, uint16_t*> g_wcache;
uint16_t* g_tmp_w = nullptr;
size_t g_tmp_w_cap = 0;

float* g_xd = nullptr;
uint16_t* g_x_bf16 = nullptr;
float* g_yd = nullptr;
size_t g_xcap = 0;
size_t g_x_bf16_cap = 0;
size_t g_ycap = 0;
const float* g_staged_x = nullptr;
size_t g_staged_n = 0;
bool g_x_bf16_valid = false;

float* g_qd = nullptr;
float* g_kd = nullptr;
float* g_vd = nullptr;
float* g_od = nullptr;
size_t g_qcap = 0;
size_t g_kcap = 0;
size_t g_vcap = 0;
size_t g_ocap = 0;

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_dev(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__global__ void k_f32_to_bf16_vis(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rne_dev(src[i]);
}

// Scalar tiled fallback: y[t][o] = sum_k x[t][k] * bf16_w[o][k], 32x32 output tiles with K=32 staged in SMEM.
__global__ void __launch_bounds__(256) bf16_gemm_tiled(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K, int N, int T) {
    constexpr int TO = 32;
    constexpr int TT = 32;
    constexpr int TK = 32;
    __shared__ float sw[TO][TK];
    __shared__ float sx[TT][TK];

    const int o0 = static_cast<int>(blockIdx.y) * TO;
    const int t0 = static_cast<int>(blockIdx.x) * TT;
    const int r = static_cast<int>(threadIdx.x) >> 5;   // 8 warps -> o = r + 8*oi
    const int l = static_cast<int>(threadIdx.x) & 31;   // 32 lanes -> t = t0 + l
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int i = static_cast<int>(threadIdx.x); i < TO * TK; i += static_cast<int>(blockDim.x)) {
            const int o = i / TK;
            const int kk = i % TK;
            sw[o][kk] = (o0 + o < N && k0 + kk < K)
                            ? bf16_u16_to_f32(W[static_cast<size_t>(o0 + o) * static_cast<size_t>(K) + k0 + kk])
                            : 0.f;
        }
        for (int i = static_cast<int>(threadIdx.x); i < TT * TK; i += static_cast<int>(blockDim.x)) {
            const int t = i / TK;
            const int kk = i % TK;
            sx[t][kk] = (t0 + t < T && k0 + kk < K)
                            ? x[static_cast<size_t>(t0 + t) * static_cast<size_t>(K) + k0 + kk]
                            : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = r + 8 * oi;
            float a = 0.f;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) {
                a = fmaf(sw[o][kk], sx[l][kk], a);
            }
            acc[oi] += a;
        }
        __syncthreads();
    }

    const int t = t0 + l;
    if (t < T) {
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = o0 + r + 8 * oi;
            if (o < N) {
                y[static_cast<size_t>(t) * static_cast<size_t>(N) + o] = acc[oi];
            }
        }
    }
}

// 16-key LDS-tiled 1-pass online-softmax ViT bidirectional multi-head self-attention:
// 32 queries per 256-thread block (8 lanes/query) share each 16-key K/V tile in LDS (16 KiB),
// cutting global K/V traffic by ~96x vs the 3-pass non-tiled kernel while preserving <1e-5 parity.
__global__ void __launch_bounds__(256) attn_heads_tiled_online_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int P, int H, int D, float scale) {
    constexpr int LQ = 8;
    constexpr int E = 16;
    constexpr int BK = 16;
    __shared__ float sK[BK][128];
    __shared__ float sV[BK][128];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (LQ - 1);
    const int t = static_cast<int>(blockIdx.x) * (256 / LQ) + (tid / LQ);
    const bool active = (t < P);
    const int tt = active ? t : 0;
    const int d0 = static_cast<int>(blockIdx.y) * D;
    const float* qp = Q + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;

    float q[E];
    float o[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = (lane + LQ * i < D) ? qp[lane + LQ * i] : 0.f;
        o[i] = 0.f;
    }

    float mx = -INFINITY;
    float sum = 0.f;

    for (int s0 = 0; s0 < P; s0 += BK) {
        const int cur_k = min(BK, P - s0);
        // Cooperatively stage [cur_k, D] of K and V into LDS (256 threads, coalesced along d).
        for (int idx = tid; idx < cur_k * D; idx += 256) {
            const int j = idx / D;
            const int dd = idx - j * D;
            const size_t goff = static_cast<size_t>(s0 + j) * static_cast<size_t>(H) + d0 + dd;
            sK[j][dd] = K[goff];
            sV[j][dd] = V[goff];
        }
        __syncthreads();

        for (int j = 0; j < cur_k; ++j) {
            float dot_s = 0.f;
#pragma unroll
            for (int i = 0; i < E; ++i) {
                const int dd = lane + LQ * i;
                if (dd < D) dot_s = fmaf(q[i], sK[j][dd], dot_s);
            }
#pragma unroll
            for (int off = LQ / 2; off > 0; off >>= 1) {
                dot_s += __shfl_xor_sync(0xffffffffu, dot_s, off, LQ);
            }
            const float score = dot_s * scale;
            const float new_mx = fmaxf(mx, score);
            const float rescale = (mx == -INFINITY) ? 0.f : expf(mx - new_mx);
            const float p = expf(score - new_mx);
            sum = sum * rescale + p;
            mx = new_mx;
#pragma unroll
            for (int i = 0; i < E; ++i) {
                const int dd = lane + LQ * i;
                if (dd < D) o[i] = fmaf(p, sV[j][dd], o[i] * rescale);
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv = (sum > 0.f) ? (1.0f / sum) : 0.f;
        float* op = O + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const int dd = lane + LQ * i;
            if (dd < D) op[dd] = o[i] * inv;
        }
    }
}

// Legacy 3-pass attention kernel (selectable via GLIMMER_VISION_ATTN_V2=0 for ABBA comparisons).
__global__ void __launch_bounds__(256) attn_heads_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int P, int H, int D, float scale) {
    constexpr int LQ = 8;
    constexpr int E = 16;
    const int lane = static_cast<int>(threadIdx.x) & (LQ - 1);
    const int t = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / LQ) +
                  (static_cast<int>(threadIdx.x) / LQ);
    const bool active = (t < P);
    const int tt = active ? t : 0;
    const int d0 = static_cast<int>(blockIdx.y) * D;
    const float* qp = Q + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;

    float q[E];
    float o[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = (lane + LQ * i < D) ? qp[lane + LQ * i] : 0.f;
        o[i] = 0.f;
    }

    auto dot = [&](const float* row) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) s = fmaf(q[i], row[lane + LQ * i], s);
        }
#pragma unroll
        for (int off = LQ / 2; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off, LQ);
        }
        return s * scale;
    };

    float mx = -INFINITY;
    for (int s = 0; s < P; ++s) {
        const float d = dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0);
        if (d > mx) mx = d;
    }
    float sum = 0.f;
    for (int s = 0; s < P; ++s) {
        sum += expf(dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0) - mx);
    }
    const float inv = (sum > 0.f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < P; ++s) {
        const float w = expf(dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0) - mx) * inv;
        const float* row = V + static_cast<size_t>(s) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) o[i] = fmaf(w, row[lane + LQ * i], o[i]);
        }
    }

    if (active) {
        float* op = O + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) op[lane + LQ * i] = o[i];
        }
    }
}

template <typename T>
bool grow_dev_buf(T*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) {
        (void)cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(&p, need * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
}

bool vision_wmma_enabled() {
#ifdef STRATA_USE_HIP
    if (const char* e = std::getenv("GLIMMER_VISION_WMMA"); e && *e) {
        return std::atoi(e) != 0;
    }
    return true;
#else
    return false;
#endif
}

bool vision_attn_v2_enabled() {
    if (const char* e = std::getenv("GLIMMER_VISION_ATTN_V2"); e && *e) {
        return std::atoi(e) != 0;
    }
    return true;
}

// -1 = auto (cache only while >= 1024 MiB physical VRAM stays free; otherwise stream through g_tmp_w)
//  0 = always cache (legacy behavior)
//  1 = always stream through g_tmp_w (0 permanent weight VRAM)
int vision_stream_mode() {
    if (const char* e = std::getenv("GLIMMER_VISION_STREAM"); e && *e) {
        if (std::strcmp(e, "0") == 0) return 0;
        if (std::strcmp(e, "1") == 0) return 1;
    }
    return -1;
}

} // namespace

bool has_cached_weight(const void* cache_key) {
    if (!cache_key) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    return g_wcache.find(cache_key) != g_wcache.end();
}

bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged) {
    if (!cache_key || !x_host || !y_host || n_in <= 0 || n_out <= 0 || T <= 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)cudaSetDevice(0);

    const uint16_t* w_dev = nullptr;
    auto wit = g_wcache.find(cache_key);
    if (wit != g_wcache.end()) {
        w_dev = wit->second;
    } else {
        if (!w_bf16_host) return false;
        const size_t wn = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
        const size_t wbytes = wn * sizeof(uint16_t);
        const int smode = vision_stream_mode();
        bool try_cache = (smode == 0);
        if (smode == -1) {
            size_t free_b = 0, total_b = 0;
            constexpr size_t kReserveBytes = 1024ULL << 20;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                free_b > wbytes + kReserveBytes) {
                try_cache = true;
            }
        }
        if (try_cache) {
            uint16_t* d = nullptr;
            if (cudaMalloc(&d, wbytes) == cudaSuccess) {
                if (cudaMemcpy(d, w_bf16_host, wbytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    wit = g_wcache.emplace(cache_key, d).first;
                    w_dev = d;
                } else {
                    (void)cudaFree(d);
                    (void)cudaGetLastError();
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        if (!w_dev) {
            // Stream through reusable single-layer GPU buffer (zero WDDM spill, zero silent CPU fallback).
            if (!grow_dev_buf(g_tmp_w, g_tmp_w_cap, wn)) return false;
            if (cudaMemcpy(g_tmp_w, w_bf16_host, wbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            w_dev = g_tmp_w;
        }
    }

    const size_t xn = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(n_out);
    if (xn > g_xcap) {
        g_staged_x = nullptr;
        g_staged_n = 0;
        g_x_bf16_valid = false;
        if (!grow_dev_buf(g_xd, g_xcap, xn)) return false;
    }
    if (!grow_dev_buf(g_yd, g_ycap, yn)) return false;

    const bool hit_staged = (x_staged && x_host == g_staged_x && xn == g_staged_n);
    if (!hit_staged) {
        if (cudaMemcpy(g_xd, x_host, xn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            g_staged_x = nullptr;
            g_staged_n = 0;
            g_x_bf16_valid = false;
            (void)cudaGetLastError();
            return false;
        }
        g_staged_x = x_host;
        g_staged_n = xn;
        g_x_bf16_valid = false;
    }

    bool launched_wmma = false;
#ifdef STRATA_USE_HIP
    if (vision_wmma_enabled()) {
        static const bool dev_wmma = hip_wmma::device_has_wmma(0);
        if (dev_wmma && grow_dev_buf(g_x_bf16, g_x_bf16_cap, xn)) {
            if (!g_x_bf16_valid) {
                const unsigned blocks = static_cast<unsigned>((xn + 255u) / 256u);
                k_f32_to_bf16_vis<<<blocks, 256>>>(g_xd, g_x_bf16, xn);
                if (cudaGetLastError() != cudaSuccess) return false;
                g_x_bf16_valid = true;
            }
            launched_wmma = hip_wmma::gemm_bf16(
                reinterpret_cast<const __hip_bfloat16*>(g_x_bf16),
                reinterpret_cast<const __hip_bfloat16*>(w_dev),
                g_yd, T, n_out, n_in, n_out, 1.0f, nullptr, true);
        }
    }
#endif
    if (!launched_wmma) {
        const dim3 grid(static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>((n_out + 31) / 32));
        bf16_gemm_tiled<<<grid, 256>>>(w_dev, g_xd, g_yd, n_in, n_out, T);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    if (cudaMemcpy(y_host, g_yd, yn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale) {
    if (!q_host || !k_host || !v_host || !out_host ||
        P <= 0 || H <= 0 || D <= 0 || D > 128 || n_head <= 0 || n_head * D != H) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)cudaSetDevice(0);

    const size_t n = static_cast<size_t>(P) * static_cast<size_t>(H);
    if (!grow_dev_buf(g_qd, g_qcap, n) || !grow_dev_buf(g_kd, g_kcap, n) ||
        !grow_dev_buf(g_vd, g_vcap, n) || !grow_dev_buf(g_od, g_ocap, n)) {
        return false;
    }
    if (cudaMemcpy(g_qd, q_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_kd, k_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_vd, v_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    constexpr int LQ = 8;
    constexpr int kThreads = 256;
    constexpr int kPerBlock = kThreads / LQ;
    const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(n_head));
    if (vision_attn_v2_enabled()) {
        attn_heads_tiled_online_kernel<<<grid, kThreads>>>(g_qd, g_kd, g_vd, g_od, P, H, D, scale);
    } else {
        attn_heads_kernel<<<grid, kThreads>>>(g_qd, g_kd, g_vd, g_od, P, H, D, scale);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(out_host, g_od, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void clear_cache() {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    for (auto& kv : g_wcache) {
        if (kv.second) (void)cudaFree(kv.second);
    }
    g_wcache.clear();
    if (g_tmp_w) { (void)cudaFree(g_tmp_w); g_tmp_w = nullptr; g_tmp_w_cap = 0; }
    if (g_xd) { (void)cudaFree(g_xd); g_xd = nullptr; g_xcap = 0; }
    if (g_x_bf16) { (void)cudaFree(g_x_bf16); g_x_bf16 = nullptr; g_x_bf16_cap = 0; }
    if (g_yd) { (void)cudaFree(g_yd); g_yd = nullptr; g_ycap = 0; }
    if (g_qd) { (void)cudaFree(g_qd); g_qd = nullptr; g_qcap = 0; }
    if (g_kd) { (void)cudaFree(g_kd); g_kd = nullptr; g_kcap = 0; }
    if (g_vd) { (void)cudaFree(g_vd); g_vd = nullptr; g_vcap = 0; }
    if (g_od) { (void)cudaFree(g_od); g_od = nullptr; g_ocap = 0; }
    g_staged_x = nullptr;
    g_staged_n = 0;
    g_x_bf16_valid = false;
}

} // namespace strata::glimmer::vision_cuda
