// engine/src/nemochonk/nc_mmproj.hpp - Native Zero-GGML Pixtral GGUF vision encoder (mmproj) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#if defined(__CUDACC__) || defined(__HIPCC__)
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}

__global__ void k_mmproj_rmsnorm_to_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                         __nv_bfloat16* __restrict__ out, int rows, int dim, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (int64_t)row * dim;
    __nv_bfloat16* orow = out + (int64_t)row * dim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = xr[c];
        ss += v * v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(s_red[0] / (float)dim + eps);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        orow[c] = __float2bfloat16(xr[c] * inv * w[c]);
    }
}

__global__ void k_mmproj_rope_transpose(const __nv_bfloat16* __restrict__ in_nh,
                                        const float* __restrict__ rcos, const float* __restrict__ rsin,
                                        float* __restrict__ out_hnd, int N, int n_heads, int hd) {
    const int half = hd >> 1;
    const int64_t total = (int64_t)N * n_heads * half;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = (int)(idx % half);
    const int64_t tmp = idx / half;
    const int h = (int)(tmp % n_heads);
    const int tok = (int)(tmp / n_heads);
    const int64_t in_off = ((int64_t)tok * n_heads + h) * hd + 2 * p;
    const float x0 = __bfloat162float(in_nh[in_off]);
    const float x1 = __bfloat162float(in_nh[in_off + 1]);
    const int64_t cs_off = (int64_t)tok * half + p;
    const float c = rcos[cs_off];
    const float s = rsin[cs_off];
    const int64_t out_off = ((int64_t)h * N + tok) * hd + 2 * p;
    out_hnd[out_off]     = x0 * c - x1 * s;
    out_hnd[out_off + 1] = x0 * s + x1 * c;
}

__global__ void k_mmproj_v_transpose(const __nv_bfloat16* __restrict__ in_nh,
                                     float* __restrict__ out_hnd, int N, int n_heads, int hd) {
    const int64_t total = (int64_t)N * n_heads * hd;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % hd);
    const int64_t tmp = idx / hd;
    const int h = (int)(tmp % n_heads);
    const int tok = (int)(tmp / n_heads);
    out_hnd[((int64_t)h * N + tok) * hd + d] = __bfloat162float(in_nh[((int64_t)tok * n_heads + h) * hd + d]);
}

__global__ void k_mmproj_o_transpose_bf16(const float* __restrict__ in_hnd,
                                          __nv_bfloat16* __restrict__ out_nh, int N, int n_heads, int hd) {
    const int64_t total = (int64_t)N * n_heads * hd;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % hd);
    const int64_t tmp = idx / hd;
    const int h = (int)(tmp % n_heads);
    const int tok = (int)(tmp / n_heads);
    out_nh[((int64_t)tok * n_heads + h) * hd + d] = __float2bfloat16(in_hnd[((int64_t)h * N + tok) * hd + d]);
}

__global__ void k_mmproj_add_bf16_to_f32(float* __restrict__ x, const __nv_bfloat16* __restrict__ delta, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] += __bfloat162float(delta[idx]);
}

__global__ void k_mmproj_silu_mul_bf16(const __nv_bfloat16* __restrict__ gate,
                                       const __nv_bfloat16* __restrict__ up,
                                       __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = __bfloat162float(gate[idx]);
        const float u = __bfloat162float(up[idx]);
        out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.image_size", 1540);
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        if (gguf_.has("mm.1.bias")) {
            if (!gguf_.read_tensor_f32("mm.1.bias", mm1_bias_, err)) return false;
        }
        if (gguf_.has("mm.2.bias")) {
            if (!gguf_.read_tensor_f32("mm.2.bias", mm2_bias_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        mm1_bias_.clear();
        mm2_bias_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const auto enc_t0 = std::chrono::steady_clock::now();
        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        const int max_dim = cfg_.image_size;
        double scale = 1.0;
        if (std::max(src_w, src_h) > max_dim) {
            scale = (double)max_dim / (double)std::max(src_w, src_h);
        }
        auto align_unit = [&](int v) -> int {
            int r = (int)std::llround((v * scale) / (double)unit) * unit;
            return std::min(max_dim, std::max(unit, r));
        };
        int dst_w = align_unit(src_w);
        int dst_h = align_unit(src_h);

        // Resize (bilinear) + normalize into CHW F32
        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            float sy = (dst_h > 1) ? (float)y * (src_h - 1) / (dst_h - 1) : 0.0f;
            int y0 = (int)sy, y1 = std::min(y0 + 1, src_h - 1);
            float wy = sy - y0;
            for (int x = 0; x < dst_w; ++x) {
                float sx = (dst_w > 1) ? (float)x * (src_w - 1) / (dst_w - 1) : 0.0f;
                int x0 = (int)sx, x1 = std::min(x0 + 1, src_w - 1);
                float wx = sx - x0;
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(y0 * src_w + x0) * 3 + c];
                    float v01 = rgb[(y0 * src_w + x1) * 3 + c];
                    float v10 = rgb[(y1 * src_w + x0) * 3 + c];
                    float v11 = rgb[(y1 * src_w + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    img[(size_t)c * dst_h * dst_w + y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int sm = cfg_.spatial_merge_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;
        const int half = hd / 2;
        const int patch_elems = 3 * ps * ps;
        const int merge_in_dim = sm * sm * H;

        // Pack patches [N, 3*ps*ps] in [c, ky, kx] order for fast GPU conv2d GEMM
        std::vector<float> patch_in((size_t)N * patch_elems);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = patch_in.data() + (size_t)(py * nw + px) * patch_elems;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        std::memcpy(dst + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
                    }
                }
            }
        }

        // Precompute Pixtral 2D axial RoPE cos/sin [N, hd/2] (py -> even freqs [0..hd/2), px -> odd freqs [hd/2..hd))
        std::vector<float> rope_cos((size_t)N * half), rope_sin((size_t)N * half);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA/HIP device and BLAS handle for fast linear projections (BF16-TC on sm_80+/gfx11+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }
        const int max_d = std::max(std::max(H, F), cfg_.projection_dim);
        size_t max_w_elems = (size_t)max_d * (size_t)max_d;
        max_w_elems = std::max(max_w_elems, (size_t)merge_in_dim * (size_t)H);
        max_w_elems = std::max(max_w_elems, (size_t)patch_elems * (size_t)H);
        size_t max_act_elems = (size_t)N * (size_t)max_d;
        max_act_elems = std::max(max_act_elems, (size_t)(N / (sm * sm)) * (size_t)merge_in_dim);
        max_act_elems = std::max(max_act_elems, (size_t)N * (size_t)patch_elems);
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        // Reusable host staging buffers to avoid per-layer reallocation and F32<->BF16 round-trips
        std::vector<uint16_t> h_wb, h_ab, h_bb;
        std::vector<float> h_wf;

        auto run_gemm_bf16 = [&](const uint16_t* wb_ptr, const std::vector<float>& in, int rows, int in_d, int out_d,
                                 std::vector<float>& out) -> bool {
            const size_t n_w = (size_t)out_d * in_d;
            const size_t n_a = (size_t)rows * in_d;
            const size_t n_b = (size_t)rows * out_d;
            h_ab.resize(n_a);
            h_bb.resize(n_b);
            for (size_t i = 0; i < n_a; ++i) h_ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
            if (cudaMemcpy(d_w, wb_ptr, n_w * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_a, h_ab.data(), n_a * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mmproj cudaMemcpy H2D failed";
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                             out_d, rows, in_d, &alpha,
                                             d_w, CUDA_R_16BF, in_d,
                                             d_a, CUDA_R_16BF, in_d, &beta,
                                             d_b, CUDA_R_16BF, out_d,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(BF16) failed"; return false; }
            if (cudaMemcpy(h_bb.data(), d_b, n_b * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "mmproj cudaMemcpy D2H failed";
                return false;
            }
            out.resize(n_b);
            for (size_t i = 0; i < n_b; ++i) {
                uint32_t u = (uint32_t)h_bb[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        };

        auto run_gemm_f32 = [&](const float* wf_ptr, const std::vector<float>& in, int rows, int in_d, int out_d,
                                std::vector<float>& out) -> bool {
            const size_t n_w = (size_t)out_d * in_d;
            const size_t n_a = (size_t)rows * in_d;
            const size_t n_b = (size_t)rows * out_d;
            if (cudaMemcpy(d_w, wf_ptr, n_w * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_a, in.data(), n_a * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mmproj cudaMemcpy(F32) H2D failed";
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                             out_d, rows, in_d, &alpha,
                                             d_w, CUDA_R_32F, in_d,
                                             d_a, CUDA_R_32F, in_d, &beta,
                                             d_b, CUDA_R_32F, out_d,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
            out.resize(n_b);
            if (cudaMemcpy(out.data(), d_b, n_b * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "mmproj cudaMemcpy(F32) D2H failed";
                return false;
            }
            return true;
        };

        auto gpu_linear_mem = [&](const std::vector<float>& wf, const std::vector<float>& in,
                                  int rows, int in_d, int out_d, std::vector<float>& out) -> bool {
            if (wf.size() != (size_t)out_d * in_d) {
                err = "mmproj in-memory linear dim mismatch";
                return false;
            }
            if (use_bf16_tc) {
                h_wb.resize(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) h_wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                return run_gemm_bf16(h_wb.data(), in, rows, in_d, out_d, out);
            }
            return run_gemm_f32(wf.data(), in, rows, in_d, out_d, out);
        };

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            const size_t expected = (size_t)out_d * in_d;
            const auto* ti = gguf_.find(tname);
            if (!ti) { err = "mmproj missing tensor: " + tname; return false; }
            if (use_bf16_tc && ti->qtype == NcQuantType::BF16) {
                if (ti->nbytes != expected * 2u) {
                    err = "mmproj BF16 dim mismatch for " + tname;
                    return false;
                }
                h_wb.resize(expected);
                if (!gguf_.read_tensor(tname, h_wb.data(), expected * 2u, err)) return false;
                return run_gemm_bf16(h_wb.data(), in, rows, in_d, out_d, out);
            }
            if (!gguf_.read_tensor_f32(tname, h_wf, err)) return false;
            if (h_wf.size() != expected) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            if (use_bf16_tc) {
                h_wb.resize(expected);
                for (size_t i = 0; i < expected; ++i) h_wb[i] = nc_dq::f32_to_bf16_rn(h_wf[i]);
                return run_gemm_bf16(h_wb.data(), in, rows, in_d, out_d, out);
            }
            return run_gemm_f32(h_wf.data(), in, rows, in_d, out_d, out);
        };

        // Patch embedding conv2d [N, 3*ps*ps] @ patch_embd_[H, 3*ps*ps]^T -> [N, H]
        std::vector<float> x;
        bool ok = gpu_linear_mem(patch_embd_, patch_in, N, patch_elems, H, x);
        if (ok) {
            rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);
        }

#if defined(__CUDACC__) || defined(__HIPCC__)
        // Fast GPU-resident 30-layer ViT path for BF16-TC GPUs (zero activation PCIe round-trips; 0 permanent VRAM)
        if (ok && use_bf16_tc) {
            float* d_x = nullptr;
            void* d_b2 = nullptr;
            float* d_ln = nullptr;
            float* d_rcos = nullptr;
            float* d_rsin = nullptr;
            if (cudaMalloc(&d_x, (size_t)N * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_b2, max_act_elems * 2u) != cudaSuccess ||
                cudaMalloc(&d_ln, (size_t)H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rcos, (size_t)N * half * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rsin, (size_t)N * half * sizeof(float)) != cudaSuccess) {
                if (d_x) cudaFree(d_x);
                if (d_b2) cudaFree(d_b2);
                if (d_ln) cudaFree(d_ln);
                if (d_rcos) cudaFree(d_rcos);
                if (d_rsin) cudaFree(d_rsin);
                ok = false;
                err = "mmproj temporary GPU activation alloc failed";
            } else {
                auto load_w_bf16_h2d = [&](const std::string& tname, int in_d, int out_d) -> bool {
                    const size_t expected = (size_t)out_d * in_d;
                    const auto* ti = gguf_.find(tname);
                    if (!ti) { err = "mmproj missing tensor: " + tname; return false; }
                    if (ti->qtype == NcQuantType::BF16) {
                        if (ti->nbytes != expected * 2u) { err = "mmproj BF16 dim mismatch for " + tname; return false; }
                        h_wb.resize(expected);
                        if (!gguf_.read_tensor(tname, h_wb.data(), expected * 2u, err)) return false;
                    } else {
                        if (!gguf_.read_tensor_f32(tname, h_wf, err)) return false;
                        if (h_wf.size() != expected) { err = "mmproj linear dim mismatch for " + tname; return false; }
                        h_wb.resize(expected);
                        for (size_t i = 0; i < expected; ++i) h_wb[i] = nc_dq::f32_to_bf16_rn(h_wf[i]);
                    }
                    if (cudaMemcpy(d_w, h_wb.data(), expected * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj weight H2D failed for " + tname;
                        return false;
                    }
                    return true;
                };
                auto gpu_linear_dev = [&](const std::string& tname, const void* in_dev, void* out_dev,
                                          int rows, int in_d, int out_d) -> bool {
                    if (!load_w_bf16_h2d(tname, in_d, out_d)) return false;
                    float alpha = 1.0f, beta = 0.0f;
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     out_d, rows, in_d, &alpha,
                                                     d_w, CUDA_R_16BF, in_d,
                                                     in_dev, CUDA_R_16BF, in_d, &beta,
                                                     out_dev, CUDA_R_16BF, out_d,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(dev) failed for " + tname; return false; }
                    return true;
                };

                if (cudaMemcpy(d_x, x.data(), (size_t)N * H * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_rcos, rope_cos.data(), (size_t)N * half * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_rsin, rope_sin.data(), (size_t)N * half * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mmproj initial GPU upload failed";
                    ok = false;
                }

                auto* d_a_bf = static_cast<__nv_bfloat16*>(d_a);
                auto* d_b_bf = static_cast<__nv_bfloat16*>(d_b);
                auto* d_b2_bf = static_cast<__nv_bfloat16*>(d_b2);
                const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
                const int64_t n_pairs = (int64_t)N * n_heads * half;
                const int64_t n_nh = (int64_t)N * H;
                const int64_t n_nf = (int64_t)N * F;
                const int blk_pairs = (int)((n_pairs + 255) / 256);
                const int blk_nh = (int)((n_nh + 255) / 256);
                const int blk_nf = (int)((n_nf + 255) / 256);

                for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
                    const std::string bp = "v.blk." + std::to_string(bi);
                    if (cudaMemcpy(d_ln, ln1_[(size_t)bi].data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj ln1 H2D failed"; ok = false; break;
                    }
                    k_mmproj_rmsnorm_to_bf16<<<N, 256>>>(d_x, d_ln, d_a_bf, N, H, cfg_.norm_eps);

                    if (!gpu_linear_dev(bp + ".attn_q.weight", d_a_bf, d_b_bf, N, H, H)) { ok = false; break; }
                    k_mmproj_rope_transpose<<<blk_pairs, 256>>>(d_b_bf, d_rcos, d_rsin, d_qh, N, n_heads, hd);

                    if (!gpu_linear_dev(bp + ".attn_k.weight", d_a_bf, d_b_bf, N, H, H)) { ok = false; break; }
                    k_mmproj_rope_transpose<<<blk_pairs, 256>>>(d_b_bf, d_rcos, d_rsin, d_kh, N, n_heads, hd);

                    if (!gpu_linear_dev(bp + ".attn_v.weight", d_a_bf, d_b_bf, N, H, H)) { ok = false; break; }
                    k_mmproj_v_transpose<<<blk_nh, 256>>>(d_b_bf, d_vh, N, n_heads, hd);

                    float alpha = 1.0f, beta = 0.0f;
                    for (int h = 0; h < n_heads && ok; ++h) {
                        const size_t hoff = (size_t)h * N * hd;
                        if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                         N, N, hd, &alpha,
                                         d_kh + hoff, CUDA_R_32F, hd,
                                         d_qh + hoff, CUDA_R_32F, hd, &beta,
                                         d_scores, CUDA_R_32F, N,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                            err = "mmproj attention QK GEMM failed"; ok = false; break;
                        }
                        k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
                        if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                         hd, N, N, &alpha,
                                         d_vh + hoff, CUDA_R_32F, hd,
                                         d_scores, CUDA_R_32F, N, &beta,
                                         d_oh + hoff, CUDA_R_32F, hd,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                            err = "mmproj attention PV GEMM failed"; ok = false; break;
                        }
                    }
                    if (!ok) break;
                    k_mmproj_o_transpose_bf16<<<blk_nh, 256>>>(d_oh, d_a_bf, N, n_heads, hd);
                    if (!gpu_linear_dev(bp + ".attn_out.weight", d_a_bf, d_b_bf, N, H, H)) { ok = false; break; }
                    k_mmproj_add_bf16_to_f32<<<blk_nh, 256>>>(d_x, d_b_bf, n_nh);

                    if (cudaMemcpy(d_ln, ln2_[(size_t)bi].data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj ln2 H2D failed"; ok = false; break;
                    }
                    k_mmproj_rmsnorm_to_bf16<<<N, 256>>>(d_x, d_ln, d_a_bf, N, H, cfg_.norm_eps);
                    if (!gpu_linear_dev(bp + ".ffn_gate.weight", d_a_bf, d_b_bf, N, H, F)) { ok = false; break; }
                    if (!gpu_linear_dev(bp + ".ffn_up.weight", d_a_bf, d_b2_bf, N, H, F)) { ok = false; break; }
                    k_mmproj_silu_mul_bf16<<<blk_nf, 256>>>(d_b_bf, d_b2_bf, d_a_bf, n_nf);
                    if (!gpu_linear_dev(bp + ".ffn_down.weight", d_a_bf, d_b_bf, N, F, H)) { ok = false; break; }
                    k_mmproj_add_bf16_to_f32<<<blk_nh, 256>>>(d_x, d_b_bf, n_nh);

                    cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        err = std::string("mmproj GPU block kernel error: ") + cudaGetErrorString(ke);
                        ok = false;
                        break;
                    }
                }

                if (ok && cudaMemcpy(x.data(), d_x, (size_t)N * H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "mmproj final GPU D2H failed";
                    ok = false;
                }
                cudaFree(d_x);
                cudaFree(d_b2);
                cudaFree(d_ln);
                cudaFree(d_rcos);
                cudaFree(d_rsin);
            }
        } else
#endif
        if (ok) {
            std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
            std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
            for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
                const std::string bp = "v.blk." + std::to_string(bi);
                std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
                rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

                ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                     gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                     gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
                if (!ok) break;

                apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
                apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

                // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA/HIP softmax)
                const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    }
                }
                cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
                float alpha = 1.0f, beta = 0.0f;
                for (int h = 0; h < n_heads && ok; ++h) {
                    const size_t hoff = (size_t)h * N * hd;
                    if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     N, N, hd, &alpha,
                                     d_kh + hoff, CUDA_R_32F, hd,
                                     d_qh + hoff, CUDA_R_32F, hd, &beta,
                                     d_scores, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention QK GEMM failed";
                        ok = false;
                        break;
                    }
#if defined(__CUDACC__) || defined(__HIPCC__)
                    k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
                    cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        err = std::string("mmproj softmax launch failed: ") + cudaGetErrorString(ke);
                        ok = false;
                        break;
                    }
#else
                    std::vector<float> h_sc((size_t)N * N);
                    cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int r = 0; r < N; ++r) {
                        float* rowp = h_sc.data() + (size_t)r * N;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        for (int j = 0; j < N; ++j) rowp[j] *= isum;
                    }
                    cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                    if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                     hd, N, N, &alpha,
                                     d_vh + hoff, CUDA_R_32F, hd,
                                     d_scores, CUDA_R_32F, N, &beta,
                                     d_oh + hoff, CUDA_R_32F, hd,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention PV GEMM failed";
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                    }
                }

                if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
                for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

                std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
                rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

                ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                     gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
                if (!ok) break;
                for (size_t i = 0; i < ff_in.size(); ++i) {
                    float g = gate[i];
                    ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
                if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
                for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
            }
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            // Mistral3PatchMerger: channel-major spatial unfold [H, sm, sm] per 2x2 merged patch
            std::vector<float> merge_in((size_t)M * merge_in_dim);
            unfold_patch_merge(x.data(), nh, nw, H, sm, merge_in.data());

            std::vector<float> merged, p1, p2;
            ok = gpu_linear_mem(mm_patch_merger_, merge_in, M, merge_in_dim, H, merged) &&
                 gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                if ((int)mm1_bias_.size() == cfg_.projection_dim) {
                    for (int r = 0; r < M; ++r) {
                        float* rowp = p1.data() + (size_t)r * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) rowp[d] += mm1_bias_[(size_t)d];
                    }
                }
                // Mistral3 / Pixtral multimodal projector always uses exact GELU (clip.use_silu is for ViT FFN)
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
                if (ok && (int)mm2_bias_.size() == cfg_.projection_dim) {
                    for (int r = 0; r < M; ++r) {
                        float* rowp = p2.data() + (size_t)r * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) rowp[d] += mm2_bias_[(size_t)d];
                    }
                }
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                const double enc_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - enc_t0).count();
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, %.1f ms)\n",
                             dst_w, dst_h, nw, nh, out_tokens,
                             std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans, enc_ms);
            }
        }

        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

    // Channel-major spatial unfold [H, sm, sm] matching Mistral3PatchMerger (F.unfold on [1, H, nh, nw])
    static void unfold_patch_merge(const float* x, int nh, int nw, int H, int sm, float* out) {
        const int mh = nh / sm;
        const int mw = nw / sm;
        const int sm2 = sm * sm;
        const int merge_in_dim = sm2 * H;
        for (int my = 0; my < mh; ++my) {
            for (int mx = 0; mx < mw; ++mx) {
                float* dst = out + (size_t)(my * mw + mx) * merge_in_dim;
                for (int dy = 0; dy < sm; ++dy) {
                    for (int dx = 0; dx < sm; ++dx) {
                        const float* src = x + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                        const int sp = dy * sm + dx;
                        for (int c = 0; c < H; ++c) {
                            dst[(size_t)c * sm2 + sp] = src[c];
                        }
                    }
                }
            }
        }
    }

    // Pixtral 2D axial RoPE for Mistral-native / GGUF Normal adjacent-pair Q/K layout:
    //   pairs p in [0, hd/4):      dims (2p, 2p+1)             rotate by py * base^(-4p / hd)
    //   pairs p in [hd/4, hd/2):   dims (hd/2+2j, hd/2+2j+1)   rotate by px * base^(-(4j+2) / hd)
    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_freq_h((size_t)qtr), inv_freq_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_freq_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_freq_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * half;
                float* s = out_sin + (size_t)(py * nw + px) * half;
                for (int i = 0; i < qtr; ++i) {
                    const float th = (float)py * inv_freq_h[(size_t)i];
                    c[i] = std::cos(th);
                    s[i] = std::sin(th);
                    const float tw = (float)px * inv_freq_w[(size_t)i];
                    c[qtr + i] = std::cos(tw);
                    s[qtr + i] = std::sin(tw);
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * half;
            const float* s = rsin + (size_t)tok * half;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int p = 0; p < half; ++p) {
                    const float x0 = v[2 * p];
                    const float x1 = v[2 * p + 1];
                    v[2 * p]     = x0 * c[p] - x1 * s[p];
                    v[2 * p + 1] = x0 * s[p] + x1 * c[p];
                }
            }
        }
    }

private:
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_, mm1_bias_, mm2_bias_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
