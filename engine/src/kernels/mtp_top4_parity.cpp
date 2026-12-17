// engine/src/kernels/mtp_top4_parity.cpp - Parity & timing test for mtp_top4_prob (1-CTA vs 64-CTA 1-pass online softmax).
#include "strata/kernels/tree_verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "mtp_top4_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}
}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("mtp_top4_parity: SKIP (no GPU device)\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;

    const int vocabs[] = {49152, 248320};
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    for (int nv : vocabs) {
        std::vector<float> h_logits(nv);
        std::vector<int32_t> h_dvocab(nv);
        for (int i = 0; i < nv; ++i) {
            h_logits[i] = nd(rng);
            h_dvocab[i] = i * 3 + 7;
        }
        // Plant distinct high logits so top-4 order is unambiguous
        h_logits[nv / 7] = 18.5f;
        h_logits[nv - 13] = 17.25f;
        h_logits[1234] = 16.75f;
        h_logits[nv / 2 + 19] = 16.0f;

        // CPU double-precision reference
        std::vector<int> ord(nv);
        for (int i = 0; i < nv; ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + 4, ord.end(), [&](int a, int b) {
            return h_logits[a] > h_logits[b] || (h_logits[a] == h_logits[b] && a < b);
        });
        const double maxv = h_logits[ord[0]];
        double z = 0.0;
        for (int i = 0; i < nv; ++i) z += std::exp((double) h_logits[i] - maxv);
        int32_t ref_tok[4];
        float ref_prob[4];
        for (int k = 0; k < 4; ++k) {
            ref_tok[k] = h_dvocab[ord[k]];
            ref_prob[k] = (float) (std::exp((double) h_logits[ord[k]] - maxv) / z);
        }

        float* d_logits = nullptr;
        int32_t* d_dvocab = nullptr;
        int32_t* d_tok = nullptr;
        float* d_prob = nullptr;
        void* d_scr = nullptr;
        if (!ck(cudaMalloc(&d_logits, (size_t) nv * 4), "malloc logits") ||
            !ck(cudaMalloc(&d_dvocab, (size_t) nv * 4), "malloc dvocab") ||
            !ck(cudaMalloc(&d_tok, 16), "malloc tok") ||
            !ck(cudaMalloc(&d_prob, 16), "malloc prob") ||
            !ck(cudaMalloc(&d_scr, strata::kernels::kMtpTop4ScratchBytes), "malloc scr") ||
            !ck(cudaMemcpy(d_logits, h_logits.data(), (size_t) nv * 4, cudaMemcpyHostToDevice), "copy logits") ||
            !ck(cudaMemcpy(d_dvocab, h_dvocab.data(), (size_t) nv * 4, cudaMemcpyHostToDevice), "copy dvocab")) {
            return 1;
        }

        for (int mode = 0; mode < 2; ++mode) {
            void* scr = mode == 0 ? nullptr : d_scr;
            strata::kernels::mtp_top4_prob(d_logits, nv, d_dvocab, d_tok, d_prob, s, scr);
            if (!ck(cudaStreamSynchronize(s), "sync")) return 1;
            int32_t got_tok[4] = {};
            float got_prob[4] = {};
            if (!ck(cudaMemcpy(got_tok, d_tok, 16, cudaMemcpyDeviceToHost), "d2h tok") ||
                !ck(cudaMemcpy(got_prob, d_prob, 16, cudaMemcpyDeviceToHost), "d2h prob")) return 1;
            float max_err = 0.0f;
            for (int k = 0; k < 4; ++k) {
                if (got_tok[k] != ref_tok[k]) {
                    std::fprintf(stderr, "FAIL nv=%d mode=%d k=%d tok %d != ref %d\n", nv, mode, k, got_tok[k], ref_tok[k]);
                    return 1;
                }
                max_err = std::max(max_err, std::fabs(got_prob[k] - ref_prob[k]));
            }
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "FAIL nv=%d mode=%d prob max_err=%.3e\n", nv, mode, max_err);
                return 1;
            }
        }

        // Benchmark 1-CTA vs 64-CTA 1-pass
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        (void) cudaEventCreate(&e0);
        (void) cudaEventCreate(&e1);
        const int reps = 500;
        float us[2] = {};
        for (int mode = 0; mode < 2; ++mode) {
            void* scr = mode == 0 ? nullptr : d_scr;
            for (int i = 0; i < 50; ++i) strata::kernels::mtp_top4_prob(d_logits, nv, d_dvocab, d_tok, d_prob, s, scr);
            (void) cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) strata::kernels::mtp_top4_prob(d_logits, nv, d_dvocab, d_tok, d_prob, s, scr);
            (void) cudaEventRecord(e1, s);
            (void) cudaEventSynchronize(e1);
            float ms = 0.0f;
            (void) cudaEventElapsedTime(&ms, e0, e1);
            us[mode] = ms * 1000.0f / (float) reps;
        }
        std::printf("mtp_top4_parity nv=%d: PASS | 1-CTA=%.2f us, 64-CTA-1pass=%.2f us (%.2fx)\n",
                    nv, us[0], us[1], us[0] / std::max(0.01f, us[1]));
        (void) cudaEventDestroy(e0);
        (void) cudaEventDestroy(e1);
        (void) cudaFree(d_logits);
        (void) cudaFree(d_dvocab);
        (void) cudaFree(d_tok);
        (void) cudaFree(d_prob);
        (void) cudaFree(d_scr);
    }

    (void) cudaStreamDestroy(s);
    std::printf("mtp_top4_parity: OK\n");
    return 0;
}
