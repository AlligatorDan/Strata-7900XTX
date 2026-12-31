# Meta Muse-Glimmer 1.5 (30B) — `gfx1100` (RX 7900 XTX) Optimization Notes

This document maps the engineering techniques proven across our three RX 7900 XTX (`gfx1100`, 24 GiB GDDR6 @ ~960 GB/s) + Ryzen 9 9900X (~64 GB/s DDR5, 64 GiB RAM, Windows 11 ROCm 7.2 HIP WDDM) tracks — **Mistral 5 NemoChonk-Nano-95B (Phases 1–13)**, **Qwen4-35B-A3B (`q4-turbo-gfx1100` Waves 1–12 & Waves A–D)**, and **Pyroclast comparative analysis** — directly onto **Meta Muse-Glimmer 1.5 30B** (`engine/src/glimmer/`).

> **Evidence policy:** Measured numbers below cite exact hardware and runs already recorded in this repository. All forward projections for `strata-glimmer` prior to same-day RX 7900 XTX benchmarking are explicitly marked **`[SA]`** (unconfirmed static analysis / hypothesis to be verified by interleaved ABBA runs).

---

## 1. Architectural Regime Comparison on RX 7900 XTX (24 GiB VRAM + 64 GB/s DDR5)

Understanding *which bottleneck dominates* determines which optimizations transfer directly and which do not:

| Dimension | Mistral 5 NemoChonk-Nano-95B (`nc_*`) | Qwen4-35B-A3B (`q4_lite`) | Meta Muse-Glimmer 1.5 30B (`strata-glimmer`) |
|---|---|---|---|
| **Active / Total Params** | 95B total / 7B active (512-expert MoE + GDP + DSA) | 35B total / 3B active (256-expert MoE + GDN + QSA) | **30B dense** (52 layers: 39 SWA `w=2048` + 13 global GQA-16, `H=6656`, `FF=19968`, `n_head=32`, `n_kv=2`, `D=128` + DFlash-2) |
| **VRAM Residency on 24 GiB** | Hybrid (~31% experts in VRAM, ~69% in DDR5 Host RAM) | 100% VRAM resident (`10,240/10,240` experts) | **100% VRAM resident** (`IQ3_S`: `12.52 GiB` + `1.53 GiB` DFlash `Q4_K` = `14.05 GiB`; `IQ4_XS`: `14.17 GiB` + `2.76 GiB` DFlash `Q8_0` = `16.93 GiB`) |
| **Primary Decode Bottleneck** | ~64 GB/s DDR5 cold-expert bandwidth + PCIe overlap | GDDR6 weight reads + Wave32 GDN/HC/router latency + spec verification | **960 GB/s GDDR6 dense weight bandwidth** + DFlash-2 block-draft acceptance + SWA/Global KV decode attention `[SA]` |
| **Primary Prefill Bottleneck** | CPU/PCIe cold-expert split + WMMA Chunked WY GDP + DSA indexer | Layer-major `BCO` super-chunk WDDM budget + WMMA QSA + GDN | **WDDM chunk cap** + tiled dequant -> Wave32 WMMA GEMM + SWA/Global FlashAttention-2 `[SA]` |
| **Vision Path (`mmproj`)** | Lazy BF16 GPU vision (`0` permanent VRAM) | Elastic CPU/GPU vision | Upstream CUDA had zero-cuBLAS GPU vision (`glimmer_vision_cuda.cu`); HIP previously fell back to CPU-only (**ported to HIP in this integration**) |

**Core insight:** Unlike 95B NemoChonk (where our ~64 GB/s DDR5 ceiling bounded CPU-resident cold MoE reads), **both Glimmer 1.5 `IQ3_S` (`12.52 GiB`) and `IQ4_XS` (`14.17 GiB`) fit 100% inside the RX 7900 XTX's 24 GiB GDDR6** alongside DFlash-2 and deep KV cache (`~6–9 GiB` free headroom). Every single decode byte runs at **~960 GB/s GDDR6** (15× DDR5!). Consequently, **GDDR6 bandwidth efficiency, lossless zero-LUT weight repacking, DFlash-2 + SAM suffix speculation, HIP Graph capture, and WDDM prefill chunk sizing** are the highest-leverage multipliers `[SA]`.

---

## 2. Transfers from Mistral 5 NemoChonk (Phases 1–13)

| NemoChonk Technique & Verified Win | Applicability to Glimmer 1.5 (`gfx1100`) | Implementation Status & Action |
|---|---|---|
| **Windows Direct-IO GGUF Loader (`FILE_FLAG_NO_BUFFERING`, 4 MiB sector-aligned bounce reader)** — Cut NemoChonk cold model load from `66–82 s` → `28.5 s` (`-60.9%`) (`nc_gguf.hpp`). | **Not a win for `strata-glimmer` (measured regression).** Unlike NemoChonk's sequential streaming loader, `glimmer_gguf.hpp` issues thousands of small per-tensor `pread` calls, so unbuffered 4 MiB sector-aligned reads regressed cold load from **`15.7–19.8 s` → `267–415 s`**. | Implemented opt-in (`GLIMMER_DIRECT_IO=1`, default **OFF**) and unit-tested (`test_direct_io_unaligned_parity`); **keep OFF** in production unless `glimmer_gguf.hpp` is refactored to sequential bulk staging. |
| **Windows WDDM DXGI Physical VRAM Guard (`IDXGIAdapter3::QueryVideoMemoryInfo`)** — Prevented silent WDDM system-RAM spill on 24 GiB RX 7900 XTX (`nc_engine.cu`). | **Already present in `glimmer_hip_compat.hpp:194-247`** (`STRATA_WDDM_BUDGET`, on by default). | Verified active. Keep `STRATA_WDDM_BUDGET=1` (default) and inspect reported DXGI free budget when choosing `prefill_chunk` and lossless `iq_repack` headroom. |
| **Logical VRAM Arena & Dynamic Eviction (`Phase 9B.4`)** — Evicts lower-priority VRAM allocations when KV grows past initial estimates. | **Already mirrored in `glimmer_hip_engine.cu:1798-1968`** via priority-ordered `repack_iq_weights_on_gpu()` + `evict_repacked_for_vram()` when KV pages grow! | With ISTA `IQ3_S` (`12.52 GiB`), `RP_Q4_IQ3S` repacks `110 B -> 136 B / 256w` (`+23.6%`, `~2.9 GiB` delta), leaving `~6 GiB` free for KV + lazy vision while automatically evicting repacked tensors back to compact `IQ3_S` if context grows extreme `[SA]`. |
| **Native RDNA3 Wave32 WMMA + Zero-Spill LDS Layouts (`Phase 10C`, `13C`)** — `1.93×` GDP prefill (`1.678 -> 0.871 ms`), `1.3–1.8×` MQA decode without rocBLAS/hipBLASLt overhead. | `glimmer_hip_wmma.cuh` and `glimmer_hip_flash_attn.cuh` already use zero-rocBLAS Wave32 WMMA! Inspect register spills / VGPR occupancy on `gfx1100` (48 WGPs / 96 CUs, 64 KiB LDS/WGP) during Phase 4 profiling `[SA]`. | Profile `[PROF_OPS]` per-op breakdown on `IQ3_S` and `IQ4_XS` once GPU is free; look for any `gfx12`-tuned tile sizes or CTA counts that under-occupy `gfx1100`'s 96 CUs. |
| **Confidence-Calibrated Speculative Early-Stop (`Phase 13D`, `nc_argmax_conf_f32`)** — Lifted NemoChonk Solo MTP greedy peak from `103.6 -> 122.5 tok/s` (`+18.2%` @ 2K). | **High-value future experiment for DFlash-2 `[SA]`.** DFlash-2 drafts a whole block (`k=4/8/15`) in one pass rather than auto-regressively, so offer-width `draft_offer_k` (`4/8/15`) and adaptive confidence gating (`--draft-conf`) play the same role: skipping useless low-confidence tail verification rows saves target prefill-style `T=16` work. | Measure DFlash-2 acceptance distribution on `IQ3_S` (`dflash Q4_K`) and `IQ4_XS` (`dflash Q8_0`) across `draft_offer_k = 4, 8, 15` before adding any new kernel. |
| **Adaptive Prefill Cadence & Interleaved Slices (`Phase 10A`, `11`)** — Prevented long prefill slices from stalling active decode slots in `B=4` subagent workloads. | Relevant for multi-slot `B=4..8` Glimmer serving (where `batch_admit_impl` prefills a new slot while other slots are decoding). | Evaluate after solo & `B=4` baseline numbers are collected; check if `strata-glimmer` HTTP server interleaves prefill chunks with `batch_step()`. |
| **Hybrid Split-64 Column-Major CPU W2 Zero-Skip (`Phase 13A`) & `10+1+1` Pinning (`2aaba159c`)** — `-40.8%` CPU pool time on 95B MoE. | **Only applies if CPU FFN split is triggered** (e.g., 12–16 GiB cards or huge `C=32` batch KV pushing FFN to host RAM). On RX 7900 XTX (`24 GiB`), 30B `IQ3_S`/`IQ4_XS` stays 100% GPU-resident (`has_cpu_ffn == false`), so CPU FFN is idle during decode. | Keep `glimmer_cpu_ffn_avx512.cpp` intact for overflow safety; verify `REAL_ZMM_COUNT == 0` on baseline `glimmer_cpu_ffn_base.cpp.obj` and `glimmer_main.cpp.obj`. |

---

## 3. Transfers from Qwen4 (`q4-turbo-gfx1100` Waves 1–12 & Waves A–D)

| Qwen4 `gfx1100` Technique & Verified Win | Applicability to Glimmer 1.5 (`gfx1100`) | Implementation Status & Action |
|---|---|---|
| **Windows WDDM Prefill Chunk Tuning (`--prefill 8192`, `STRATA_PF_WDDM_YIELD=20`, `STRATA_PREFILL_LM_TOKENS=16384`)** — Avoided 2 s Windows WDDM TDR timeouts and WDDM VRAM spills while holding `8,625 tok/s` prefill. | **Immediate bug found in `engine/src/glimmer/glimmer_planner.hpp:540-548` `[SA]`!** Upstream set `wddm_chunk_cap = 512` for Windows RDNA3 (`gfx1100`), but `kCandidates = {4096, 2048, 1024, 256}` *omitted `512`*, silently dropping RX 7900 XTX all the way to **`chunk=256`** (4× smaller than RDNA4's `1024`, causing 2×–4× redundant weight dequant passes during prefill!). | **Fixed in Phase 3:** Added `512` to `kCandidates = {4096, 2048, 1024, 512, 256}` AND added opt-in `GLIMMER_WDDM_CHUNK_CAP` override so we can run interleaved ABBA tests of `chunk = 256, 512, 1024, 2048` on RX 7900 XTX (checking both prefill `tok/s` and Windows WDDM TDR stability). |
| **128K Exact Lossless Suffix Automaton (`STRATA_SUFFIX_SAM=1`, `0.04–0.08 µs` query)** — Massive speedup on code/edit/agent turns without extra target-model parameters. | Upstream PR `#10799` (`d06eb5951`) upgrades `engine/src/glimmer/glimmer_suffix.hpp` to an exact O(n) 128K SAM (`glimmer_suffix_test.cpp`). | **Cherry-picked in Phase 2 (`d06eb5951`)** directly into `engine/src/glimmer/glimmer_suffix.hpp`! Runs standalone AND alongside DFlash-2 for code/agent edits. |
| **Wave32 RDNA3 DPP Shuffles (`STRATA_HIP_DPP_SHFL`, `ds_bpermute` / `permlanex16`) & Low-VGPR Reductions (`#10779`, `STRATA_VK_DPP=1`)** — Replaced multi-cycle `ds_swizzle` / LDS warp reductions across `gfx1100` kernels. | `glimmer_hip_compat.hpp` defines `hip_dev::shfl_xor` / `shfl_down` used in every quant GEMV, RMSNorm, softmax, and FlashAttention-2 kernel `[SA]`. | Audit `glimmer_hip_compat.hpp` shuffle lowering on `gfx1100` (Wave32) in Phase 4; test DPP-assisted reductions if warp-reduction latency shows up in `[PROF_OPS]`. |
| **Wide `T=2..16` & `IQ3_S` / `IQ4_XS` Wave32 GEMV (`STRATA_RDNA_MMVQ_WIDE`, `STRATA_RDNA_IQ4XS_V2`, `STRATA_EXPERT_GFX11`)** — Eliminated RDNA3 multi-row (`T=4..16`) cliffs. | Directly parallels DFlash-2 verify (`T = 5, 9, 16`) and batched decode (`B = 4, 8, 16`) in `glimmer_hip_quant.cu`! Note: `IQ3_S` gets lossless zero-LUT repacking (`RP_Q4_IQ3S`), whereas `IQ4_XS` (`23`) uses 4-superblock/warp `q81_dot_iq4xs` with register LUT (`kq_unpack_iq4nl_4`). | Benchmark BOTH `IQ3_S` (`RP_Q4_IQ3S` ON vs OFF) and `IQ4_XS` across `T=1` (no draft), `T=5/9/16` (DFlash-2 verify), and `B=4/8` batching. If `IQ4_XS` trails `IQ3_S` disproportionately on `T=8..16` verify rows, inspect `q81_dot_iq4xs` occupancy/register pressure and evaluate `STRATA_RDNA_IQ4XS_V2`-style wide tiling `[SA]`. |
| **Batched Sync Consolidation & Single-Submission Harvest (`STRATA_VERIFY_ASYNC_SAMPLE`, `STRATA_BATCH_ASYNC_COMMIT`)** — Eliminates per-slot host/device synchronization stalls when sampling `B > 1` with `temperature > 0` or penalties. | Upstream PR `#10799` (`1810bd0ed`, `GLIMMER_BATCH_SYNC_CONSOLIDATE=1`) implements the exact same concept for CUDA `glimmer_engine.cu`: replaces `B_run` per-slot `apply_penalties_gpu` + `next_token` D2H syncs with **1** `k_apply_penalties_sparse_per_row` launch + batched `k_argmax` / pinned async D2H + **1** `cudaStreamSynchronize`. | **Ported to HIP in Phase 3** (`engine/src/glimmer/hip/glimmer_hip_engine.cu` + `glimmer_hip_kernels.cuh`, opt-in default OFF via `GLIMMER_BATCH_SYNC_CONSOLIDATE=1`). A/B test on `B=4` sampled (`temp=0.7` + penalties) once GPU is free! |
| **Zero-cuBLAS GPU Vision (`glimmer_vision_cuda.cu`)** — Offloads ViT BF16 GEMMs and 8-lane sub-warp self-attention to GPU with persistent weight cache + automatic OOM CPU fallback. | `glimmer_vision_cuda.cu` (297 lines) has **zero cuBLAS/PTX** — only plain `bf16_gemm_tiled` and `attn_heads_kernel` (`__shfl_xor_sync` width 8). Upstream left it CUDA-only. | **Ported to HIP in Phase 3!** Compiled with `LANGUAGE HIP` + `STRATA_VISION_CUDA=1` on `gfx1100`, and wired `vision->set_use_gpu(plan.vision_mode == GlimmerVisionMode::GpuLazy)` in `glimmer_hip_engine.cu`. Benchmark GPU vs CPU image-encoding latency on both `mmproj Q8_0` and `mmproj BF16`. |
| **Pure High-Precision LM Head (`STRATA_HEAD_Q4=0`) vs 4-Bit Bit-Plane Head** — On Qwen4, keeping pure `Q6_K` head improved accuracy by `+1.04 pp` with zero reasoning loops; on Glimmer, `glimmer_planner.hpp:573` gates the 4-bit bit-plane head on native `output.weight > 4.5 bpw`. | Verified via `strata-glimmer --info --kv`: **ISTA `GSQ-RCO-IQ3_S`** carries `output.weight=IQ4_XS` (`4.25 bpw`, skips bit-plane head, `token_embd=BF16` `2.50 GiB`, and **222** repacked IQ* tensors = `6.67 GiB` across `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`), whereas **Unbound `IQ4_XS`** carries `output.weight=Q6_K` (`1.03 GiB`, triggers the 768 MiB bit-plane LM head) and **365** uniform `IQ4_XS` tensors (`13.07 GiB`) + 52 `Q5_K` `attn_v` tensors. | Measure quality + latency delta with bit-plane head ON vs OFF on `Unbound IQ4_XS` in Phase 4 hardware runs. |

---

## 4. Learnings from Pyroclast (`AlienTekOrigin/Pyroclast`)

During our Phase 9–13 NemoChonk investigation, we cloned, built, and benchmarked Pyroclast directly on this same RX 7900 XTX + Ryzen 9 9900X (`~64 GB/s` DDR5) PC and analyzed why Reddit benchmarks on faster DDR5 hosts differed:

1. **Bandwidth Ceiling vs. Architectural Fit:**
   - On 95B NemoChonk, Pyroclast's headline `189 tok/s` Reddit result came from a faster DDR5 system (`~100+ GB/s`); on *this* `64 GB/s` DDR5 PC, Pyroclast measured **`120.4–133.1 tok/s`** solo decode (`B=1` only, no multi-slot batching) and **`3,155 tok/s`** at 16K prefill (which Strata NemoChonk Phase 13 matched at **`3,191 tok/s` @ 16K / `3,286 tok/s` @ 32K** while delivering **`199.5 tok/s`** at `B=4` 32K).
   - **Key lesson for Glimmer 1.5:** Glimmer 1.5 30B does **not** touch DDR5 during decode — it runs 100% inside 24 GiB GDDR6 (`~960 GB/s`). Therefore, unlike MoE offload, **effective GDDR6 bytes read per accepted token** directly dictates solo decode throughput:
     $$\text{tok/s}_{\text{ceiling}} \approx \frac{\text{BW}_{\text{GDDR6}} \times \eta_{\text{mem}} \times \bar{a}_{\text{DFlash+SAM}}}{\text{Bytes}_{\text{target}}(\text{verify } T) + \text{Bytes}_{\text{draft}}}$$
     where `IQ3_S` (`12.52 GiB` compact / `~15.2 GiB` `RP_Q4_IQ3S` repacked) + `dflash Q4_K` (`1.53 GiB`) reads noticeably fewer bytes per verify round than `IQ4_XS` (`14.17 GiB`) + `dflash Q8_0` (`2.76 GiB`), while zero-LUT repacking raises effective memory utilization $\eta_{\text{mem}}$ `[SA]`.
2. **Zero-Overhead Host Dispatch & Single-Submission Execution:**
   - Pyroclast minimized CPU/GPU launch bubbles via ultra-thin C++/HIP loops and fused submission.
   - In `strata-glimmer`, **bucketed HIP Graph capture** (`graph_batch_greedy[bidx]`, `graph_solo_*`) and **`GLIMMER_BATCH_SYNC_CONSOLIDATE=1`** eliminate per-layer and per-slot host submission stalls on Windows WDDM (where each uncaptured HIP kernel launch carries higher WDDM command-buffer overhead than Linux ROCm). Verify in Phase 4 that HIP Graph capture succeeds cleanly on `gfx1100` for BOTH solo DFlash-2 and `B=2/4/8` batched decode!
3. **Chunked Matrix-Multiply Framing (Tensor Cores / WMMA over Scalar Recurrence):**
   - Just as Pyroclast's chunked WY formulation inspired our Phase 13C RDNA3 WMMA GDP prefill (`1.93×` kernel speedup), Glimmer's prefill efficiency depends on feeding **large enough `T` (`prefill_chunk >= 512..1024`)** into `glimmer_hip_wmma.cuh` so weight dequantization (`glimmer_dequant_tile_bf16`/`fp16`) is amortized across `512–1024` tokens instead of `256` `[SA]`.
4. **Windows Standby Cache Isolation (`FILE_FLAG_NO_BUFFERING`):**
   - Learned directly while comparing cold boots across engines on 64 GiB Windows 11: unbuffered Direct-IO (`GLIMMER_DIRECT_IO=1`) avoids evicting hot OS/IDE pages when loading 13–19 GiB GGUF + draft + mmproj bundles.

---

## 5. Planned Phase 4 Hardware A/B Matrix (RX 7900 XTX — Pending GPU Clearance)

Once GPU testing is cleared, execute interleaved ABBA benchmarks on BOTH downloaded Glimmer 1.5 bundles:

1. **Bundle A (Recommended default candidate):** ISTA-DASLab `GSQ-RCO-IQ3_S`
   - Target: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`12.52 GiB`)
   - Draft: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB`)
   - Vision: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`1.91 GiB`)
2. **Bundle B (Higher-precision reference):** Unbound `IQ4_XS`
   - Target: `Muse-Glimmer-1.5-30B-Unbound-IQ4_XS.gguf` (`14.17 GiB`)
   - Draft: `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.76 GiB`)
   - Vision: `mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf` (`3.59 GiB`)

**A/B Experiments Measured & Recorded Below (2026-12-22 RX 7900 XTX):**
- [x] **Prefill Chunk Cap (`GLIMMER_WDDM_CHUNK_CAP`):** `256` (broken upstream `gfx1100` fallback) vs `512` (fixed default) vs `1024` vs `2048` vs `4096` across `pp512 / pp2048 / pp8192 / pp32768` (0 WDDM TDR resets!).
- [x] **Lossless `IQ3_S` -> `RP_Q4_IQ3S` GPU Repacking (`GLIMMER_IQ_REPACK`):** `222/222` mats (`+2.13 GiB`, `0.59–0.64 s`), `+17.8%` solo DFlash-2 decode (`82.1 -> 96.7 tok/s`), `test_hip_iq3s_repack_parity` exact lossless.
- [x] **HIP Graph Capture Verification:** `4/4` HIP graphs captured and replayed cleanly (`upload=0`) on Windows ROCm 7.2 WDDM for both bundles.
- [x] **Zero-D2H GPU Sampler (`GLIMMER_GPU_SAMPLE=1`) + `GLIMMER_BATCH_SYNC_CONSOLIDATE=1`:** Eliminated `+20.5 ms/step` (`B=4`) and `+48.3 ms/step` (`B=8`) CPU sampling overhead (`+15.6%` B=1, `+56.7%` B=4, `+134.8%` B=8 official sampled!).
- [x] **Wave32 FP16 WMMA Split-KV GQA-16 Attention (`GLIMMER_ATTN_WMMA_SPLIT=2`):** `+28.7%` @ 8K, `+62.4%` @ 32K, `+57.0%` @ 64K with `16/16` bit-exact token parity (`9.25e-06` FP16 / `1.63e-05` Q8_0 unit error).
- [x] **`wo` Split-K (`GLIMMER_WMMA_SPLITK_WO=1`) & Suffix Preemption Floor (`GLIMMER_SUFFIX_MIN_DFLASH=16`):** `+5.6%` code (`97.8 -> 103.3 tok/s`), `+4.1%` edit, plus preventing weak 4-token Wide-32/64 suffix preemptions (`64.3 -> 85.0–93.4 tok/s`).
- [x] **HIP Zero-rocBLAS GPU Vision V1 -> V2 -> V3 (`STRATA_VISION_CUDA=1` + WMMA + 16-key LDS online-softmax + precomputed 2D RoPE + 12-thread GELU/LN/patch + `GLIMMER_VISION_STREAM=1`):** Cut `ISTA IQ3_S` (`mmproj Q8_0`) cold image TTFT from **`512.54 s` CPU -> `69.37 s` V1 -> `26.68 s` V2 -> `11.03 s` V3** (`46.5×` vs CPU, `1.14 s` warm, `0` permanent weight VRAM, identical OCR).
- [x] **Windows Direct-IO (`GLIMMER_DIRECT_IO=0` vs `1`):** Regressed (`15.7–19.8 s -> 267–415 s`) due to small per-tensor `pread`s; kept OFF.

---

## 6. Measured RX 7900 XTX Results (2026-12-22, Windows 11 · ROCm 7.2 HIP · `gfx1100`)

All runs below were executed on the same **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB GDDR6, stock 360W PPT) + Ryzen 9 9900X (`~64 GB/s` DDR5, 64 GiB RAM)** using real Muse-tokenized prompts (`strata_tokenizer` + exported `chat_template.jinja`) and `glimmer_hip_tests` (`7/7 PASS`, `ZMM=0` on baseline CPU objects).

### 6.1 `ISTA GSQ-RCO-IQ3_S` Prefill Chunk Cap ABBA (`GLIMMER_WDDM_CHUNK_CAP`, FP16 KV, `ctx=131072`)

Interleaved `256 -> 512 -> 1024 -> 2048 -> 2048 -> 1024 -> 512 -> 256` ABBA means (0 WDDM TDR resets across all runs; `<0.6%` pass-to-pass spread; `4096` capped to `2048` by planner VRAM headroom):

| Chunk Cap | `pp512` | `pp2048` | `pp8192` | `pp32768` | Gain vs Upstream `256` (`pp32768`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `256` *(broken upstream RDNA3 fallback)* | 981.6 | 946.8 | 900.7 | 754.9 | baseline | Omitted `512` from `kCandidates` |
| `512` *(Phase 3 fixed default)* | 1,222.8 | 1,205.6 | 1,168.9 | 1,031.1 | **+36.6%** | `free=2.67 GiB` |
| `1024` *(opt-in)* | 1,219.5 | 1,311.6 | 1,257.8 | 1,115.9 | **+47.8%** | `free=2.47 GiB` |
| **`2048` *(champion config)*** | **1,215.3** | **1,384.1** | **1,345.5** | **1,185.9** *(peak `1,206.2`)* | **+57.1%** | `free=2.08 GiB` FP16 / `2.84 GiB` Q8_0 (`pp64K`: `1,029 tok/s`) |

### 6.2 `ISTA GSQ-RCO-IQ3_S` Solo Decode & Kernel Ablations (`tg256`, `ctx=131072`)

| Configuration / Ablation | Code (`tok/s`) | Prose (`tok/s`) | Edit (`tok/s`) | `ms/round` (Code) | Notes / Parity |
|---|---:|---:|---:|---:|---|
| No draft, greedy (`temp=0`) | 52.77 *(54.68 @ Q8)* | 53.93 | 46.23 | 18.88 | `~776 GB/s` effective GDDR6 (`81%` of peak) |
| No draft, official (`T=1.0, p=0.95, k=64`, baseline CPU) | 47.93 | 48.19 | 40.76 | 20.78 | Host logit D2H + unreserved `std::vector` |
| **No draft, official + `GLIMMER_GPU_SAMPLE=1` (ABBA)** | **55.43** | — | — | **17.97** | **+15.6%** vs baseline (`49.45` fixed CPU); matches greedy! |
| DFlash-2 `Q4_K` `k=15` + `--no-tc16` (greedy) | 31.12 | 22.87 | 29.23 | 110.75 | Proves Wave32 WMMA TC16 delivers `3.1×` |
| DFlash-2 `Q4_K` `k=15` + `GLIMMER_IQ_REPACK=0` (greedy) | 82.05 | 62.45 | 60.34 | 42.00 | Unrepacked `IQ3_S` |
| DFlash-2 `Q4_K` `k=15` baseline (`RP_Q4_IQ3S`, `suffix=1`, greedy) | 96.67 | 73.60 | 64.32 | 34.26 | **`+17.8%`** from lossless `222/222` `RP_Q4_IQ3S` repack |
| DFlash-2 `Q4_K` `k=4` / `k=8` (`suffix=1`, greedy) | 84.58 / 89.37 | 71.36 / 76.77 | 68.14 / 71.28 | 34.26 / 34.80 | `k=4/8/15` all share 16-row WMMA tile (`k=15` optimal) |
| DFlash-2 `k=15` + `ATTN_WMMA_SPLIT=2` + `SPLITK_WO=0` (ABBA) | 97.80 | 73.94 | 89.10 | 34.31 | `suffix=0` clean reference |
| **DFlash-2 `k=15` + `ATTN_WMMA_SPLIT=2` + `SPLITK_WO=1` (ABBA)** | **103.27** | **75.98** | **92.78** | **33.83** | **`+5.6%`** code, **`+4.1%`** edit, **`+2.8%`** prose (`chunks>=16` `wo` Split-K) |
| **Full Champion Stack (`suffix=1, MIN_DFLASH=16`, greedy)** | **102.02** | **77.04** | **85.02** *(peak 93.4)* | **33.78** | `GLIMMER_WMMA_FFN_NWAVES=2` noise (`102.11`), `1` regressed (`98.62`) -> kept `4` |
| **Full Champion Stack (official `T=1.0, p=0.95, k=64`)** | **80.73** | **73.37** | **75.45** | **34.56** | `+7.1%` code & `+10.4%` edit vs `75.36` / `68.33` baseline |

### 6.3 Long-Context `8K -> 64K` Wave32 WMMA Split-KV ABBA (`GLIMMER_ATTN_WMMA_SPLIT`, `ISTA IQ3_S`, FP16 KV)

Interleaved `0 -> 1 -> 2 -> 2 -> 1 -> 0` ABBA (`chunk=2048`, `tg128`, DFlash-2 `k=15`, greedy — **`16/16` bit-exact token parity** across all 3 modes at `8K`, `32K`, and `64K`!):

| Mode | `8K` Decode (`ms/r`) | `32K` Decode (`ms/r`) | `64K` Decode (`ms/r`) | `8K -> 64K` Attention Growth | Notes |
|---|---:|---:|---:|---:|---|
| `0` *(upstream scalar Split-KV)* | 67.14 (`46.14 ms`) | 32.73 (`64.68 ms`) | 30.92 (`89.30 ms`) | `+43.16 ms/r` | Both FP16 and Q8_0 KV stalled identically (`65.2 ms` @ 32K) |
| `1` *(WMMA Split-KV global only)* | 73.28 (`42.27 ms`, `+9.1%`) | 47.43 (`46.17 ms`, `+44.9%`) | 47.98 (`50.91 ms`, `+55.2%`) | `+8.64 ms/r` | `16/16` bit-exact parity |
| **`2` *(WMMA Split-KV global + SWA)*** | **86.42 (`37.69 ms`, `+28.7%`)** | **53.15 (`41.93 ms`, `+62.4%`)** *(peak `56.11`)* | **48.56 (`46.70 ms`, `+57.0%`)** | **`+9.01 ms/r` (`4.8×` less growth!)** | `16/16` bit-exact parity · official `T=1.0`: `67.35` @ 8K, `49.05` @ 32K |

### 6.4 Continuous Batching `B=1..8` & Zero-D2H GPU Sampler ABBA (`GLIMMER_GPU_SAMPLE=1`, `ISTA IQ3_S`, `Q8_0` KV)

| Batch & Sampling Mode | Baseline (`Part 1` CPU) | Fixed CPU (`reserve(vocab)`) | **`GLIMMER_GPU_SAMPLE=1` (ABBA)** | `p95` Step | Gain vs Baseline |
|---|---:|---:|---:|---:|---:|
| `B=1` greedy (`32K`) | 54.68 agg (`54.68/s`) | — | — | 18.69 ms | Reference |
| `B=2` greedy (`32K`) | 77.62 agg (`38.81/s`) | — | — | 26.80 ms | Reference |
| `B=4` greedy (`32K`) | 129.78 agg (`32.45/s`) | — | 129.65 agg (`32.41/s`) | 31.99 ms | Reference |
| **`B=4` official (`T=1.0, k=64`, `32K`)** | 82.83 agg (`20.71/s`, `52.3 ms`) | 98.53 agg (`42.8 ms`) | **129.76 agg (`32.44/s`)** *(stack: `128.87`)* | **31.96 ms** | **+56.7%** *(100% of greedy!)* |
| **`B=4` official (`T=1.0, k=64`, `128K` ctx)** | — | — | **128.70 agg (`32.18/s`)** | **32.10 ms** | **0% degradation at full 128K!** |
| `B=8` greedy (`32K`) | 256.47 agg (`32.06/s`) | — | 256.08 agg (`32.01/s`) | 32.16 ms | Reference |
| **`B=8` official (`T=1.0, k=64`, `32K`)** | 108.05 agg (`13.51/s`, `81.9 ms`) | 157.17 agg (`55.2 ms`) | **253.73 agg (`31.72/s`)** *(stack: `254.62`)* | **32.41 ms** | **+134.8% (`2.35×`!)** *(99% of greedy!)* |

### 6.5 Zero-rocBLAS HIP GPU Vision Progression (`ISTA IQ3_S` `mmproj Q8_0`, Real 1080p Dashboard PNG)

| Vision Backend / Optimization Stage | Cold Image TTFT | Warm Cache Hit | Speedup vs CPU | Permanent Weight VRAM | OCR Output Parity |
|---|---:|---:|---:|---:|:---:|
| Upstream HIP CPU Fallback (`--vision-mode cpu`) | 512.54 s | 1.16 s | 1.00× | 0 MiB | Reference (`Mistral 5 NemoChonk-Nano-95B ... 199`) |
| Phase 3 HIP GPU V1 (scalar GEMM + 3-pass attn + 1-thr dequant) | 69.37 s | 1.18 s | **7.39×** | ~3.59 GiB *(WDDM spill)* | Identical |
| Phase 4 HIP GPU V2 (Wave32 WMMA + 16-key LDS online-softmax + 12-thr dequant + `STREAM=1`) | 26.68 s | 1.15 s | **19.2×** | **0 MiB** | Identical |
| **Phase 4 HIP GPU V3 (+ precomputed 2D RoPE + 12-thr GELU/LN/patch + `STREAM=1`)** | **11.03 s** | **1.14 s** | **46.5×** | **0 MiB** *(0 WDDM spill)* | **Identical** |

*(Reference check on Bundle B `Unbound IQ4_XS` + `dflash Q8_0` + `mmproj BF16`, `18.48 GiB` VRAM, 4/4 HIP graphs: verified working end-to-end — `75.33` greedy / `64.13` official solo, `1,036 / 1,013 tok/s` `pp2048 / pp8192` @ `chunk=512`, `127.96 agg tok/s` `B=4` greedy, Vision V1 `55.36 s` GPU vs `285.98 s` CPU = `5.17×`.)*

---

## 7. Subsequent Lossless Campaigns on RX 7900 XTX (`a3582cad9` & `9b11dace1`, 2026-12-29–30)

Two follow-on 100% lossless (`0-ULP` bitwise `KL = 0.0`) optimization campaigns extended the Phase 4 baseline across decode and prefill, verified with 2-pack direct-HEAD full-vocabulary KLD (`ISTA GSQ-RCO-IQ3_S` + `Unbound IQ4_XS`), 4-arch `0`-spill builds (`gfx1031;gfx1100;gfx1151;gfx1201`), `490K` `0`-TDR FP32 finiteness soaks, and live 8-subagent orchestrated multi-agent runs.

### 7.1 Lossless Decode & Tile-Repack Campaign (`1760a22f2 → a3582cad9`)

- **Default-ON `RP_Q8_T16` (`kQtRpQ8T16=62`) & Direct-on-Load `RP_T16_*` (`54..61`):** Coalesced 16-row tile repacking across `52` stacked `Q8_0` `wkv` matrices and `354` `K`/`IQ` target matrices (`-138.8 MiB` net VRAM on `IQ3_S`, dynamic raw-GGUF eviction fallback preserving canonical FP32 reduction order; rollback `GLIMMER_Q8_T16=0`, `GLIMMER_TILE_REPACK=0`).
- **Opt-In Lossless Tier-0 `GLIMMER_ATTN_KV_PREFETCH=1`:** Software-pipelined VGPR `ku/vu` tile prefetch in `Q8_0`/`Q4_1` Split-KV WMMA kernels (`0` extra LDS, `0` spills, `2,560/2,560` W16-active bitwise `KL=0`, `+1.02%` at 128K solo and `+0.16%..+0.52%` + lower `p95` across `B=4/7` batch).
- **Measured Official `T=1.0, top_p=0.95, top_k=64` 2-Block ABBA Gain:** **`+7.40%` (3-pillar) / `+7.63%` (9-case geomean)** — solo `+7.5%..+9.5%` (`80.2` prose / `198.9` code / `288.9` edit), `32K/64K` `+6.16% / +5.15%`, batched `B=4/7` `+7.1%..+8.5%` (`409.1` `B=4 64K sh`, `386.0` `B=7 sh`), greedy `B=4..7` `+7.1%..+9.3%` (`435.3` `B=4 64K sh`), **`12,800/12,800`** bitwise `tier0` KLD rows (`KL=0.0`).
- **Pruned RDNA3 Losers:** `ds_bpermute` cooperative KV loads regressed 8/8 GPU workloads; `GLIMMER_KV_SPLITS_SWA=24` failed Tier-1 KLD (`KL_mean=1.57e-3`, `mflips=21`) due to 52-layer FP16 `s_p` split-local norm rounding and remains excluded from lossless presets.

### 7.2 Lossless `0-ULP` RDNA3 Prefill Stack (`b53ea0e42 → 9b11dace1`)

Profiled `pp_2k` (`GLIMMER_PROFILE_PREFILL=1`) showed `pf_deq` already saturated at **`963.6 GB/s` (`100.4%` of 960 GB/s GDDR6 peak)** while `pf_gemm` BF16 WMMA accounted for **`80.3%`** of kernel sum (`1,107.1 / 1,379.0 ms`). Five `0-ULP` winners were landed in 4 files under `engine/src/glimmer/hip/` (`+1,153/-64` lines) and enabled by default with explicit rollback:

1. **88 MiB Single-Panel L3 Tile Pool (`GLIMMER_PREFILL_TILE_MIB`, default `88 MiB` on discrete `>= 19 GiB` GPUs; `< 19 GiB` / UMA stays `32 MiB`; rollback `=64`):** Fits 3 FFN panels (`6,912` / `2,304` rows = `87.75 MiB`) inside the 96 MiB Infinity Cache L3 (`4 → 3` tile passes) and fits the `82.875 MiB` SWA-snapshot bulk transfer in one pass (`+24 MiB` VRAM, keeping all `11,264` paged KV pages intact).
2. **Fused RMSNorm → BF16 (`GLIMMER_PREFILL_NORM_BF16`, default ON, `=0` rollback):** `launch_rmsnorm_bf16` / `launch_residual_rmsnorm_bf16` eliminate FP32→BF16 conversion roundtrips for `T > 64` prefill inputs while preserving exact Layer-52 FP32 output.
3. **Fused Dual-Panel QKV (`GLIMMER_PREFILL_FUSE_QKV`, default ON, `=0` rollback):** `k_hip_wmma_dense_128x128_dual` packs `wq` (`4096`) + stacked `wkv` (`512`) into one `58.5 MiB` panel (`T >= 128`, `qkvg -10.4%`, `-51` launches).
4. **Fail-Closed `64×64` Small-Grid Dispatch (`GLIMMER_PREFILL_GEMM_OPT`, default ON, `=0` rollback):** Scoped strictly via `Bf16GemmCaller::TargetPrefill` (excluding Vision, batched decode, DFlash proposal, and all 3 draft tap-ingestion paths), lifting low-CTA (`blocks <= 96u`) target prefill occupancy (`pp_16k_c512 +11.92%`).
5. **`0-ULP` `256×128` 8-Wave BF16 WMMA (`GLIMMER_PREFILL_WMMA_256X128`, default ON, `=0` rollback):** `k_hip_wmma_dense_256x128_8w<FusedSwiGLUBF16>` (`BM=256, BN=128, BK=32, GM=4`, `64×64`/wave, `30 KiB` LDS with `BK+8` padding, `#pragma nounroll` + single-`b` streaming → `235` VGPRs on `gfx1100` / `204` on `gfx1201`, `0` spills across `48/48` 4-arch compiler records and `12/12` `gfx1100` ELF kernels). Halves B-panel L2/L3 traffic and cuts LDS reads/FLOP by `33%` without `v_permlanex16`. Gated by `TargetPrefill && M >= 1024 && N >= 128 && (K & 31) == 0` so `M=512` (`c512`) avoids a 96-CU tail-wave cliff (`108` CTAs = `56%` CU utilization).

**Pruned RDNA3 Prefill Losers (deleted cleanly before merge):**
- `SWIZZLE_B` (`-12.2%`) & `FA_OPT` (`-5.7%`): `v_permlanex16` steals RDNA3 VALU/WMMA pipeline cycles.
- Dual-stream `ASYNC_DEQ` (`-6.1%` to `-6.8%`): halving the tile pool doubles FFN tiles and causes L3 thrash against concurrent WMMA.
- `FA_PRETILED=2` (wrapped SWA `1e-8` norm rounding failed KLD) and `FA_KT32` (`-15.9%` at 128K, 251 VGPRs + Tier-1 KLD failure).
- `128×128_4w`, `128×128_db`, `128×256_8w`, `256×128_dual`, `LowVgpr`, `128×64`, `BK=64`: all beaten by `256×128_8w`.

**Measured `9b11dace1` Gains & Validation (RX 7900 XTX, `ISTA GSQ-RCO-IQ3_S` + `Unbound IQ4_XS`):**
- **2-Block ABBA Prefill (`{}` empty prefill env, `100%` exact IDs):** `pp_2k` `1,653.6 → 1,775.4` (**`+7.37%`**), `pp_16k` `1,561.3 → 1,670.9` (**`+7.02%`**), `pp_32k` `1,494.5 → 1,593.5` (**`+6.62%`**), `pp_64k` `1,374.7 → 1,456.3` (**`+5.94%`**), `pp_128k` `1,173.0 → 1,217.9` (**`+3.82%`**), `pp_16k_c512` `1,182.1 → 1,322.9` (**`+11.92%`**).
- **Deep-Context Single-Pair (`+GLIMMER_WDDM_C2=1024, T2=262144`, `32/32` exact SHA-256 IDs, `0` WinEvent TDRs):** `pp_256k` `835.6 → 939.0` (**`+12.37%`**, `-34.55 s`), `pp_399k` `616.8 → 725.4` (**`+17.61%`**, **`-99.17 s`**). Raising `C2` from `512 → 1024` at `>= 256K` halves 52-layer dequant passes and unlocks `M >= 1024` `256×128` WMMA eligibility, verified TDR-free through a **`490K` (`501,752` tok)** soak (`800.59 s`, `12,931,072/12,931,072` finite FP32 logits, `0` WinEvent TDRs).
- **Zero Decode Regression + Faster Batched Prefill:** Solo `T=0` (`-0.01%` prose / `+0.30%` code / `-0.40%` edit, `100%` exact); batched `B=4 64K sh` `+0.11%` dec (**`+6.79%`** faster prefill `13.33 → 12.43 s`), `B=7 sh` `-0.03%` dec (**`+6.60%`** faster prefill `13.74 → 12.83 s`).
- **2-Pack Direct-HEAD `Tier-0` KLD & Unit Gates:** **`13,056 / 13,056`** bitwise-identical FP32 rows (**`2.638B`** logits, `KL = 0.0`, `204/204` greedy across `ISTA IQ3_S` + `Unbound IQ4_XS` incl. explicit rollback), **`37/37`** `glimmer_hip_tests` pass.
- **Live 8-Subagent Varied-Complexity Orchestrated E2E (`--parallel 8`, `2×low, 2×med, 3×high, 1×xhigh`):** `8/8 PASS`, `93` requests, `5.03M` total tokens served (`107.1K` max ctx) in `557.64 s`, **`91.16%`** KV prefix reuse, **`8/8`** peak active and simultaneously decoding slots, `100.74 tok/s` aggregate wall output (`21.63 tok/s/slot` normalized decode, `+4.8%` over `a3582cad9`'s `20.64` despite `+29%` deeper median context), `+2.9%..+7.2%` faster matched-context warm `>= 4K` file reads (up to `1,429.1 tok/s`) and `+13.0%` faster `256–1023`-tok warm deltas (`611.9 → 691.2 tok/s`), `61.44 Wh` active board energy (`44.0 mJ/total tok`, `-17.2%` vs `a3582cad9`'s `53.1 mJ/total tok`), `0` errors/leaks/recoveries.

