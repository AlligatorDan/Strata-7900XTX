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
| **Windows Direct-IO GGUF Loader (`FILE_FLAG_NO_BUFFERING`, 4 MiB sector-aligned bounce reader)** — Cut NemoChonk cold model load from `66–82 s` → `28.5 s` (`-60.9%`) and eliminated Windows Standby Cache RAM thrashing (`nc_gguf.hpp`). | **Direct high-value win.** Switching between 95B NemoChonk, 35B Qwen4, and 30B Glimmer on 64 GiB RAM otherwise fills Windows Standby Cache with stale 15–55 GiB file pages. | **Implemented (opt-in `GLIMMER_DIRECT_IO=1`)** in `engine/src/glimmer/glimmer_gguf.hpp` (`MappedFile`) using a 4 MiB 4096-byte aligned bounce buffer when non-mmap reads are active (or when `GLIMMER_DIRECT_IO=1` disables mmap on large >16 MiB GGUFs). Benchmark cold-load time vs default mmap. |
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

1. **Bundle A (Recommended default candidate):** `D:\llm\models\models\glimmer-1.5-gsq-rco-iq3_s`
   - Target: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`12.52 GiB`)
   - Draft: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB`)
   - Vision: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`1.91 GiB`)
2. **Bundle B (Higher-precision reference):** `D:\llm\models\models\unbound-glimmer-1.5-iq4_xs`
   - Target: `Muse-Glimmer-1.5-30B-Unbound-IQ4_XS.gguf` (`14.17 GiB`)
   - Draft: `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.76 GiB`)
   - Vision: `mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf` (`3.59 GiB`)

**A/B Experiments to Measure & Record Below:**
- [ ] **Prefill Chunk Cap (`GLIMMER_WDDM_CHUNK_CAP`):** `256` (broken upstream `gfx1100` fallback) vs `512` (fixed default) vs `1024` vs `2048` across `pp512 / pp2048 / pp8192 / pp32768` (verify 0 WDDM TDR resets!).
- [ ] **Lossless `IQ3_S` -> `RP_Q4_IQ3S` GPU Repacking:** Verify repacked count, VRAM delta, load overhead (<0.2s), and `tg128` solo + DFlash-2 gain vs `IQ4_XS`.
- [ ] **HIP Graph Capture Verification:** Confirm solo + DFlash-2 + `B=4` HIP graphs capture and replay cleanly on Windows ROCm 7.2 WDDM.
- [ ] **Batched Sync Consolidation (`GLIMMER_BATCH_SYNC_CONSOLIDATE=0` vs `1`):** `B=4` sampled (`temp=0.7`, penalties active).
- [ ] **HIP Zero-rocBLAS GPU Vision (`STRATA_VISION_CUDA=1`):** Image-encoding latency & output parity on `mmproj Q8_0` and `mmproj BF16` vs CPU fallback.
- [ ] **Windows Direct-IO (`GLIMMER_DIRECT_IO=0` vs `1`):** Cold bundle load time and RAM working-set impact.
- [ ] **128K SAM Suffix + DFlash-2 (`d06eb5951`):** Code-edit / repetitive-structure throughput and acceptance rate.

---

## 6. Measured RX 7900 XTX Results

*(Populated exclusively from same-day RX 7900 XTX runs after GPU testing completes.)*
